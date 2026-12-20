// src/poly/nemochonk.hpp - Mistral 5 Nano "NemoChonk" 95B-A7B (GGUF architecture "nemochonk").
//
// Lot 1 (2026-12-18): the socle — registry entry, geometry validation, structure check (--check-structure).
// Lot 2 (2026-12-18): the hyper-connection trunk (hc x3, static weights) and the dense-weight upload.
//   The HC read/write kernels (nc_hc_read/nc_hc_write in kernels.cu) are implemented and unit-tested on HIP;
//   load_layer() uploads every dense (non-expert) weight to VRAM; output_rows() runs the head read.
// Lot 3 (2026-12-18): the recurrent Householder mixer (r = 3 sub-steps of the gated delta net op, kernels
//   nc_hh_step in kernels.cu) wired into layer_head for the recurrent blocks, with the recurrent caches
//   (recurrent_floats/alloc_caches: the short conv's past and the h * d * d state a block).
// Lot 4 (2026-12-18): the attention blocks' mixer — the lightning indexer (top-k 2048 sparse mask, kernels
//   nc_idx_score/nc_idx_topk) and the MQA attention (nc_mqa_attend, one shared k/v head) — wired into
//   layer_head, with the KV and indexer-K caches allocated in alloc_caches.  The FFN/MoE sublayers still
//   throw the named lot 5 errors.
// Lot 5 (2026-12-18): the FFN/MoE sublayers, wired inside layer_head (L.moe stays false: the core's MoE
//   machinery expects load_moe()'s fields, which this architecture does not have — see load_layer).
//   5a: the dense FFN (up -> squared-ReLU clamp 16 -> down, kernel nc_relu_sq_clamp) and the latent MoE's
//   router (route_rows's gate 1: sigmoid, the pick on the probabilities + exp_probs_b.bias, the unbiased
//   probabilities normalized and scaled by expert_weights_scale), latent projections and shared expert.
//   5b: the routed experts on the CPU from the mapped file (dequant_row + double dots, parallel over
//   the unique experts; the GPU grouped kernels and the expert cache are lot 5c).
// Lot 5c (2026-12-18): the routed experts on the GPU through a VRAM expert cache.  The cache is a global
//   pool of expert slots (one (block, expert)'s up+down bytes a slot) carried by this class — NOT by the
//   core's Layer.slot machinery, which is gated on L.moe (kept false, see load_layer): the zero-byte-diff
//   constraint on the Strata core forbids touching engine.cpp's MoE paths, and setting L.moe crashes them
//   (lot 4's SIGSEGV).  The grouped products reuse the core's native_mmvq_ids (the same launch moe_card
//   uses for the other architectures): a device table of per-expert VRAM pointers, the router's ids on the
//   card, the latents quantized to Q8_1.  LRU eviction; hits/misses/evictions counted and printed at exit.
//   The CPU path (5b) stays as the fallback when the cache is disabled (NC_EXPERT_VRAM_MIB=0) or a type
//   has no native_mmvq_ids kernel.
// Lot 6 (2026-12-18): the logits parity protocol (--dump-logits, NC_DUMP_LAYERS per-layer stream dumps) and
//   the fix of three lin() call sites that passed Q8_1(xn_) for a different vector's projection.
// Lot 7 (2026-12-18): the built-in MTP draft block (block n_layer, the nextn.* tensors).  The draft block is
//   an attention + MoE layer without hyper-connection weights; its math follows the reference's build_mtp:
//   e = RMSNorm(embd, nextn.enorm), h = RMSNorm(trunk output, nextn.hnorm), x = nextn.eh_proj([e; h]),
//   residual = x + MQA(RMSNorm(x, attn_norm)), cur = RMSNorm(residual, ffn_norm),
//   routed = RMSNorm(x, ffn_pre_exp_norm), out = residual + MoE(cur, routed),
//   guess logits = output(RMSNorm(out, nextn.shared_head_norm)).  The core's draft machinery (draft_input,
//   load_drafter for the nextn.* tensors, the window/verify loop in main.cpp) is reused; this class
//   overrides draft_step/draft_rows/block_attend/block_rows to run the block with this architecture's own
//   kernels (run_mqa for the mixer, the lot-5 MoE wiring for the sublayer) instead of the core's L.moe-gated
//   hooks, which stay false here.  The draft block's routed experts are MXFP4 (GGUF type 39), readable on
//   the CPU (dequant_row) and on the GPU (native_mmvq_ids slots_kind 1).
//
// Lot 10 (NC_DRAFT_VRAM_MIB): a small VRAM arena dedicated to the draft block's MXFP4 experts, independent
//   of the trunk's expert cache (which NC_DRAFT_CACHE=1 still shares instead).  Off by default; the draft
//   block's routed experts then run on the GPU through gpu_draft_routed_experts (their own LRU arena, their
//   own pinned staging) instead of the CPU path.
//
// The reference for the layout is llama.cpp's src/models/nemochonk.cpp at master 752103e9 (PRs #35028 and
// #35052, merged 2026-12-17/18); the inventory rules were cross-checked tensor by tensor against the real
// GGUF headers (IQ2_M official, 1075 tensors with the built-in MTP block; IQ2_S, 1048 without).
#pragma once

#include "engine.hpp"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly {

class Shards;
struct block_q4_0;

/// The geometry of a nemochonk file, read from its metadata.  Shared by the engine class (load_geometry) and
/// by the read-only structure check, so both validate the same rules.
struct NemochonkGeometry {
    int block_count = 0;   ///< blocks in the file, the MTP draft block among them
    int nextn = 0;         ///< nextn_predict_layers: 0 or 1 (the reference rejects more)
    int n_layer = 0;       ///< the model's own blocks: block_count - nextn
    int n_embd = 0, n_vocab = 0;
    int n_head = 0, head_dim = 0;
    std::vector<int> kv_heads;   ///< per block: 0 = recurrent (GDP) mixer, 1 = attention (MQA) mixer
    std::vector<int> ff_dense;    ///< per block: the dense FFN's width, 0 without one
    std::vector<int> ff_exp;     ///< per block: the routed experts' width, 0 without a MoE
    int n_expert = 0, n_used = 0, n_shared = 0;
    int latent = 0;             ///< moe_latent_size: the experts work in this space, not in n_embd
    int idx_heads = 0, idx_dim = 0, idx_topk = 0;
    int conv_k = 0, n_group = 0, state = 0, dt_rank = 0, inner = 0;
    int hc = 0;                 ///< hyper_connection.count: the residual streams (3)
    int r = 3;                  ///< Householder steps: attn_k carries r*n_embd columns, attn_v r*inner
    int conv_dim = 0;           ///< the short conv's channels: n_embd + r*(n_embd + inner)
    float decay_min = 0.f;      ///< ssm.decay_min: the decay's lower clamp, applied only when negative
    float rope_base = 0.f, rms_eps = 0.f, norm_eps = 0.f;
    int gating = 0;             ///< expert_gating_func: 2 = sigmoid
    bool w_norm = false;        ///< expert_weights_norm
    float w_scale = 0.f;        ///< expert_weights_scale
    std::string bias_space;     ///< router_bias_space: "score" or "logit"

    bool is_attn(int il) const { return kv_heads[(size_t) il] > 0; }
    bool is_draft(int il) const { return il >= n_layer; }
    bool has_dense(int il) const { return ff_dense[(size_t) il] > 0; }
    bool has_moe(int il) const { return ff_exp[(size_t) il] > 0; }
};

/// Reads and validates the metadata of a nemochonk file.  Throws std::runtime_error("unsupported model: ...")
/// on anything this port does not run, calqued on the reference loader's hard checks.
NemochonkGeometry parse_nemochonk_geometry(const Shards& g);

/// One tensor the file must have, with the dims it must have.  The nemochonk converter pads shapes with
/// trailing 1s ([n_embd, n_out, 1, 1]); the comparison ignores them, so dims are the leading ones.
struct NemochonkTensor {
    std::string name;
    std::vector<int64_t> dims;
};

/// The full inventory of a file of this geometry: every tensor it must have, top-level ones first, then block
/// by block.  Derived from the metadata alone, so the same rules check a file with or without the MTP block.
std::vector<NemochonkTensor> nemochonk_inventory(const NemochonkGeometry& geo);

/// The lot-1 exit check, read-only and without a GPU: opens the file (header only is read), validates the
/// metadata, then checks every tensor of the inventory is present with its expected shape and that the file
/// holds no unexpected tensor.  Prints a summary to stderr.  Returns the number of tensors checked; throws
/// std::runtime_error naming the first mismatch.
///
/// Passe 2: with `draft_path` (--draft-model), the MTP block is read from that file like the engine does: a main file
/// without a draft block (Unsloth's split) takes its per-block geometry from the MTP file after the same compatibility
/// check as NemoChonk::load_geometry(), and the draft block's tensors are checked in the MTP file (which may also carry
/// copies of token_embd/output, shape-checked when present, and nothing else).
int check_nemochonk_structure(const std::string& path, const std::vector<std::string>& shards,
                              const std::string& draft_path = "");

/// The engine class for the architecture.  Lots 1-3: the structure check, the HC trunk (read/write kernels +
/// wiring) with the dense upload, and the recurrent Householder mixer with its caches.  The attention blocks'
/// mixer (MQA + lightning indexer, lot 4) and the FFN/MoE sublayers (lot 5) still throw their named errors.
class NemoChonk final : public Engine {
public:
    ~NemoChonk() override;   // lot 5c: prints the expert cache's stats
    // lot 7: the draft_rows override hides the base's draft_rows() getter (the draft vocab's row count);
    // bring it back into scope.
    using Engine::draft_rows;
protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;   // lot 3: the recurrent blocks' conv past + Householder state
    void alloc_caches() override;                // lot 3: the recurrent states; the KV caches are lot 4
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override {
        (void) first; (void) n; (void) dst;
    }
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override {
        (void) src; (void) from; (void) count; (void) first; (void) n;
    }
    void assign_scratch() override;              // lot 3: the Householder mixer's scratch
    int widest() const override { return n_embd_; }
    int streams() const override { return geo_.hc; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override { (void) il; (void) pos; (void) dst; }
    // lot 7: the MTP draft block (block n_layer, the nextn.* tensors)
    void check_draft_block() override;
    void load_drafter() override;
    void draft_step(int32_t token, int i) override;
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    // lot 8: the draft picks from the whole vocabulary (guess_vocab() = 0).  Lot 7 limited it to 131072 rows to
    // hide a parity bug it had blamed on the full-vocabulary output product (n_out = 262144); the cause was the
    // recurrent mixer not writing the window's state snapshots (run_householder), so any REJECTED guess spoiled
    // the trunk's state - a full vocabulary only has more of them.  NC_DRAFT_VOCAB=N still limits the rows.
    int guess_vocab() const override {
        const char* v = std::getenv("NC_DRAFT_VOCAB");
        return v && *v ? std::atoi(v) : 0;
    }

private:
    /// A block's own weights beside the ones every architecture has (Layer): the hyper-connection weights and
    /// the dense projections.  Lot 2 uploads the HC weights and the norms; the mixer projections (attention,
    /// SSM, FFN, MoE router/latent/shared) are uploaded here too so lots 3-5 only add kernels, but the routed
    /// experts stay in the mapped file (lot 5).
    struct Block {
        // hyper-connections (static weights, F32 in the file)
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;   ///< {hc}, {hc}, {hc, hc}
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;      ///< {hc}, {hc}, {hc, hc} — when the block has an FFN
        Dev hc_moe_read;                                 ///< {hc} — MoE blocks only, the shortcut read
        // mixer projections (uploaded in lot 2, used by the lot 3/4 kernels)
        Dev attn_q, attn_k, attn_v, attn_output, attn_gate;
        Dev ssm_a, ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt, ssm_norm;
        Dev idx_attn_k, idx_attn_q_b, idx_k_norm, idx_k_norm_b, idx_q_norm, idx_q_norm_b, idx_proj;
        // FFN / MoE dense weights (uploaded in lot 2; the routed experts stay in the file, lot 5)
        Dev ffn_up, ffn_down;                           ///< dense FFN blocks
        Dev ffn_gate_inp, ffn_latent_down, ffn_latent_up, ffn_routed_norm, ffn_pre_exp_norm;
        Dev ffn_up_shexp, ffn_down_shexp;               ///< the shared expert
        Dev probs_b_dev;                                ///< exp_probs_b.bias on the card (routing, lot 5)
        std::vector<float> probs_b;                     ///< exp_probs_b.bias on the host (routing, lot 5)
        // the routed experts, in the mapped file (lot 5b): up [latent, ff_exp, n_expert] and down
        // [ff_exp, latent, n_expert], each expert's rows contiguous (validated at load)
        const uint8_t* exp_up = nullptr;
        const uint8_t* exp_down = nullptr;
        uint32_t up_type = 0, down_type = 0;            ///< GGUF type ids (strata::quant::Type's values)
        size_t up_stride = 0, down_stride = 0;         ///< one expert's bytes in the file
        // the expert cache's device pointer table (lot 5c): n_expert entries, entry e the VRAM address of
        // expert e's up bytes (its down bytes at + up_stride), or null when e is not cached.  Uploaded
        // from h_xtable whenever the cache changes an entry of this block.
        void** d_xtable = nullptr;
        std::vector<void*> h_xtable;                     ///< the host staging of d_xtable
        // the recurrent caches, points into state_ assigned by alloc_caches() (lot 3)
        float* past = nullptr;   ///< the short conv's past inputs, (conv_k - 1) * conv_dim floats
        float* s = nullptr;      ///< the Householder state, n_group * state * state floats
        // the attention caches, from kv_alloc()/seq_alloc() in alloc_caches() (lot 4; Q8_0 opt-in via --kv q8_0 / NC_KV_Q8=1)
        float* mqa_k = nullptr;  ///< the MQA key cache, head_dim floats a position (one shared head)
        float* mqa_v = nullptr;  ///< the MQA value cache, head_dim floats a position
        float* idx_k = nullptr;  ///< the indexer's key cache, idx_dim floats a position
        int8_t* mqa_k_q8 = nullptr;   uint16_t* mqa_k_s = nullptr;  ///< Q8_0 MQA K codes + fp16 scales (head_dim / 32)
        int8_t* mqa_v_q8 = nullptr;   uint16_t* mqa_v_s = nullptr;  ///< Q8_0 MQA V codes + fp16 scales (head_dim / 32)
        int8_t* idx_k_q8 = nullptr;   uint16_t* idx_k_s = nullptr;  ///< Q8_0 indexer K codes + fp16 scales (idx_dim / 32)
        block_q4_0* mqa_k_q4 = nullptr;                               ///< Q4_0 MQA K blocks (head_dim / 32)
        block_q4_0* mqa_v_q4 = nullptr;                               ///< Q4_0 MQA V blocks (head_dim / 32)
    };

    /// The named error the mixer hooks raise until their lot lands.
    [[noreturn]] void not_implemented(const char* what) const;

    /// The recurrent block's Householder mixer on xn_ (lot 3): the projections, the short conv, the r-step
    /// recurrence and the output epilogue, leaving the mixer's output in ao_.
    void run_householder(Block& B, int il, int n);

    /// The attention block's mixer on xn_ (lot 4): the MQA projections, the indexer's key and query
    /// projections with their LayerNorms, the top-k selection past idx_topk positions, the MQA attention
    /// over the dense or sparse mask, and the output projection — leaving the mixer's output in ao_.
    void run_mqa(Block& B, int il, int n);

    /// The dense FFN sublayer on xn_ (the ffn_norm read, lot 5a): up -> squared-ReLU clamp 16 -> down,
    /// leaving the output in ao_.
    void run_dense_ffn(Block& B, int il, int n);

    /// The latent MoE sublayer (lot 5a/5b): the router on the shortcut read (ff_sc_, taken before the
    /// mixer's write), the latent projection, the shared expert on xn_, the routed experts on the CPU
    /// from the mapped file (lot 5b) — leaving shared + latent_up(routed_normed) in ao_.
    void run_moe(Block& B, int il, int n);

    /// The routed experts on the CPU from the mapped file (lot 5b): ff_lat_ (rows * latent, on the card)
    /// down to pinned host memory, each selected expert's up/activation/down in float from its GGUF
    /// bytes, weighted into h_routed_, back up to ff_routed_.
    void cpu_routed_experts(Block& B, int il, int n);

    /// The routed experts on the GPU through the VRAM expert cache (lot 5c): the cache ensures every
    /// selected expert's up+down bytes are in VRAM (loading the misses from the mapped file, evicting
    /// LRU when the arena is full), then the grouped products run on the card through native_mmvq_ids —
    /// the up projections into ff_gup_, the squared-ReLU clamp 16 in place, the down projections into
    /// ff_gdown_, and moe_sum's weighted combination into ff_routed_.  Falls back to cpu_routed_experts
    /// when the cache is disabled or a type has no native_mmvq_ids kernel.
    void gpu_routed_experts(Block& B, int il, int n);

    /// Lot 10 (NC_DRAFT_VRAM_MIB): the draft block's routed experts on the GPU through its OWN dedicated
    /// VRAM mini-cache (xdarena_ / xdslots_ / xdmap_), independent of the trunk's cache — gpu_routed_experts
    /// is not reused because its arena, block axis (xmoe_blocks_ / xmap_) and staging (xstage_, sized on the
    /// trunk's smaller chunks) all belong to the trunk.  Called from run_draft_moe with n == 1 (draft_step):
    /// the router's ids come down to pinned host memory, the picked experts are ensured in the draft arena
    /// (the hits' ticks are refreshed before any victim is picked, so a victim is never an expert this call
    /// reads), the misses are read from the file into the pinned staging buffers and copied to the card, the
    /// block's device table is uploaded once, and the pair-by-pair products run exactly as
    /// gpu_routed_experts' n == 1 path.  Falls back to cpu_routed_experts when the mini-cache is disabled or
    /// could not be allocated.  gpu_routed_experts itself is unchanged.
    void gpu_draft_routed_experts(Block& B, int il, int n);

    /// Allocates the expert cache's VRAM arena and device tables (lot 5c), on the first
    /// gpu_routed_experts call: sized from cudaMemGetInfo's free VRAM at that point (the engine's own
    /// allocations are done) capped by NC_EXPERT_VRAM_MIB, leaving a safety margin for the attention
    /// caches' growth.  No-op when the cache is disabled or already allocated.
    void ensure_cache_allocated();

    /// The expert cache (lot 5c): ensures expert e of block il is in VRAM, loading it from the mapped
    /// file on a miss (evicting the LRU slot when the arena is full) and updating the block's device
    /// table.  Returns the VRAM address of the expert's up bytes.
    uint8_t* expert_in_vram(Block& B, int il, int e);

    /// Prints the cache's stats (hits, misses, evictions, bytes loaded) to stderr.
    void print_cache_stats() const;

    /// Lot 7: the draft block's MQA mixer on xn_ (prepared by draft_input: xn_ = RMSNorm(x, attn_norm) with
    /// x the nextn.eh_proj output).  Projects q/k/v, stores k/v and the indexer's key into the draft block's
    /// own caches at [pos, pos + n), runs the indexer's top-k past idx_topk positions and the MQA attention,
    /// and leaves the output projection's result in ao_.  Same math as run_mqa but at an explicit position
    /// (the draft token sits at pos_ + i, not pos_).
    void run_draft_mqa(Block& B, int64_t pos, int n);

    /// Lot 7: the draft block's MoE sublayer.  Reads cur (RMSNorm(residual, ffn_norm), in fo_) for the shared
    /// expert and routed (RMSNorm(x, ffn_pre_exp_norm), in ff_sc_) for the router and the latent projection —
    /// the reference's build_mtp reads the router from the eh_proj output x, not from the post-attention
    /// residual as the trunk's MoE blocks do.  Leaves shared + latent_up(routed_normed) in ao_.
    void run_draft_moe(Block& B, int il, int n);

    /// Lot 7: the draft's own logits buffer, dmalloc'd in alloc_caches() with padding beyond n_vocab_.
    /// The shared logits_ scratch is sized exact-fit for the trunk's eval() path; the draft's full-vocab
    /// lin() at n_out = n_vocab_ needs headroom for the kernel's tile granularity, so it gets its own buffer.
    float* d_logits_ = nullptr;
    int draft_logits_rows_ = 0;   ///< rows draft_step() wrote to d_logits_ (pick_guess() reads this many)
    /// Lot 7: picks the draft's guess from d_logits_ (the draft's own buffer, not the shared logits_).
    bool pick_guess(Likeliest* out) override;
#if !defined(STRATA_GPU_METAL)
    // --draft-screen (STRATA_POLY_DRAFT_SCREEN=1) and --leviathan --stochastic-mtp: the draft's guess through
    // the universal 2-bit shortlist + exact rescoring (draft_head_screen_*, which packs the shared output_.p
    // once in load_drafter), or, without the screen, a stochastic top-16 draw straight from d_logits_
    // (q4_mtp_logits_topk16_sample).  on_draft_picked() publishes the draw's 16-entry proposal into
    // dflash2_draw_context() for Leviathan's rejection sampling.  Guarded exactly like Qwen4: these entry
    // points do not exist on Metal (draft_head_screen.hpp stubs only pack/topk/top1 there, not even
    // sample_topk16, and qwen4_kernels.hpp declares the Leviathan sampler only off Metal).
    void on_draft_picked(int i) override;
    /// The tiny Leviathan buffers (the topk scratch and the 16-entry proposal on the card), on first use.
    void ensure_leviathan_scratch();
    void* screen_table_ = nullptr;     ///< the packed 2-bit shortlist of output_.p (draft_head_screen_pack)
    void* screen_scratch_ = nullptr;   ///< draft_head_screen_top1/topk's scratch
    int64_t screen_rows_ = 0;          ///< the table's rows (draft_rows() when load_drafter packed it)
    bool mtp_screen_active_ = false;   ///< draft_step skips the native head product; pick_guess uses the screen
    float* mtp_top_val_ = nullptr;     ///< the screen's exact top-16 logits (device)
    int32_t* mtp_top_tok_ = nullptr;   ///< the screen's exact top-16 token ids (device)
    int32_t* d_screen_id_ = nullptr;   ///< the picked token id (device)
    float* d_screen_logit_ = nullptr;  ///< the picked token's exact logit (device; Likeliest carries no logit)
    float* d_screen_prob_ = nullptr;   ///< the picked token's probability (device)
    void* screen_xq_ = nullptr;        ///< own quantized to Q8_1 (one n_embd_ row), the screen's x_q8_1 input
    void* mtp_topk_scratch_ = nullptr; ///< q4_mtp_logits_topk16_sample's scratch (8 KiB)
    int32_t* d_mtp_q_ids_ = nullptr;   ///< the draw's 16 proposal token ids (device)
    float* d_mtp_q_p_ = nullptr;       ///< the draw's 16 proposal probabilities (device)
    int32_t h_mtp_q_ids_[16] = {};     ///< the proposal on the host, published by on_draft_picked
    float h_mtp_q_p_[16] = {};
    bool mtp_drew_stochastic_ = false; ///< pick_guess drew stochastically: on_draft_picked must publish
    int mtp_draw_slot_ = 0;            ///< the draft slot i of the last draft_step (the draw's counter salt)
#endif

    /// Lot 6 (logits parity protocol): the directory NC_DUMP_LAYERS names, or empty when the per-layer
    /// stream dump is off.  Read once in load_geometry(); --dump-logits of strata-poly sets the variable.
    std::string dump_dir_;

    /// Lot 6: writes the post-block streams of block il — the n rows layer_head just processed, at r_
    /// offset 0, layout [row][stream][embd] — to <dump_dir_>/poly_L<il>_p<pos_>.f32 (raw float32).
    /// No-op when dump_dir_ is empty.  The reference's l_out-<il> graph node holds the same streams in
    /// ggml's [token][embd][stream] order; the comparison script transposes.
    void dump_layer_streams(int il, int n);

    /// Lot 6: writes `words` floats from a device buffer to <dump_dir_>/<tag>_p<pos_>.f32.  No-op when
    /// NC_DUMP_LAYERS is unset (read lazily, so --dump-logits can set it after the engine is open).
    void dump_dev(const char* tag, const float* dev, size_t words);

    NemochonkGeometry geo_;
    std::vector<NemochonkTensor> inventory_;   ///< the file's expected tensors, from load_geometry()
    std::vector<Block> blocks_;                ///< one per block, filled by load_layer()
    Dev hc_head_read_;                         ///< the head's stream weights {hc}, uploaded at load_geometry
    int checked_ = 0;                          ///< tensors load_layer() has validated so far
    // the Householder mixer's scratch, carved from the core's arena by assign_scratch() (lot 3)
    float *hh_qp_ = nullptr, *hh_kp_ = nullptr, *hh_vp_ = nullptr;   ///< the q/k/v projections
    float *hh_qm_ = nullptr, *hh_km_ = nullptr, *hh_vm_ = nullptr;   ///< the short conv's outputs
    float *hh_alpha_ = nullptr, *hh_beta_ = nullptr, *hh_gate_ = nullptr;   ///< the gates' projections
    float *hh_qkv_ = nullptr, *hh_decay_ = nullptr, *hh_share_ = nullptr;   ///< the op rows and their gates
    float *hh_out_ = nullptr, *hh_gated_ = nullptr;   ///< the state kernel's output, the epilogue's
    // the attention mixer's scratch, carved from the core's arena by assign_scratch() (lot 4)
    float *mq_q_ = nullptr, *mq_k_ = nullptr, *mq_v_ = nullptr;   ///< the MQA q/k/v projections
    float *mq_out_ = nullptr;                                       ///< the attention's output (pre-wo)
    float *iq_k_ = nullptr;                                         ///< the indexer's key projection
    float *iq_norm_ = nullptr;                                      ///< the indexer's q LayerNorm output
    float *iq_q_ = nullptr;                                         ///< the indexer's query projection
    float *iq_w_ = nullptr;                                         ///< the indexer's head weights
    float *iq_score_ = nullptr;                                     ///< the indexer's scores (rows * n_kv)
    int32_t *iq_sel_ = nullptr;                                     ///< the top-k indices (rows * idx_topk)
    int64_t iq_score_rows_ = 0;                                     ///< the score buffer's capacity in floats (lot 9)
    // the FFN/MoE sublayer's scratch, carved from the core's arena by assign_scratch() (lot 5)
    float *ff_sc_ = nullptr;      ///< the MoE router's shortcut read (rows * n_embd), taken pre-mixer-write
    float *ff_logits_ = nullptr;  ///< the router's logits (rows * n_expert)
    float *ff_lat_ = nullptr;     ///< the latent projection of the shortcut (rows * latent)
    float *ff_routed_ = nullptr;  ///< the routed experts' output, normed (rows * latent)
    float *ff_up_ = nullptr;      ///< an up projection (rows * the widest FFN)
    float *ff_act_ = nullptr;     ///< the activation's output (rows * the widest FFN)
    float *ff_shared_ = nullptr;  ///< the shared expert's output (rows * n_embd)
    int32_t *r_ids_ = nullptr;    ///< the router's selected experts (rows * n_used), dmalloc'd in alloc_caches
    float *r_w_ = nullptr;        ///< the router's weights (rows * n_used)
    float *h_lat_ = nullptr;      ///< the latent rows on pinned host memory (D2H, lot 5b)
    float *h_routed_ = nullptr;   ///< the routed experts' output on pinned host memory (H2D, lot 5b)
    int32_t *h_ids_ = nullptr;    ///< the router's ids on pinned host memory (D2H, lot 5b)
    float *h_w_ = nullptr;        ///< the router's weights on pinned host memory (D2H, lot 5b)
    // the GPU routed experts' scratch (lot 5c), carved from the core's arena by assign_scratch()
    float *ff_gup_ = nullptr;     ///< the grouped up projections + activation in place (rows * n_used * ff_exp)
    float *ff_gdown_ = nullptr;   ///< the grouped down projections (rows * n_used * latent)
    void *xq_lat_ = nullptr;      ///< the latents quantized to Q8_1 (rows * q8_1_bytes(latent) bytes)
    void *q8_act_ = nullptr;      ///< the grouped activations quantized to Q8_1 (rows * n_used * q8_1_bytes(ff_exp))
    // the VRAM expert cache (lot 5c): a global pool of slots, one (block, expert)'s up+down bytes a slot,
    // LRU-evicted.  Carried here (not in Layer) because the core's expert machinery is gated on L.moe,
    // which this architecture keeps false (see load_layer) — the zero-byte-diff constraint.
    struct XSlot {
        int il = -1, e = -1;        ///< the (block, expert) this slot holds, -1 when free
        uint8_t* ptr = nullptr;     ///< into xarena_
        uint64_t last = 0;          ///< the LRU tick of its last use
    };
    uint8_t* xarena_ = nullptr;     ///< the VRAM arena the slots are carved from
    size_t xarena_bytes_ = 0;       ///< its size, from NC_EXPERT_VRAM_MIB (0: the cache is disabled)
    size_t xcap_bytes_ = 0;         ///< the NC_EXPERT_VRAM_MIB cap (0: disabled)
    size_t xchunk_bytes_ = 0;       ///< one chunk's bytes: the largest (up_stride + down_stride) over blocks
    size_t xchunks_ = 0;            ///< the arena's chunk count
    bool xconfigured_ = false;      ///< alloc_caches() has read the configuration (blocks, chunk, cap)
    bool xdraft_cached_ = false;    ///< the MTP draft block's experts share the VRAM cache (NC_DRAFT_CACHE=1; passe 2)
    std::vector<XSlot> xslots_;     ///< one per chunk
    std::vector<int> xmap_;         ///< (moe block index * n_expert + e) -> chunk index, or -1
    std::vector<int> xmoe_blocks_;  ///< the block indices that have a MoE, in order (xmap_'s block axis)
    uint64_t xtick_ = 0;            ///< the LRU clock
    uint64_t xhit_ = 0, xmiss_ = 0, xevict_ = 0, xbytes_ = 0;   ///< stats, printed by print_cache_stats()
    bool xgpu_ok_ = false;          ///< every MoE block's types have a native_mmvq_ids kernel
    // Lot 10 (NC_DRAFT_VRAM_MIB): a small VRAM arena dedicated to the MTP draft block's (il == n_layer)
    // MXFP4 experts, independent of the trunk's cache above.  Off by default (cap 0) and off when
    // NC_DRAFT_CACHE=1 shares the trunk's arena instead.  The draft block is never in xmoe_blocks_ /
    // xchunk_bytes_ when xdraft_cached_ is false, so its larger chunks never shrink the trunk's arena.
    size_t xdcap_bytes_ = 0;        ///< the NC_DRAFT_VRAM_MIB cap, in bytes (0: disabled)
    size_t xdchunk_bytes_ = 0;      ///< one draft chunk's bytes: blocks_[n_layer]'s up_stride + down_stride
    int xdchunks_ = 0;              ///< the draft arena's chunk count
    bool xdgpu_ok_ = false;         ///< the draft block exists, has a MoE, fits the scratch and its types
                                     ///< have a native_mmvq_ids kernel
    uint8_t* xdarena_ = nullptr;    ///< the draft arena the xdslots_ are carved from
    std::vector<XSlot> xdslots_;    ///< one per draft chunk (XSlot.il is always n_layer here)
    std::vector<int> xdmap_;        ///< expert e -> draft chunk index, or -1 (n_expert entries)
    uint64_t xdtick_ = 0;           ///< the draft arena's LRU clock
    uint64_t xdhit_ = 0, xdmiss_ = 0, xdevict_ = 0, xdbytes_ = 0;   ///< stats, printed by print_cache_stats()
    uint8_t* xdstage_[2] = {nullptr, nullptr};   ///< pinned staging, one draft chunk each (read_expert's dst)
    void* xdstage_ev_[2] = {nullptr, nullptr};   ///< the copy out of a staging buffer (cudaEvent_t)
    bool xdstage_busy_[2] = {false, false};
    // lot 9: the staged expert loader and the expert sub-batching (see gpu_routed_experts)
    /// Loads the cache chunks of `miss` (block il's experts, in `slot` chunks) from the model file: parallel reads
    /// into pinned staging buffers (the file cache's large requests, not the mapping's page faults), then
    /// asynchronous copies to the card, the next group read while the last one copies.
    void load_experts(Block& B, int bi, const std::vector<int>& miss, const std::vector<int>& slot);
    // lot 9: the host tier (NC_HOST_CACHE_MIB).  The model does not fit the OS file cache, and a prompt batch
    // reads nearly the whole model: every batch re-reads the disk (3-4 GiB/s measured) for experts that already
    // went through the card.  The host tier keeps chunks of pinned RAM between the file and the VRAM cache: a VRAM
    // miss that the tier holds is copied to the card straight from it (13 GiB/s over PCIe), no read at all.  The
    // admission is by frequency (a chunk is replaced only by an expert that missed more often), because a plain
    // LRU thrashes on the cyclic sweep a prompt makes over the blocks.
    int host_admit(size_t key);                    ///< a host chunk for `key` (fills a free one, or replaces a less-missed one), -1: none
    uint8_t* xhost_ = nullptr;                     ///< the pinned arena (xhost_chunks_ chunks of xchunk_bytes_)
    size_t xhost_chunks_ = 0, xhost_used_ = 0;
    std::vector<int> xhost_map_;                   ///< (moe block index * n_expert + e) -> host chunk, or -1
    std::vector<size_t> xhost_owner_;              ///< host chunk -> its key
    std::vector<uint32_t> xhost_freq_;             ///< key -> how many times it missed the VRAM cache
    std::vector<uint64_t> xhost_stamp_;            ///< host chunk -> xl_call_ of its last use (never replaced within a call)
    uint64_t xhost_hits_ = 0, xhost_fills_ = 0, xhost_swaps_ = 0;
    /// One miss's bytes (up then down) from the file, or the mapping when the file does not hold them, into dst.
    void read_expert(int worker, const Block& B, int e, uint8_t* dst);
    /// The grouped products of n >= group_rows_ rows: the (token, expert) pairs sorted by expert, each expert's
    /// weights read once for up to 8 of its columns (native_mmvq), in windows of at most gcap_pairs_ pairs.
    void grouped_experts(Block& B, int il, int bi, int n);
    uint8_t* xstage_[2] = {nullptr, nullptr};   ///< pinned staging, xstage_items_ chunks each
    void* xstage_ev_[2] = {nullptr, nullptr};   ///< the copy out of a staging buffer (cudaEvent_t)
    bool xstage_busy_[2] = {false, false};
    int xstage_items_ = 0;
    std::vector<void*> xfile_;                  ///< file handles (Windows HANDLEs), a worker's and a file's
    bool xloader_ = true;                       ///< NC_LOADER=0: the old per-expert copy from the mapping
    int group_rows_ = 16;                       ///< NC_GROUP_ROWS: rows from which the sorted grouped products run
    int gcap_pairs_ = 0;                        ///< a window's pairs (the up/activation scratch holds this many)
    int32_t *d_gidx_ = nullptr, *d_inv_ = nullptr, *h_gidx_ = nullptr, *h_inv_ = nullptr;   ///< pairs sorted by expert
    void* xg_ = nullptr;                        ///< the latents' Q8_1 rows gathered in the sorted order
    std::vector<int> xl_miss_, xl_slot_, xl_cnt_, xl_start_, xl_order_;   ///< call scratch (host)
    std::vector<uint64_t> xl_seen_;
    uint64_t xl_call_ = 0;
    // Opus 3: the read-ahead (NC_READ_AHEAD).  When a prompt batch reaches a MoE block, the card still has the layers
    // since the last block queued (the attention, the recurrent mixers) and this thread only waits for the router's
    // ids.  It reads the file meanwhile: the experts the block touched in the previous batch that neither the VRAM
    // cache nor the host tier holds, into a pinned buffer, from which load_experts() copies (or fills the host tier)
    // instead of reading.  Same bytes, same products in the same order: the outputs are bit for bit those without it.
    void read_ahead(Block& B, int bi);
    uint8_t* xpre_ = nullptr;                  ///< pinned, xpre_chunks_ chunks of xchunk_bytes_
    size_t xpre_chunks_ = 0;
    int xpre_bi_ = -1;                          ///< the MoE block index the buffer holds experts of, -1: none
    std::vector<int> xpre_slot_, xpre_list_;    ///< expert -> buffer chunk (or -1); the experts read ahead
    std::vector<uint8_t> xl_touch_;             ///< (moe block index * n_expert + e) -> touched by the block's last batch
    uint64_t xpre_reads_ = 0, xpre_used_ = 0;
    double xp_pre_ = 0, xp_wait_ = 0;           ///< ms reading ahead; ms then waiting for the card (NC_PROF)
    // Opus 3 (NC_PROF_MIX=1): the mixers' time, the stream synchronized at each mark — 0 the MQA and indexer projections,
    // 1 the indexer's scores, 2 its top-k, 3 the MQA attention, 4 the Householder mixer (ms, summed over calls)
    void prof_mark(int slot);                   ///< slot < 0: start a span; else add the time since the last mark to slot
    std::chrono::steady_clock::time_point xp_t_{};
    double xp_mix_[5] = {0, 0, 0, 0, 0};
    // lot 9 (NC_PROF=1): where the routed experts' time goes (ms, summed over calls; the stream is synchronized
    // between the phases, so the run is slower than without NC_PROF)
    bool xprof_ = false;
    bool kv_q8_ = false;   ///< true when --kv q8_0 or NC_KV_Q8=1 stores MQA K/V + indexer K in Q8_0
    bool kv_q4_ = false;   ///< true when --kv q4_0 or NC_KV_Q4=1 stores MQA K/V in Q4_0 + indexer K in Q8_0
    double xp_route_ = 0, xp_load_ = 0, xp_comp_ = 0;
    uint64_t xp_calls_ = 0, xp_rows_ = 0;
};

}  // namespace strata::poly
