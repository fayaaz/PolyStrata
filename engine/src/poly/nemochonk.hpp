// src/poly/nemochonk.hpp - Mistral 5 Nano "NemoChonk" 95B-A7B (GGUF architecture "nemochonk").
//
// Lot 1 of the port (2026-12-18): the socle only.  The class is registered in Engine::open() so the engine
// accepts the file's architecture tag instead of refusing it by name, load_geometry() reads and validates
// every nemochonk.* metadata key, and load_layer() checks every tensor of every block against the inventory
// this header declares.  No kernel is implemented here (Householder r=3, latent MoE, indexer, HC x3 are lots
// 2-5): the compute hooks throw a named error, and the lot's exit check is check_nemochonk_structure(), which
// validates the whole file read-only, without a GPU and without allocating VRAM.
//
// The reference for the layout is llama.cpp's src/models/nemochonk.cpp at master 752103e9 (PRs #35028 and
// #35052, merged 2026-12-17/18); the inventory rules were cross-checked tensor by tensor against the real
// GGUF headers (IQ2_M official, 1075 tensors with the built-in MTP block; IQ2_S, 1048 without).
#pragma once

#include "engine.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly {

class Shards;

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
int check_nemochonk_structure(const std::string& path, const std::vector<std::string>& shards);

/// The engine class for the architecture.  Lot 1: structure only — load_geometry() and load_layer() validate,
/// the compute hooks throw a named error pointing at lots 2-5.
class NemoChonk final : public Engine {
protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }   // lot 1: no recurrent state yet (lot 3)
    void alloc_caches() override;                            // lot 1: throws the named not-implemented error
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override {
        (void) first; (void) n; (void) dst;
    }
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override {
        (void) src; (void) from; (void) count; (void) first; (void) n;
    }
    void assign_scratch() override {}                        // lot 1: no kernel scratch yet
    int widest() const override { return n_embd_; }
    int streams() const override { return geo_.hc; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override { (void) il; (void) pos; (void) dst; }

private:
    /// The named error every compute hook raises in lot 1.
    [[noreturn]] void not_implemented(const char* what) const;

    NemochonkGeometry geo_;
    std::vector<NemochonkTensor> inventory_;   ///< the file's expected tensors, from load_geometry()
    int checked_ = 0;                          ///< tensors load_layer() has validated so far
};

}  // namespace strata::poly
