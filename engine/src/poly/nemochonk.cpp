// src/poly/nemochonk.cpp - the NemoChonk port.  Lot 1 (2026-12-18): geometry, inventory, structure check, and
// the engine class shell.  Lot 2 (2026-12-18): the hyper-connection trunk (hc x3, static weights from the
// file) and the dense-weight upload.  Lot 3 (2026-12-18): the recurrent Householder mixer — each recurrent
// block's token runs r = 3 sub-steps of the gated delta net op (nc_hh_step in kernels.cu, which reuses
// gdn_step's norm and state kernels), wired into layer_head with the recurrent caches (recurrent_floats,
// alloc_caches, assign_scratch).  Lot 4 (2026-12-18): the attention blocks' mixer — the lightning indexer
// (nc_idx_score/nc_idx_topk: the key projection LayerNormed into a per-position cache, the query and weight
// projections, the scores sum_h relu(q[h].k) * w[h] * 1/sqrt(dim*heads), the top-k selection) and the MQA
// attention (nc_mqa_attend: one shared k/v head, scale 1/sqrt(head_dim), dense below top_k positions and
// sparse on the indexer's selection past it) — wired into layer_head with the KV and indexer-K caches
// allocated in alloc_caches.  The reference for the layout is llama.cpp's src/models/nemochonk.cpp at
// master 752103e9 (PRs #35028/#35052); the inventory rules below were cross-checked tensor by tensor against
// the real GGUF headers (tmp/w7/crosscheck_inventaire.py: 1075/1075 on the official IQ2_M with its built-in
// MTP block, 1048/1048 on the IQ2_S without one).
//
// Lot 2 implements the HC read/write kernels (nc_hc_read/nc_hc_write in kernels.cu) and wires them into
// layer_head/layer_tail/output_rows.  load_layer() uploads every dense (non-expert) weight to VRAM; the
// routed experts stay in the mapped file (lot 5) and token_embd stays in the file (the core reads it).
// Lot 3 runs the recurrent blocks' mixer (HC read -> attn_norm -> Householder -> HC write).  Lot 4 runs the
// attention blocks' mixer (HC read -> attn_norm -> MQA + lightning indexer -> HC write).  Lot 5a runs the
// FFN sublayers inside layer_head (L.moe stays false, so the trunk's moe_shared/layer_tail hooks are never
// called): the dense blocks' up -> squared-ReLU clamp 16 -> down, and the MoE blocks' router (route_rows's
// gate 1), latent projections and shared expert; the routed experts are lot 5b's named error.
// Lot 5b runs the routed experts on the CPU from the mapped file.  Lot 5c adds the VRAM expert cache and
// the GPU grouped path (gpu_routed_experts): a global LRU pool of expert slots carried by this class (the
// core's Layer.slot machinery is gated on L.moe, kept false), the grouped products through the core's
// native_mmvq_ids — the same launch moe_card uses for the other architectures.
#include <chrono>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "nemochonk.hpp"

#include "dflash2_poly.hpp"
#if !defined(STRATA_GPU_METAL)
#include "draft_head_screen.hpp"
#endif
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>

namespace strata::poly {
namespace {

/// The metadata key of the file's own architecture ("nemochonk." here), as meta_in() builds it.
std::string arch_prefix(const Shards& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) throw std::runtime_error("the GGUF has no general.architecture");
    return arch->s + ".";
}

const MetaValue* find_key(const Shards& g, const std::string& pre, const char* key) {
    return g.get(pre + key);
}

[[noreturn]] void bad(const std::string& what) {
    throw std::runtime_error("unsupported model: " + what);
}

/// A scalar metadata key the file must have.
int64_t scalar_i(const Shards& g, const std::string& pre, const char* key) {
    const MetaValue* v = find_key(g, pre, key);
    if (!v) bad(std::string("the GGUF has no ") + pre + key);
    if (v->type == MetaType::ARRAY) bad(std::string(pre) + key + " is an array where a scalar is expected");
    return (int64_t) v->u;
}

double scalar_f(const Shards& g, const std::string& pre, const char* key) {
    const MetaValue* v = find_key(g, pre, key);
    if (!v) bad(std::string("the GGUF has no ") + pre + key);
    if (v->type == MetaType::ARRAY) bad(std::string(pre) + key + " is an array where a scalar is expected");
    return v->num();
}

/// A per-block metadata key: an array of block_count entries, or a scalar broadcast to every block (the
/// reference loader's get_key_or_arr takes both).
std::vector<int> per_block(const Shards& g, const std::string& pre, const char* key, int block_count) {
    const MetaValue* v = find_key(g, pre, key);
    if (!v) bad(std::string("the GGUF has no ") + pre + key);
    if (v->type != MetaType::ARRAY) return std::vector<int>((size_t) block_count, (int) v->u);
    if ((int) v->items.size() != block_count)
        bad(std::string(pre) + key + " has " + std::to_string(v->items.size()) + " entries for " +
            std::to_string(block_count) + " blocks");
    std::vector<int> out;
    out.reserve(v->items.size());
    for (const MetaValue& it : v->items) out.push_back((int) it.u);
    return out;
}

/// A tensor's leading dims: the nemochonk converter pads shapes with trailing 1s ([n_in, n_out, 1, 1]).
std::vector<int64_t> leading_dims(const TensorInfo& t) {
    std::vector<int64_t> d;
    d.reserve(t.shape.size());
    for (uint64_t x : t.shape) d.push_back((int64_t) x);
    while (d.size() > 1 && d.back() == 1) d.pop_back();
    return d;
}

std::string dims_str(const std::vector<int64_t>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(d[i]);
    }
    return s + "]";
}

/// Checks one tensor of the inventory against the file; returns false (after printing) on a mismatch.
bool check_one(const Shards& g, const NemochonkTensor& e, int& problems) {
    const TensorInfo* t = g.find(e.name);
    if (!t) {
        std::fprintf(stderr, "strata-poly: nemochonk: MISSING tensor %s (expected %s)\n", e.name.c_str(),
                     dims_str(e.dims).c_str());
        ++problems;
        return false;
    }
    const std::vector<int64_t> have = leading_dims(*t);
    if (have != e.dims) {
        std::fprintf(stderr, "strata-poly: nemochonk: SHAPE %s is %s, expected %s\n", e.name.c_str(),
                     dims_str(have).c_str(), dims_str(e.dims).c_str());
        ++problems;
        return false;
    }
    return true;
}

}  // namespace

// A main file without the draft block (Unsloth's split: block_count 40, no nextn_predict_layers, per-block arrays of
// 40) takes the block from its MTP file, whose metadata describes the 41 blocks.  It must be this model's, trunk
// included, before its block's geometry is used.  Returns false (geo untouched) when it is not.  Shared by
// NemoChonk::load_geometry() and check_nemochonk_structure() so that the check says what the load will do.
static bool take_draft_geometry(NemochonkGeometry& geo, const NemochonkGeometry& d) {
    bool same = d.nextn == 1 && d.n_layer == geo.n_layer && d.n_embd == geo.n_embd && d.n_vocab == geo.n_vocab &&
                d.n_head == geo.n_head && d.head_dim == geo.head_dim && d.n_expert == geo.n_expert &&
                d.n_used == geo.n_used && d.latent == geo.latent && d.idx_heads == geo.idx_heads &&
                d.idx_dim == geo.idx_dim && d.idx_topk == geo.idx_topk && d.hc == geo.hc && d.inner == geo.inner &&
                d.n_group == geo.n_group;
    for (int il = 0; same && il < geo.n_layer; ++il)
        same = d.kv_heads[(size_t) il] == geo.kv_heads[(size_t) il] &&
               d.ff_dense[(size_t) il] == geo.ff_dense[(size_t) il] &&
               d.ff_exp[(size_t) il] == geo.ff_exp[(size_t) il];
    if (!same) return false;
    geo.block_count = d.block_count;
    geo.nextn = d.nextn;
    geo.kv_heads = d.kv_heads;
    geo.ff_dense = d.ff_dense;
    geo.ff_exp = d.ff_exp;
    return true;
}

NemochonkGeometry parse_nemochonk_geometry(const Shards& g) {
    const std::string pre = arch_prefix(g);
    if (pre != "nemochonk.") bad("the file's architecture is '" + pre.substr(0, pre.size() - 1) + "', not nemochonk");
    NemochonkGeometry geo;
    geo.block_count = (int) scalar_i(g, pre, "block_count");
    if (const MetaValue* n = find_key(g, pre, "nextn_predict_layers")) geo.nextn = (int) n->u;
    if (geo.nextn < 0 || geo.nextn > 1) bad("invalid NemoChonk layer count (nextn_predict_layers > 1)");
    geo.n_layer = geo.block_count - geo.nextn;
    if (geo.n_layer <= 0 || geo.block_count <= 0) bad("invalid NemoChonk layer count");
    geo.n_embd = (int) scalar_i(g, pre, "embedding_length");
    geo.n_vocab = (int) scalar_i(g, pre, "vocab_size");
    geo.n_head = (int) scalar_i(g, pre, "attention.head_count");
    geo.head_dim = (int) scalar_i(g, pre, "attention.key_length");
    if (scalar_i(g, pre, "attention.value_length") != geo.head_dim)
        bad("the keys and values have different widths");
    geo.kv_heads = per_block(g, pre, "attention.head_count_kv", geo.block_count);
    geo.ff_dense = per_block(g, pre, "feed_forward_length", geo.block_count);
    geo.ff_exp = per_block(g, pre, "expert_feed_forward_length", geo.block_count);
    geo.n_expert = (int) scalar_i(g, pre, "expert_count");
    geo.n_used = (int) scalar_i(g, pre, "expert_used_count");
    geo.n_shared = (int) scalar_i(g, pre, "expert_shared_count");
    geo.latent = (int) scalar_i(g, pre, "moe_latent_size");
    geo.idx_heads = (int) scalar_i(g, pre, "attention.indexer.head_count");
    geo.idx_dim = (int) scalar_i(g, pre, "attention.indexer.key_length");
    geo.idx_topk = (int) scalar_i(g, pre, "attention.indexer.top_k");
    geo.conv_k = (int) scalar_i(g, pre, "ssm.conv_kernel");
    geo.n_group = (int) scalar_i(g, pre, "ssm.group_count");
    geo.state = (int) scalar_i(g, pre, "ssm.state_size");
    geo.dt_rank = (int) scalar_i(g, pre, "ssm.time_step_rank");
    geo.inner = (int) scalar_i(g, pre, "ssm.inner_size");
    geo.hc = (int) scalar_i(g, pre, "hyper_connection.count");
    geo.rope_base = (float) scalar_f(g, pre, "rope.freq_base");
    geo.rms_eps = (float) scalar_f(g, pre, "attention.layer_norm_rms_epsilon");
    geo.norm_eps = (float) scalar_f(g, pre, "attention.layer_norm_epsilon");
    geo.gating = (int) scalar_i(g, pre, "expert_gating_func");
    if (const MetaValue* v = find_key(g, pre, "expert_weights_norm")) geo.w_norm = v->u != 0;
    if (const MetaValue* v = find_key(g, pre, "expert_weights_scale")) geo.w_scale = (float) v->num();
    if (const MetaValue* v = find_key(g, pre, "router_bias_space")) geo.bias_space = v->s;

    // The reference loader's hard checks (src/models/nemochonk.cpp, load_arch_hparams), calqued:
    if (geo.bias_space != "score" && geo.bias_space != "logit") bad("unsupported NemoChonk router bias space");
    if (geo.state != 128 || geo.dt_rank != geo.n_group || geo.n_group == 0 || geo.n_group > 256 ||
        geo.inner != 64 * geo.n_group || geo.conv_k != 4 || geo.hc != 3 || geo.gating != 2 ||
        geo.n_shared != 1 || geo.idx_topk == 0)
        bad("unsupported NemoChonk configuration (state/dt_rank/group/inner/conv/hc/gating/shared/top_k)");
    if (geo.n_embd <= 0) bad("invalid NemoChonk embedding length");
    if (geo.idx_dim == 0 || geo.idx_heads == 0) bad("invalid NemoChonk indexer dimensions");
    if (geo.n_head == 0 || geo.head_dim == 0) bad("invalid NemoChonk attention dimensions");
    geo.conv_dim = geo.n_embd + geo.r * (geo.n_embd + geo.inner);
    if (const MetaValue* v = find_key(g, pre, "ssm.decay_min")) geo.decay_min = (float) v->num();
    for (int il = 0; il < geo.block_count; ++il) {
        if (geo.is_draft(il) && (!geo.is_attn(il) || !geo.has_moe(il) || geo.has_dense(il)))
            bad("expected a NemoChonk MTP attention and MoE layer");
        if (geo.is_attn(il) && geo.kv_heads[(size_t) il] != 1)
            bad("invalid NemoChonk attention head counts in layer " + std::to_string(il));
        if (geo.has_moe(il)) {
            if (geo.n_used == 0 || geo.n_used > geo.n_expert)
                bad("invalid NemoChonk active expert count in layer " + std::to_string(il));
            if (geo.latent == 0) bad("invalid NemoChonk expert dimensions in layer " + std::to_string(il));
        }
        if (!geo.is_attn(il) && (geo.has_dense(il) && geo.has_moe(il)))
            bad("a NemoChonk layer with both a dense FFN and a MoE in layer " + std::to_string(il));
    }
    return geo;
}

std::vector<NemochonkTensor> nemochonk_inventory(const NemochonkGeometry& geo) {
    std::vector<NemochonkTensor> out;
    auto add = [&](const std::string& name, std::vector<int64_t> dims) {
        out.push_back(NemochonkTensor{name, std::move(dims)});
    };
    const int64_t e = geo.n_embd, v = geo.n_vocab, hc = geo.hc;
    // the file's own tensors
    add("token_embd.weight", {e, v});
    add("output.weight", {e, v});
    add("output_norm.weight", {e});
    add("hc_head_read.weight", {hc});
    for (int il = 0; il < geo.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool attn = geo.is_attn(il), draft = geo.is_draft(il);
        const bool dense = geo.has_dense(il), moe = geo.has_moe(il);
        const int64_t kvh = geo.kv_heads[(size_t) il], ffd = geo.ff_dense[(size_t) il], ffe = geo.ff_exp[(size_t) il];
        add(p + "attn_norm.weight", {e});
        if (attn) {
            // MQA mixer + the lightning indexer
            add(p + "attn_q.weight", {e, (int64_t) geo.n_head * geo.head_dim});
            add(p + "attn_k.weight", {e, kvh * geo.head_dim});
            add(p + "attn_v.weight", {e, kvh * geo.head_dim});
            add(p + "attn_output.weight", {(int64_t) geo.n_head * geo.head_dim, e});
            add(p + "indexer.attn_k.weight", {e, geo.idx_dim});
            add(p + "indexer.attn_q_b.weight", {e, (int64_t) geo.idx_heads * geo.idx_dim});
            add(p + "indexer.k_norm.weight", {geo.idx_dim});
            add(p + "indexer.k_norm.bias", {geo.idx_dim});
            add(p + "indexer.q_norm.weight", {e});
            add(p + "indexer.q_norm.bias", {e});
            add(p + "indexer.proj.weight", {e, geo.idx_heads});
        } else {
            // recurrent GDP mixer: Householder r steps (attn_k carries r*n_embd columns, attn_v r*inner)
            add(p + "attn_q.weight", {e, e});
            add(p + "attn_k.weight", {e, (int64_t) geo.r * e});
            add(p + "attn_v.weight", {e, (int64_t) geo.r * geo.inner});
            add(p + "attn_output.weight", {geo.inner, e});
            add(p + "attn_gate.weight", {e, geo.inner});
            add(p + "ssm_a.weight", {geo.n_group});
            add(p + "ssm_alpha.weight", {e, geo.n_group});
            add(p + "ssm_beta.weight", {e, (int64_t) geo.r * geo.n_group});
            add(p + "ssm_conv1d.weight", {geo.conv_k, geo.conv_dim});
            add(p + "ssm_dt.bias", {geo.n_group});
            add(p + "ssm_norm.weight", {geo.inner});
        }
        if (!draft) {
            add(p + "hc_attn_read.weight", {hc});
            add(p + "hc_attn_write.weight", {hc});
            add(p + "hc_attn_mix.weight", {hc, hc});
        }
        if (dense || moe) {
            add(p + "ffn_norm.weight", {e});
            if (!draft) {
                add(p + "hc_ffn_read.weight", {hc});
                add(p + "hc_ffn_write.weight", {hc});
                add(p + "hc_ffn_mix.weight", {hc, hc});
            }
        }
        if (dense) {
            add(p + "ffn_up.weight", {e, ffd});
            add(p + "ffn_down.weight", {ffd, e});
        }
        if (moe) {
            // the latent MoE: router, bias, the projections around the experts, the experts (up/down only,
            // in the latent space), and the shared expert in the model's own space
            add(p + "ffn_gate_inp.weight", {e, geo.n_expert});
            add(p + "exp_probs_b.bias", {geo.n_expert});
            add(p + "ffn_latent_down.weight", {e, geo.latent});
            add(p + "ffn_latent_up.weight", {geo.latent, e});
            add(p + "ffn_routed_norm.weight", {geo.latent});
            add(p + "ffn_pre_exp_norm.weight", {e});
            add(p + "ffn_up_exps.weight", {geo.latent, ffe, geo.n_expert});
            add(p + "ffn_down_exps.weight", {ffe, geo.latent, geo.n_expert});
            add(p + "ffn_up_shexp.weight", {e, ffe});
            add(p + "ffn_down_shexp.weight", {ffe, e});
            if (!draft) add(p + "hc_moe_read.weight", {hc});
        }
        if (draft) {
            add(p + "nextn.eh_proj.weight", {2 * e, e});
            add(p + "nextn.enorm.weight", {e});
            add(p + "nextn.hnorm.weight", {e});
            add(p + "nextn.shared_head_norm.weight", {e});
        }
    }
    return out;
}

int check_nemochonk_structure(const std::string& path, const std::vector<std::string>& shards,
                              const std::string& draft_path) {
    Shards g(path, shards);
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "nemochonk")
        throw std::runtime_error(path + " is a '" + (arch ? arch->s : "?") +
                                 "' model: --check-structure knows nemochonk only (lots 1-7)");
    NemochonkGeometry geo = parse_nemochonk_geometry(g);
    // Passe 2: the MTP file of --draft-model, read as the engine reads it (see take_draft_geometry)
    std::unique_ptr<Shards> dg;
    if (!draft_path.empty()) {
        dg = std::make_unique<Shards>(draft_path);
        const MetaValue* darch = dg->get("general.architecture");
        if (!darch || darch->s != "nemochonk")
            throw std::runtime_error(draft_path + " is a '" + (darch ? darch->s : "?") +
                                     "' model: --draft-model must be a nemochonk MTP file");
        const NemochonkGeometry d = parse_nemochonk_geometry(*dg);
        if (geo.nextn == 0) {
            if (!take_draft_geometry(geo, d))
                throw std::runtime_error(draft_path + " is not a file of this model: it does not describe this "
                                         "model's blocks (nextn_predict_layers, widths or per-block layout differ)");
        } else if (d.nextn != 1 || d.n_layer != geo.n_layer || d.n_embd != geo.n_embd || d.n_expert != geo.n_expert)
            throw std::runtime_error(draft_path + " is not a file of this model: its geometry differs from the "
                                     "model's (nextn_predict_layers, layers, embedding or experts)");
    }
    const std::vector<NemochonkTensor> inventory = nemochonk_inventory(geo);
    std::fprintf(stderr,
                 "strata-poly: nemochonk: %d blocks (%d model + %d MTP draft), n_embd %d, vocab %d, %d experts "
                 "top-%d, latent %d, indexer %dx%d top-%d, ssm group %d state %d inner %d, hc x%d\n",
                 geo.block_count, geo.n_layer, geo.nextn, geo.n_embd, geo.n_vocab, geo.n_expert, geo.n_used,
                 geo.latent, geo.idx_heads, geo.idx_dim, geo.idx_topk, geo.n_group, geo.state, geo.inner, geo.hc);
    int problems = 0, ok = 0;
    std::set<std::string> expected;
    const std::string dp = "blk." + std::to_string(geo.n_layer) + ".";   // the draft block's tensors
    for (const NemochonkTensor& e : inventory) {
        expected.insert(e.name);
        // with an MTP file the draft block is read from it (as load_layer does), the rest from the main file
        const bool in_draft = dg && e.name.compare(0, dp.size(), dp) == 0;
        if (check_one(in_draft ? *dg : g, e, problems)) ++ok;
    }
    // no tensor of the file may be outside the inventory
    g.each([&](const TensorInfo& t) {
        if (expected.find(t.name) == expected.end()) {
            std::fprintf(stderr, "strata-poly: nemochonk: UNEXPECTED tensor %s %s\n", t.name.c_str(),
                         shape_of(t).c_str());
            ++problems;
        }
    });
    // the MTP file holds the draft block, and may carry copies of the embeddings and the head (Unsloth's does):
    // those must have the main file's shapes when present, and nothing else is allowed
    if (dg) {
        dg->each([&](const TensorInfo& t) {
            if (t.name == "token_embd.weight" || t.name == "output.weight") {
                for (const NemochonkTensor& e : inventory)
                    if (e.name == t.name) check_one(*dg, e, problems);
            } else if (t.name.compare(0, dp.size(), dp) != 0 || expected.find(t.name) == expected.end()) {
                std::fprintf(stderr, "strata-poly: nemochonk: UNEXPECTED tensor %s %s in the MTP file\n",
                             t.name.c_str(), shape_of(t).c_str());
                ++problems;
            }
        });
    }
    if (problems)
        throw std::runtime_error("nemochonk structure check failed: " + std::to_string(problems) + " problem(s) in " +
                                 path + (dg ? " + " + draft_path : std::string()));
    std::fprintf(stderr, "strata-poly: nemochonk: structure OK: %d tensors present with their expected shapes%s\n", ok,
                 dg ? " (MTP file included)" : "");
    return ok;
}

// ---- the engine class (lots 1-5c: structure, HC trunk + dense upload, Householder + MQA/indexer mixers, FFN/MoE sublayers with CPU routed experts (5b) and the VRAM expert cache + GPU grouped path (5c)) ----

NemoChonk::~NemoChonk() {
    print_cache_stats();
#ifdef _WIN32
    for (void* h : xfile_)
        if (h && h != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) h);
#endif
}

void NemoChonk::print_cache_stats() const {
    if (xcap_bytes_ == 0 && xhit_ == 0 && xmiss_ == 0 && xdcap_bytes_ == 0 && xdhit_ == 0 && xdmiss_ == 0)
        return;
    if (xarena_bytes_ == 0) {
        if (xcap_bytes_ > 0)
            std::fprintf(stderr, "nemochonk: expert cache (lot 5c): configured (cap %zu MiB) but never allocated\n",
                         xcap_bytes_ >> 20);
    } else {
        std::fprintf(stderr,
                     "nemochonk: expert cache (lot 5c): %zu chunks of %zu bytes (%zu MiB arena), "
                     "hits %llu, misses %llu, evictions %llu, loaded %llu MiB, hit rate %.1f%%\n",
                     xchunks_, xchunk_bytes_, xarena_bytes_ >> 20, (unsigned long long) xhit_,
                     (unsigned long long) xmiss_, (unsigned long long) xevict_,
                     (unsigned long long) (xbytes_ >> 20),
                     (xhit_ + xmiss_) ? 100.0 * (double) xhit_ / (double) (xhit_ + xmiss_) : 0.0);
    }
    // Lot 10 (NC_DRAFT_VRAM_MIB): the draft block's dedicated mini-cache
    if (xdcap_bytes_ > 0 || xdchunks_ > 0) {
        if (xdchunks_ == 0) {
            std::fprintf(stderr,
                         "nemochonk: draft expert cache: configured (cap %zu MiB) but never allocated\n",
                         xdcap_bytes_ >> 20);
        } else {
            std::fprintf(stderr,
                         "nemochonk: draft expert cache: %d chunks (%zu MiB), hits %llu, misses %llu, "
                         "evictions %llu, loaded %zu MiB, hit rate %.1f%%\n",
                         xdchunks_, ((size_t) xdchunks_ * xdchunk_bytes_) >> 20, (unsigned long long) xdhit_,
                         (unsigned long long) xdmiss_, (unsigned long long) xdevict_,
                         (size_t) (xdbytes_ >> 20),
                         (xdhit_ + xdmiss_) ? 100.0 * (double) xdhit_ / (double) (xdhit_ + xdmiss_) : 0.0);
        }
    }
    if (xhost_chunks_)
        std::fprintf(stderr,
                     "nemochonk: expert host tier (lot 9): %zu chunks (%zu in use), %llu VRAM misses served from it, "
                     "%llu chunks filled from the file, %llu replaced by a more-missed expert\n",
                     xhost_chunks_, xhost_used_, (unsigned long long) xhost_hits_, (unsigned long long) xhost_fills_,
                     (unsigned long long) xhost_swaps_);
    if (xprof_)
        std::fprintf(stderr,
                     "nemochonk: NC_PROF routed experts: %llu calls, %llu rows; route+ids %.0f ms, loads (H2D) %.0f ms, "
                     "grouped products %.0f ms\n",
                     (unsigned long long) xp_calls_, (unsigned long long) xp_rows_, xp_route_, xp_load_, xp_comp_);
    if (xp_mix_[0] + xp_mix_[1] + xp_mix_[2] + xp_mix_[3] + xp_mix_[4] > 0)
        std::fprintf(stderr,
                     "nemochonk: NC_PROF_MIX mixers (opus 3): mqa+indexer projections %.0f ms, indexer scores %.0f ms, "
                     "indexer top-k %.0f ms, mqa attention %.0f ms, householder %.0f ms\n",
                     xp_mix_[0], xp_mix_[1], xp_mix_[2], xp_mix_[3], xp_mix_[4]);
    if (xpre_chunks_)
        std::fprintf(stderr,
                     "nemochonk: read-ahead (opus 3): %zu chunks, %llu experts read ahead, %llu used (%.1f%%); "
                     "%.0f ms reading ahead, then %.0f ms waiting for the card (NC_PROF)\n",
                     xpre_chunks_, (unsigned long long) xpre_reads_, (unsigned long long) xpre_used_,
                     xpre_reads_ ? 100.0 * (double) xpre_used_ / (double) xpre_reads_ : 0.0, xp_pre_, xp_wait_);
}

void NemoChonk::not_implemented(const char* what) const {
    throw std::runtime_error(std::string("nemochonk: ") + what +
                             " is not implemented yet: lots 1-5b (2026-12-18) validate the structure, run the "
                             "HC trunk, the recurrent Householder mixer, the attention mixer (MQA + "
                             "lightning indexer), the dense FFN sublayers and the whole latent MoE "
                             "(router, latent projections, shared expert, routed experts on the CPU); the "
                             "GPU grouped expert kernels and the expert cache are lot 5c. Use "
                             "--check-structure to validate the file without a GPU.");
}

void NemoChonk::load_geometry() {
    check_tu_abi("nemochonk");
    load_shape();
    geo_ = parse_nemochonk_geometry(*gg_);
    // A main file without the draft block (Unsloth's split: block_count 40, no nextn_predict_layers, per-block
    // arrays of 40) takes the block from its MTP file (--draft-model, block_ = dg_): that file's metadata
    // describes the 41 blocks.  It must be this model's, trunk included, before its block's geometry is used.
    if (block_ && block_ != gg_.get() && geo_.nextn == 0 &&
        !take_draft_geometry(geo_, parse_nemochonk_geometry(*block_)))
        throw std::runtime_error("nemochonk: the draft model's file does not describe this model's blocks "
                                 "(nextn_predict_layers, widths or per-block layout differ)");
    inventory_ = nemochonk_inventory(geo_);
    // the widths the core sizes its scratch from: the dense FFN's and the shared expert's (the routed experts'
    // n_ff_exp_ came from load_shape()'s per-layer read)
    n_ff_ = 0;
    for (int il = 0; il < geo_.n_layer; ++il) n_ff_ = std::max(n_ff_, geo_.ff_dense[(size_t) il]);
    n_ff_shexp_ = n_ff_exp_;
    // this architecture puts no limit on a SwiGLU's inputs (its activation is the squared ReLU of lot 5)
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    // the file's own tensors beside the ones the core checks (token_embd, output, output_norm)
    int problems = 0;
    for (const NemochonkTensor& e : inventory_)
        if (e.name.find("blk.") != 0 && e.name != "token_embd.weight" && e.name != "output.weight" &&
            e.name != "output_norm.weight")
            check_one(*gg_, e, problems);
    if (problems) throw std::runtime_error("nemochonk: " + std::to_string(problems) + " bad top-level tensor(s)");
    // the head's hyper-connection read weights {hc} are uploaded in load_layer(0), inside the core's
    // two-pass load where the dense arena exists (uploading here, before it, would leave a null Dev).
    // Lot 6: the per-layer stream dump of the logits parity protocol (strata-poly --dump-logits sets
    // NC_DUMP_LAYERS to the output directory; unset, the dump is off and costs nothing).
    if (const char* d = std::getenv("NC_DUMP_LAYERS")) dump_dir_ = d;
    // Lot 7: the MTP draft block is wired (draft_step/draft_rows/block_attend/block_rows below); the core's
    // load_shape() has already set draft_ on the nextn.eh_proj.weight probe and load_drafter() uploads the
    // nextn.* tensors.
}

void NemoChonk::begin_pass() {
    checked_ = 0;
    blocks_.assign(layers_.size(), Block{});
    hc_head_read_ = Dev{};
    // iq_sel_ and iq_score_ (dmalloc'd in alloc_caches()) persist across passes, as Glm5Next's sel_ does.
    // The expert cache (lot 5c) persists too: xarena_, xslots_, xmap_ and the device tables are allocated
    // once in alloc_caches() and keep their contents across the load's two passes.
}

void NemoChonk::load_layer(int il) {
    // Lot 2: validate the block's tensors against the inventory AND upload every dense (non-expert) weight to
    // VRAM.  The routed experts (ffn_up_exps/ffn_down_exps) stay in the mapped file — their loading is lot 5.
    // The mixer projections are uploaded now so lots 3-5 only add kernels, not loading code.
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    // the head's HC read weights {hc}: uploaded here (first block) because load_layer runs inside the
    // core's two-pass load, where the dense arena exists on the filling pass (lot 5 run discovery: uploaded
    // in load_geometry, before the arena existed, this stayed a null Dev and output_rows read address 0).
    if (il == 0)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", geo_.hc, 1, kF32);
    const std::string p = "blk." + std::to_string(il) + ".";
    int problems = 0;
    // the draft block's tensors are in the file it is read from (gg_, or the --draft-model file), as tensor() reads
    const Shards& gfile = block_ && il >= geo_.n_layer ? *block_ : *gg_;
    for (const NemochonkTensor& e : inventory_) {
        if (e.name.compare(0, p.size(), p) != 0) continue;
        if (check_one(gfile, e, problems)) ++checked_;
    }
    if (problems)
        throw std::runtime_error("nemochonk: block " + std::to_string(il) + " has " +
                                 std::to_string(problems) + " missing or mis-shaped tensor(s)");

    const bool attn = geo_.is_attn(il), draft = geo_.is_draft(il);
    const bool dense = geo_.has_dense(il), moe = geo_.has_moe(il);
    // L.moe stays false: the core's MoE machinery (MMQ setup, expert cache, route_card) expects load_moe()
    // to have set L.gate_inp/L.gu_type/L.d_type…, which this architecture does not use — its MoE is wired
    // through the route()/moe_shared() hooks (lot 5).  Setting L.moe here crashed the core's MMQ setup
    // (SIGSEGV after assign_scratch, discovered at the lot-4 partial run).
    const int64_t e = geo_.n_embd, hc = geo_.hc;
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.attn_norm = f32("attn_norm.weight", e);
    if (!draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", hc);
        B.hc_attn_write = f32("hc_attn_write.weight", hc);
        B.hc_attn_mix = f32("hc_attn_mix.weight", hc, hc);
    }
    if (attn) {
        // MQA mixer + the lightning indexer (kernels: lot 4)
        B.attn_q = mat("attn_q.weight", e, (int64_t) geo_.n_head * geo_.head_dim);
        B.attn_k = mat("attn_k.weight", e, (int64_t) geo_.kv_heads[(size_t) il] * geo_.head_dim);
        B.attn_v = mat("attn_v.weight", e, (int64_t) geo_.kv_heads[(size_t) il] * geo_.head_dim);
        B.attn_output = mat("attn_output.weight", (int64_t) geo_.n_head * geo_.head_dim, e);
        B.idx_attn_k = mat("indexer.attn_k.weight", e, geo_.idx_dim);
        B.idx_attn_q_b = mat("indexer.attn_q_b.weight", e, (int64_t) geo_.idx_heads * geo_.idx_dim);
        B.idx_k_norm = f32("indexer.k_norm.weight", geo_.idx_dim);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", geo_.idx_dim);
        B.idx_q_norm = f32("indexer.q_norm.weight", e);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", e);
        B.idx_proj = mat("indexer.proj.weight", e, geo_.idx_heads);
    } else {
        // recurrent GDP mixer: Householder r steps (kernel: lot 3)
        B.attn_q = mat("attn_q.weight", e, e);
        B.attn_k = mat("attn_k.weight", e, (int64_t) geo_.r * e);
        B.attn_v = mat("attn_v.weight", e, (int64_t) geo_.r * geo_.inner);
        B.attn_output = mat("attn_output.weight", geo_.inner, e);
        B.attn_gate = mat("attn_gate.weight", e, geo_.inner);
        B.ssm_a = f32("ssm_a.weight", geo_.n_group);
        B.ssm_alpha = mat("ssm_alpha.weight", e, geo_.n_group);
        B.ssm_beta = mat("ssm_beta.weight", e, (int64_t) geo_.r * geo_.n_group);
        B.ssm_conv1d = f32("ssm_conv1d.weight", geo_.conv_k, geo_.conv_dim);
        B.ssm_dt = f32("ssm_dt.bias", geo_.n_group);
        B.ssm_norm = f32("ssm_norm.weight", geo_.inner);
    }
    if (dense || moe) {
        L.ffn_norm = f32("ffn_norm.weight", e);
        if (!draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", hc);
            B.hc_ffn_write = f32("hc_ffn_write.weight", hc);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", hc, hc);
        }
    }
    if (dense) {
        const int64_t ffd = geo_.ff_dense[(size_t) il];
        B.ffn_up = mat("ffn_up.weight", e, ffd);
        B.ffn_down = mat("ffn_down.weight", ffd, e);
    }
    if (moe) {
        const int64_t ffe = geo_.ff_exp[(size_t) il];
        if (!draft) B.hc_moe_read = f32("hc_moe_read.weight", hc);
        B.ffn_gate_inp = mat("ffn_gate_inp.weight", e, geo_.n_expert);
        B.ffn_latent_down = mat("ffn_latent_down.weight", e, geo_.latent);
        B.ffn_latent_up = mat("ffn_latent_up.weight", geo_.latent, e);
        B.ffn_routed_norm = f32("ffn_routed_norm.weight", geo_.latent);
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", e);
        B.ffn_up_shexp = mat("ffn_up_shexp.weight", e, ffe);
        B.ffn_down_shexp = mat("ffn_down_shexp.weight", ffe, e);
        // the router bias: host copy for route() (lot 5), as DeepSeek4 does, and the card copy route_rows reads
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            home(*b).payload(*b);
            B.probs_b.resize((size_t) geo_.n_expert);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) geo_.n_expert * sizeof(float));
            B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), geo_.n_expert, 1, kF32);
        }
        // ffn_up_exps / ffn_down_exps (the routed experts) stay in the mapped file: lot 5b reads them on
        // the CPU.  Capture their places, types and per-expert strides, validated against the row geometry
        // the CPU readers use (up [latent, ff_exp, n_expert]: ff_exp rows of latent values an expert; down
        // [ff_exp, latent, n_expert]: latent rows of ff_exp values).
        {
            const int64_t ffe = geo_.ff_exp[(size_t) il];
            const auto capture = [&](const char* name, int64_t row_len, int64_t rows, const uint8_t*& ptr,
                                     uint32_t& type, size_t& stride) {
                const TensorInfo* t = tensor(il, name);
                if (!t) throw std::runtime_error("nemochonk: blk." + std::to_string(il) + "." + name + " is missing");
                const size_t row = strata::quant::row_bytes((int) t->type, row_len);
                if (row == 0 || !strata::quant::can_dequant((strata::quant::Type) t->type))
                    throw std::runtime_error("nemochonk: blk." + std::to_string(il) + "." + name +
                                             "'s type is not readable on the CPU");
                ptr = home(*t).data(*t);
                type = (uint32_t) t->type;
                stride = (size_t) rows * row;
                if (home(*t).payload(*t) < stride * (size_t) geo_.n_expert)
                    throw std::runtime_error("nemochonk: blk." + std::to_string(il) + "." + name +
                                             " is smaller than its experts' rows");
            };
            capture("ffn_up_exps.weight", geo_.latent, ffe, B.exp_up, B.up_type, B.up_stride);
            capture("ffn_down_exps.weight", ffe, geo_.latent, B.exp_down, B.down_type, B.down_stride);
        }
    }
    if (draft) {
        // Lot 7: the MTP draft block's attention and MoE weights are uploaded above like any attention+MoE
        // block (it has no hyper-connection weights, hence the !draft guards); its own nextn.* tensors
        // (eh_proj, enorm, hnorm, shared_head_norm) are uploaded by load_drafter(), which the core calls
        // when draft_ is set.
    }
}

// The recurrent state's size: every recurrent block's short-conv past ((conv_k - 1) * conv_dim floats) and
// Householder state (n_group * state * state floats), in the block order alloc_caches() assigns them.  The
// core sizes state_ from this and zeroes it; seq_state() maps a block's pointers to each sequence's copy.
size_t NemoChonk::recurrent_floats() const {
    if (geo_.n_layer == 0) return 0;   // before load_geometry()
    const size_t per = (size_t) (geo_.conv_k - 1) * geo_.conv_dim +
                       (size_t) geo_.n_group * geo_.state * geo_.state;
    size_t total = 0;
    for (int il = 0; il < geo_.n_layer; ++il)
        if (!geo_.is_attn(il)) total += per;
    return total;
}

// The blocks' caches: the recurrent blocks' short-conv past and Householder state in state_ (in the order
// recurrent_floats() counts them), and the attention blocks' MQA K/V caches and indexer key cache from
// kv_alloc() (lot 4: one shared k/v head of head_dim floats and one indexer key of idx_dim floats a
// position, growing with the sequence).  The MTP draft block is skipped (its caches are lot 7).  The
// indexer's selection scratch is allocated here too.
void NemoChonk::alloc_caches() {
    const char* kv_q4_env = std::getenv("NC_KV_Q4");
    const char* kv_q8_env = std::getenv("NC_KV_Q8");
    const bool want_q4 = (opt_.kv_format == KvFmt::kQ4_0) || (kv_q4_env && *kv_q4_env == '1');
    const bool want_q8 = !want_q4 && ((opt_.kv_format == KvFmt::kQ8_0) || (kv_q8_env && *kv_q8_env == '1'));
    kv_q4_ = want_q4 && (geo_.head_dim % 32 == 0) && (geo_.idx_dim % 32 == 0);
    kv_q8_ = want_q8 && (geo_.head_dim % 32 == 0) && (geo_.idx_dim % 32 == 0);
    if (want_q4 && !kv_q4_) {
        std::fprintf(stderr, "nemochonk: Q4_0 KV requested but head_dim=%d or idx_dim=%d is not a multiple of 32; falling back to FP32\n",
                     geo_.head_dim, geo_.idx_dim);
    }
    if (want_q8 && !kv_q8_) {
        std::fprintf(stderr, "nemochonk: Q8_0 KV requested but head_dim=%d or idx_dim=%d is not a multiple of 32; falling back to FP32\n",
                     geo_.head_dim, geo_.idx_dim);
    }
    int n_attn_alloc = 0;
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        // Lot 7: the MTP draft block (il >= n_layer) is an attention block; it gets its own MQA K/V and
        // indexer-K caches here like the trunk's attention blocks.  It has no recurrent state (the
        // recurrent_floats() count stops at n_layer), so the else branch is never taken for it.
        if (geo_.is_attn(il)) {
            ++n_attn_alloc;
            if (kv_q4_) {
                B.mqa_k_q4 = (block_q4_0*) kv_alloc((size_t) (geo_.head_dim / 32) * sizeof(block_q4_0), 1);
                B.mqa_v_q4 = (block_q4_0*) kv_alloc((size_t) (geo_.head_dim / 32) * sizeof(block_q4_0), 1);
                B.idx_k_q8 = (int8_t*) kv_alloc((size_t) geo_.idx_dim, 1);
                B.idx_k_s  = (uint16_t*) kv_alloc((size_t) (geo_.idx_dim / 32) * sizeof(uint16_t), 1);
            } else if (kv_q8_) {
                B.mqa_k_q8 = (int8_t*) kv_alloc((size_t) geo_.head_dim, 1);
                B.mqa_k_s  = (uint16_t*) kv_alloc((size_t) (geo_.head_dim / 32) * sizeof(uint16_t), 1);
                B.mqa_v_q8 = (int8_t*) kv_alloc((size_t) geo_.head_dim, 1);
                B.mqa_v_s  = (uint16_t*) kv_alloc((size_t) (geo_.head_dim / 32) * sizeof(uint16_t), 1);
                B.idx_k_q8 = (int8_t*) kv_alloc((size_t) geo_.idx_dim, 1);
                B.idx_k_s  = (uint16_t*) kv_alloc((size_t) (geo_.idx_dim / 32) * sizeof(uint16_t), 1);
            } else {
                // Lot 4: the MQA K/V caches (one shared head) and the indexer's key cache, a row a position.
                B.mqa_k = (float*) kv_alloc((size_t) geo_.head_dim * sizeof(float), 1);
                B.mqa_v = (float*) kv_alloc((size_t) geo_.head_dim * sizeof(float), 1);
                B.idx_k = (float*) kv_alloc((size_t) geo_.idx_dim * sizeof(float), 1);
            }
        } else {
            B.past = st;
            st += (size_t) (geo_.conv_k - 1) * geo_.conv_dim;
            B.s = st;
            st += (size_t) geo_.n_group * geo_.state * geo_.state;
        }
    }
    if (kv_q4_ && n_attn_alloc > 0) {
        const size_t q4_per_tok = (size_t) n_attn_alloc * ((size_t) (2 * (geo_.head_dim / 32)) * sizeof(block_q4_0) +
                                                           (size_t) (geo_.idx_dim / 32) * 34);
        const size_t f32_per_tok = (size_t) n_attn_alloc * (size_t) (2 * geo_.head_dim + geo_.idx_dim) * sizeof(float);
        std::fprintf(stderr, "nemochonk: MQA K/V cache in Q4_0 + indexer K in Q8_0 (%d attn blocks: %.2f KiB/tok vs %.2f KiB/tok FP32, ~%.0f MiB saved @ %lld ctx)\n",
                     n_attn_alloc, q4_per_tok / 1024.0, f32_per_tok / 1024.0,
                     (double) (f32_per_tok - q4_per_tok) * (double) opt_.max_context / (1024.0 * 1024.0),
                     (long long) opt_.max_context);
    } else if (kv_q8_ && n_attn_alloc > 0) {
        const size_t q8_per_tok = (size_t) n_attn_alloc * ((size_t) (2 * geo_.head_dim + geo_.idx_dim) * 34 / 32);
        const size_t f32_per_tok = (size_t) n_attn_alloc * (size_t) (2 * geo_.head_dim + geo_.idx_dim) * sizeof(float);
        std::fprintf(stderr, "nemochonk: KV + indexer cache in Q8_0 (%d attn blocks: %.2f KiB/tok vs %.2f KiB/tok FP32, ~%.0f MiB saved @ %lld ctx)\n",
                     n_attn_alloc, q8_per_tok / 1024.0, f32_per_tok / 1024.0,
                     (double) (f32_per_tok - q8_per_tok) * (double) opt_.max_context / (1024.0 * 1024.0),
                     (long long) opt_.max_context);
    }
    // The indexer's top-k selection scratch: rows_ * idx_topk indices (lot 4).
    if (!iq_sel_) iq_sel_ = (int32_t*) dmalloc((size_t) rows_ * geo_.idx_topk * sizeof(int32_t), "scratch");
    // The indexer's score buffer: rows_ * max_context floats (lot 4), grown if the context exceeds it.
    // Lot 9: sized in FLOATS - max(16M, max_context) - and not rows_ * max_context (1 GiB at 262,144 positions):
    // run_mqa() scores a batch in chunks of rows that fit it (and keep a launch short, see there).
    if (!iq_score_) {
        iq_score_rows_ = std::max<int64_t>((int64_t) opt_.max_context, int64_t(16) << 20);
        iq_score_ = (float*) dmalloc((size_t) iq_score_rows_ * sizeof(float), "the indexer scores");
    }
    // The router's selection (lot 5a): rows_ * n_used ids and weights, persistent across passes.
    if (!r_ids_) r_ids_ = (int32_t*) dmalloc((size_t) rows_ * geo_.n_used * sizeof(int32_t), "scratch");
    if (!r_w_) r_w_ = (float*) dmalloc((size_t) rows_ * geo_.n_used * sizeof(float), "scratch");
    // Lot 7: the draft's own logits buffer, apart from the shared logits_ scratch the window's verification
    // reads.  (Lot 7 believed the shared buffer was too tight for a full-vocabulary product and that this
    // buffer cured a divergence; lot 8 found that divergence was the missing state snapshots, so the buffer is
    // isolation, not a fix - the padding is kept, harmless: 1 MiB.)
    if (draft_ && !d_logits_)
        d_logits_ = (float*) dmalloc(((size_t) n_vocab_ + 4096) * sizeof(float), "the draft's logits");
    // Lot 9: the sorted pair indices of grouped_experts() (pinned on the host, a copy on the card).
    if (!d_gidx_) {
        const size_t pairs = (size_t) rows_ * geo_.n_used;
        d_gidx_ = (int32_t*) dmalloc(pairs * sizeof(int32_t), "scratch");
        d_inv_ = (int32_t*) dmalloc(pairs * sizeof(int32_t), "scratch");
        h_gidx_ = (int32_t*) hmalloc(pairs * sizeof(int32_t), "pinned memory");
        h_inv_ = (int32_t*) hmalloc(pairs * sizeof(int32_t), "pinned memory");
        const char* gr = std::getenv("NC_GROUP_ROWS");
        group_rows_ = gr && *gr ? std::max(1, std::atoi(gr)) : 16;
        const char* ld = std::getenv("NC_LOADER");
        xloader_ = !(ld && *ld == '0');
    }
    // The CPU experts' pinned bounce buffers (lot 5b): the latent rows and the router's selection down,
    // the routed experts' output up.
    if (!h_lat_) h_lat_ = (float*) hmalloc((size_t) rows_ * geo_.latent * sizeof(float), "pinned memory");
    if (!h_routed_) h_routed_ = (float*) hmalloc((size_t) rows_ * geo_.latent * sizeof(float), "pinned memory");
    if (!h_ids_) h_ids_ = (int32_t*) hmalloc((size_t) rows_ * geo_.n_used * sizeof(int32_t), "pinned memory");
    if (!h_w_) h_w_ = (float*) hmalloc((size_t) rows_ * geo_.n_used * sizeof(float), "pinned memory");

    // Lot 5c: the VRAM expert cache's CONFIGURATION (the arena itself is allocated lazily on the first
    // gpu_routed_experts call, when the engine's own allocations are done — allocating here, inside
    // alloc(), would starve the attention cache growth that follows).  Read once: the MoE blocks, the
    // largest slot size over them, the native_mmvq_ids kernel support, and the NC_EXPERT_VRAM_MIB cap
    // (0 or unset: disabled, the CPU path of lot 5b runs).
    if (!xconfigured_) {
        xconfigured_ = true;
        // Lot 7: the draft block (il == n_layer) has a MoE too (MXFP4 experts); include it in the cache's
        // block axis so its experts can reside in VRAM like the trunk's.  The bound is blocks_.size(), not
        // geo_.block_count: with --no-draft the core does not create the draft block's Layer/Block entry
        // (block_layer_ stays false), and reading blocks_[n_layer] would be out of bounds.  The
        // native_mmvq_ids kernel support check covers the trunk's blocks only: the draft block's MXFP4
        // experts fall back to the CPU path without disabling the cache for the trunk's IQ2_S/IQ3_S.
        // Passe 2: the draft block's experts (MXFP4, larger than the trunk's) no longer join the cache by
        // default: the chunk size is the maximum over the cached blocks, so with the draft block in, every
        // trunk slot was oversized (-43 % of the capacity with the unsloth trunk, -29 % with the official
        // IQ2_M) and the established decode with the draft fell below the no-draft one.  The draft block's
        // MoE runs on the CPU path (lot 5b) as before lot 7.  NC_DRAFT_CACHE=1 restores the lot 7 behaviour.
        const char* dc = std::getenv("NC_DRAFT_CACHE");
        xdraft_cached_ = dc && *dc == '1';
        const int n_blocks = xdraft_cached_ ? (int) blocks_.size() : std::min((int) blocks_.size(), geo_.n_layer);
        for (int il = 0; il < n_blocks; ++il)
            if (geo_.has_moe(il)) xmoe_blocks_.push_back(il);
        xchunk_bytes_ = 0;
        xgpu_ok_ = !xmoe_blocks_.empty();
        for (int il : xmoe_blocks_) {
            const Block& B = blocks_[(size_t) il];
            xchunk_bytes_ = std::max(xchunk_bytes_, B.up_stride + B.down_stride);
            if (il < geo_.n_layer &&
                (!kernels::native_mmvq_ids_supported((int) B.up_type) ||
                 !kernels::native_mmvq_ids_supported((int) B.down_type)))
                xgpu_ok_ = false;
        }
        const char* env = std::getenv("NC_EXPERT_VRAM_MIB");
        xcap_bytes_ = env && *env ? (size_t) std::atoll(env) << 20 : 0;
        if (xcap_bytes_ > 0 && !xgpu_ok_)
            std::fprintf(stderr,
                         "nemochonk: a MoE block's expert type has no native_mmvq_ids kernel: "
                         "cache disabled, CPU experts (lot 5b)\n");
        // Lot 10 (NC_DRAFT_VRAM_MIB): a small VRAM arena dedicated to the draft block's MXFP4 experts,
        // independent of the trunk's cache.  Off by default (0/unset) and off when NC_DRAFT_CACHE=1 puts
        // the draft block in the trunk's arena instead.  The draft block is NEVER added to xmoe_blocks_
        // or xchunk_bytes_ here (the loop above stops at geo_.n_layer when xdraft_cached_ is false).
        const char* dv = std::getenv("NC_DRAFT_VRAM_MIB");
        xdcap_bytes_ = (!xdraft_cached_ && dv && *dv) ? (size_t) std::atoll(dv) << 20 : 0;
        if (xdcap_bytes_ > 0) {
            if (block_layer_ && (int) blocks_.size() > geo_.n_layer && geo_.has_moe(geo_.n_layer)) {
                const Block& DB = blocks_[(size_t) geo_.n_layer];
                xdchunk_bytes_ = DB.up_stride + DB.down_stride;
                // the grouped scratch (ff_gup_/q8_act_) is sized on n_ff_exp_, the widest expert width
                xdgpu_ok_ = xdchunk_bytes_ > 0 && geo_.ff_exp[(size_t) geo_.n_layer] <= n_ff_exp_ &&
                    kernels::native_mmvq_ids_supported((int) DB.up_type) &&
                    kernels::native_mmvq_ids_supported((int) DB.down_type);
                if (!xdgpu_ok_) {
                    std::fprintf(stderr,
                                 "nemochonk: the draft block's experts do not fit the GPU path (no "
                                 "native_mmvq_ids kernel or a width beyond the scratch): NC_DRAFT_VRAM_MIB "
                                 "ignored, CPU draft experts (lot 5b)\n");
                    xdcap_bytes_ = 0;
                }
            } else {
                std::fprintf(stderr,
                             "nemochonk: NC_DRAFT_VRAM_MIB set but there is no draft MoE block: ignored\n");
                xdcap_bytes_ = 0;
            }
        }
    }
}

// The mixers' scratch, carved from the core's arena (sized from this walk): the Householder mixer's
// projections, conv outputs, gates, op rows and epilogue (lot 3), and the attention mixer's MQA projections,
// indexer projections and attention output (lot 4).  The indexer's score buffer (rows * n_kv floats) is
// allocated separately in run_mqa() as the context grows.
void NemoChonk::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const int d = geo_.state, h = geo_.n_group, r = geo_.r, v = geo_.inner / h;
    const size_t hd = (size_t) h * d, hv = (size_t) h * v;
    hh_qp_ = fbuf(n * hd);
    hh_kp_ = fbuf(n * (size_t) r * hd);
    hh_vp_ = fbuf(n * (size_t) r * hv);
    hh_qm_ = fbuf(n * hd);
    hh_km_ = fbuf(n * (size_t) r * hd);
    hh_vm_ = fbuf(n * (size_t) r * hv);
    hh_alpha_ = fbuf(n * h);
    hh_beta_ = fbuf(n * (size_t) r * h);
    hh_gate_ = fbuf(n * hv);
    hh_qkv_ = fbuf(n * (size_t) r * 3 * hd);
    hh_decay_ = fbuf(n * (size_t) r * h);
    hh_share_ = fbuf(n * (size_t) r * h);
    hh_out_ = fbuf(n * (size_t) r * hd);
    hh_gated_ = fbuf(n * hv);
    // Lot 4: the attention mixer's scratch.
    const size_t hd_attn = (size_t) geo_.n_head * geo_.head_dim;
    mq_q_ = fbuf(n * hd_attn);       // the MQA query projection (n_head * head_dim a token)
    mq_k_ = fbuf(n * geo_.head_dim); // the MQA key projection (one shared head)
    mq_v_ = fbuf(n * geo_.head_dim); // the MQA value projection
    mq_out_ = fbuf(n * hd_attn);     // the attention's output, before the output projection
    iq_k_ = fbuf(n * geo_.idx_dim);  // the indexer's key projection
    iq_norm_ = fbuf(n * n_embd_);    // the indexer's query LayerNorm output
    iq_q_ = fbuf(n * (size_t) geo_.idx_heads * geo_.idx_dim);   // the indexer's query projection
    iq_w_ = fbuf(n * geo_.idx_heads);   // the indexer's head weights
    // Lot 5: the FFN/MoE sublayer's scratch.  The up/activation buffers take the widest FFN of the two
    // kinds (the dense blocks' n_ff_ and the experts' n_ff_exp_).
    const size_t fw = (size_t) std::max(n_ff_, n_ff_exp_);
    ff_sc_ = fbuf(n * n_embd_);          // the MoE router's shortcut read
    ff_logits_ = fbuf(n * (size_t) geo_.n_expert);   // the router's logits
    ff_lat_ = fbuf(n * (size_t) geo_.latent);       // the latent projection
    ff_routed_ = fbuf(n * (size_t) geo_.latent);    // the routed experts' output
    ff_up_ = fbuf(n * fw);               // an up projection
    ff_act_ = fbuf(n * fw);              // the activation's output
    ff_shared_ = fbuf(n * n_embd_);      // the shared expert's output
    // Lot 5c: the GPU routed experts' grouped scratch.  The grouped up projections hold one row of
    // n_ff_exp_ floats per (token, picked expert) pair — rows * n_used * n_ff_exp_ — and the activation
    // runs in place; the grouped down projections hold rows * n_used * latent floats.  The Q8_1 bounce
    // buffers are carved as floats (fbuf's unit), enough floats for the bytes native_q8_1_bytes gives.
    const size_t rr = n * (size_t) geo_.n_used;
    // Lot 9: the up/activation scratch holds a WINDOW of pairs (grouped_experts() walks the sorted pairs in
    // windows), 8,192 at most whatever the prompt batch: at 4,096 rows the whole 40,960 pairs would be 1 GiB.
    const size_t rw = std::min<size_t>(rr, 8192);
    gcap_pairs_ = (int) rw;
    ff_gup_ = fbuf(rw * (size_t) n_ff_exp_);       // the grouped up projections + activation in place
    ff_gdown_ = fbuf(rr * (size_t) geo_.latent);   // the grouped down projections (every pair, sorted order)
    const size_t q8_lat_floats = (kernels::native_q8_1_bytes(geo_.latent) + 3) / 4;
    const size_t q8_act_floats = (kernels::native_q8_1_bytes(n_ff_exp_) + 3) / 4;
    xq_lat_ = fbuf(n * q8_lat_floats);             // the latents quantized to Q8_1
    xg_ = fbuf(rr * q8_lat_floats);                // lot 9: the latents' rows gathered in the sorted pair order
    q8_act_ = fbuf(rw * q8_act_floats);            // the grouped activations quantized to Q8_1
}

// The recurrent block's mixer on xn_ (the HC read, normed): the projections, the short conv over each
// projection's channels (the conv state and weight slices follow the reference's q|k|v concat order), the
// r-step Householder recurrence and its epilogue, then the output projection — leaving the mixer's output in
// ao_.  Single sequence only: step()'s multi-sequence rows are lot 6; the window's state snapshots are lot 8.
void NemoChonk::run_householder(Block& B, int il, int n) {
    prof_mark(-1);
    const int d = geo_.state, h = geo_.n_group, r = geo_.r, v = geo_.inner / h;
    const int cq = h * d, ck = r * h * d, cv = r * h * v;   // the q, k, v channel counts of the concat
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    lin(B.attn_q, xn_, hh_qp_, n, xq_);
    lin(B.attn_k, xn_, hh_kp_, n, xq_);
    lin(B.attn_v, xn_, hh_vp_, n, xq_);
    lin(B.ssm_alpha, xn_, hh_alpha_, n, xq_);
    lin(B.ssm_beta, xn_, hh_beta_, n, xq_);
    lin(B.attn_gate, xn_, hh_gate_, n, xq_);
    // Lot 6: the raw projections, before the conv (compared against the reference's
    // "qkv_mixed_transposed" node and NumPy recomputations from the GGUF weights).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_projq_L%d", il);
        dump_dev(tag, hh_qp_, (size_t) n * (size_t) cq);
        std::snprintf(tag, sizeof tag, "poly_projk_L%d", il);
        dump_dev(tag, hh_kp_, (size_t) n * (size_t) ck);
        std::snprintf(tag, sizeof tag, "poly_projv_L%d", il);
        dump_dev(tag, hh_vp_, (size_t) n * (size_t) cv);
        std::snprintf(tag, sizeof tag, "poly_proja_L%d", il);
        dump_dev(tag, hh_alpha_, (size_t) n * (size_t) h);
        std::snprintf(tag, sizeof tag, "poly_projb_L%d", il);
        dump_dev(tag, hh_beta_, (size_t) n * (size_t) r * (size_t) h);
        std::snprintf(tag, sizeof tag, "poly_projg_L%d", il);
        dump_dev(tag, hh_gate_, (size_t) n * (size_t) h * (size_t) v);
    }
    // Lot 8: the window's state snapshots.  A window (a token and its guesses) puts every token through the
    // recurrent state; when a guess is wrong keep() puts back the state as it was after the last right token
    // (snap_, taken by the core's snap_tokens()), which only exists if the mixer writes it.  Lot 7 did not:
    // the first rejected guess restored a stale snapshot and the trunk's output diverged from the no-draft run
    // (the bug first attributed to n_out = 262144 — a full-vocabulary draft is merely wrong more often).  The
    // conv's three slices and the Householder state write their own parts of each snapshot (the block's offset
    // in state_), the state after every token of snap_bits_ (the state's op rows: token t's last sub-step).
    const bool snap_on = snap_bits_ != 0 && snap_at_ != nullptr;
    if (snap_on && n * geo_.r > 32)
        throw std::runtime_error("nemochonk: a window's state snapshots cover 32 op rows (tokens * r); use a smaller window");
    float* snap_past = snap_on ? snap_at_ + (B.past - state_) : nullptr;
    float* snap_s = snap_on ? snap_at_ + (B.s - state_) : nullptr;
    unsigned snap_rows = 0;   // the op rows after which the Householder state is saved
    if (snap_on)
        for (int t = 0; t < n; ++t)
            if (snap_bits_ >> t & 1u) snap_rows |= 1u << (t * geo_.r + geo_.r - 1);
    const float* w = fp(B.ssm_conv1d);
    const unsigned conv_snaps = snap_on ? snap_bits_ : 0u;
    conv4_silu(hh_qp_, B.past, w, hh_qm_, cq, n, st_, snap_past, rec_n_, conv_snaps);
    conv4_silu(hh_kp_, B.past + (size_t) cq * (geo_.conv_k - 1), w + (size_t) cq * geo_.conv_k, hh_km_, ck, n,
               st_, snap_on ? snap_past + (size_t) cq * (geo_.conv_k - 1) : nullptr, rec_n_, conv_snaps);
    conv4_silu(hh_vp_, B.past + (size_t) (cq + ck) * (geo_.conv_k - 1), w + (size_t) (cq + ck) * geo_.conv_k,
               hh_vm_, cv, n, st_, snap_on ? snap_past + (size_t) (cq + ck) * (geo_.conv_k - 1) : nullptr, rec_n_,
               conv_snaps);
    // Lot 6: the conv outputs (compared against a NumPy conv over the reference's "conv_input" node).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_convq_L%d", il);
        dump_dev(tag, hh_qm_, (size_t) n * (size_t) cq);
        std::snprintf(tag, sizeof tag, "poly_convk_L%d", il);
        dump_dev(tag, hh_km_, (size_t) n * (size_t) ck);
        std::snprintf(tag, sizeof tag, "poly_convv_L%d", il);
        dump_dev(tag, hh_vm_, (size_t) n * (size_t) cv);
    }
    nc_hh_step(hh_qm_, hh_km_, hh_vm_, hh_alpha_, hh_beta_, fp(B.ssm_dt), fp(B.ssm_a), hh_gate_, fp(B.ssm_norm),
               hh_qkv_, hh_decay_, hh_share_, B.s, hh_out_, hh_gated_, d, v, h, r, n, 1e-6f, rms_eps_,
               geo_.decay_min, st_, snap_s, rec_n_, snap_rows);
    // Lot 6: the recurrence's raw output (all r sub-steps, [row][head][j]) and the epilogue's output,
    // before the output projection (compared against the reference's "attn_output" node and a NumPy
    // epilogue).  The recurrent state and the conv state are dumped for block 0 only (1.5 MB a dump).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_hhout_L%d", il);
        dump_dev(tag, hh_out_, (size_t) n * (size_t) r * (size_t) h * (size_t) d);
        std::snprintf(tag, sizeof tag, "poly_hhgated_L%d", il);
        dump_dev(tag, hh_gated_, (size_t) n * (size_t) h * (size_t) v);
        if (il == 0) {
            std::snprintf(tag, sizeof tag, "poly_state_L%d", il);
            dump_dev(tag, B.s, (size_t) h * (size_t) d * (size_t) d);
            std::snprintf(tag, sizeof tag, "poly_past_L%d", il);
            dump_dev(tag, B.past, (size_t) (cq + ck + cv) * (size_t) (geo_.conv_k - 1));
        }
    }
    // Lot 6 fix: the output projection's input is hh_gated_, NOT xn_ — xq_ still holds Q8_1(xn_) from the
    // top of run_householder, and lin_raw trusts a non-null xq blindly (it reads w.n_in Q8_1 blocks from
    // it), so passing xq_ here made wo read Q8_1(xn_[0:w.n_in]) instead of hh_gated_ (proven at lot 6:
    // poly_mixer_L0 correlated 1.0000 with Wo @ xn_[0:1536]).  The 4-arg form lets lin_raw quantize the
    // actual input, as run_dense_ffn's and run_moe's call sites already do.
    lin(B.attn_output, hh_gated_, ao_, n);
    prof_mark(4);
}

// Opus 3 (NC_PROF_MIX=1, apart from NC_PROF so its runs stay comparable): the mixers' spans; the stream is
// synchronized at each mark (a profiled run is slower).
void NemoChonk::prof_mark(int slot) {
    static const bool prof = [] { const char* v = std::getenv("NC_PROF_MIX"); return v && *v == '1'; }();
    if (!prof) return;
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: prof");
    const auto now = std::chrono::steady_clock::now();
    if (slot >= 0) xp_mix_[slot] += std::chrono::duration<double, std::milli>(now - xp_t_).count();
    xp_t_ = now;
}

// The attention block's mixer on xn_ (the HC read, normed): the MQA projections (q per head, one shared k/v
// head), stored into the KV caches at [pos, pos + n); the indexer's key projection LayerNormed into its
// cache; past idx_topk positions, the indexer's query and weight projections, the scores against every
// cached key and the top-k selection; the MQA attention over the dense mask (n_kv <= top_k) or the selected
// positions, and the output projection — leaving the mixer's output in ao_.  Single sequence only, as
// run_householder.
void NemoChonk::run_mqa(Block& B, int il, int n) {
    prof_mark(-1);
    const int64_t pos = pos_;
    const int n_kv = (int) (pos + n);
    const int hd = geo_.head_dim, nh = geo_.n_head;
    const int idim = geo_.idx_dim, iheads = geo_.idx_heads, itopk = geo_.idx_topk;

    // 1. The MQA projections.
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    lin(B.attn_q, xn_, mq_q_, n, xq_);
    lin(B.attn_k, xn_, mq_k_, n, xq_);
    lin(B.attn_v, xn_, mq_v_, n, xq_);

    // 2. Store K/V into the caches at [pos, pos + n).
    if (kv_q4_) {
        store_q4(mq_k_, B.mqa_k_q4, hd, pos, n, st_);
        store_q4(mq_v_, B.mqa_v_q4, hd, pos, n, st_);
    } else if (kv_q8_) {
        store_q8(mq_k_, B.mqa_k_q8, B.mqa_k_s, hd, pos, n, st_);
        store_q8(mq_v_, B.mqa_v_q8, B.mqa_v_s, hd, pos, n, st_);
    } else {
        ck(cudaMemcpyAsync(B.mqa_k + (size_t) pos * hd, mq_k_, (size_t) n * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)), "nemochonk: store mqa k");
        ck(cudaMemcpyAsync(B.mqa_v + (size_t) pos * hd, mq_v_, (size_t) n * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)), "nemochonk: store mqa v");
    }

    // 3. The indexer's key: project, LayerNorm (LLM_NORM: mean and variance, eps = norm_eps), store.
    lin(B.idx_attn_k, xn_, iq_k_, n, xq_);
    layer_norm(iq_k_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), iq_k_, idim, n, geo_.norm_eps, st_);
    if (kv_q4_ || kv_q8_) {
        store_q8(iq_k_, B.idx_k_q8, B.idx_k_s, idim, pos, n, st_);
    } else {
        ck(cudaMemcpyAsync(B.idx_k + (size_t) pos * idim, iq_k_, (size_t) n * idim * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)), "nemochonk: store indexer k");
    }

    // 4. Past top_k positions, the sparse mask: the indexer's query and weights, the scores, the top-k.
    const int32_t* sel = nullptr;
    int n_sel = 0;
    if (n_kv > itopk) {
        layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), iq_norm_, n_embd_, n, geo_.norm_eps, st_);
        // Lot 6 fix: iq_norm_ is LayerNorm(xn_), not xn_ — xq_ holds Q8_1(xn_), so the 5-arg form quantized the
        // wrong vector (same size, wrong values).  The 4-arg form quantizes iq_norm_ itself.
        lin(B.idx_attn_q_b, iq_norm_, iq_q_, n);
        lin(B.idx_proj, xn_, iq_w_, n, xq_);
        prof_mark(0);
        // Lot 9: the scores and the top-k go in chunks of rows.  A chunk's score buffer is `chunk * n_kv` floats at
        // most iq_score_rows_ (the buffer's capacity in floats, >= max_context so one row always fits), and a
        // launch scores at most that many (row, key) pairs: at 196K-256K positions a whole 1,024-row batch would be
        // 268 million blocks in one launch, seconds of a kernel and past Windows' TDR (2 s) - the chunk bounds a
        // launch to tens of milliseconds.  Row t is the token at pos + t: the scores' causal mask (pos).
        if (n_kv > iq_score_rows_)
            throw std::runtime_error("nemochonk: the context exceeds the indexer score buffer (" +
                                     std::to_string(iq_score_rows_) + " floats); raise --max-context");
        const int chunk = (int) std::max<int64_t>(1, std::min<int64_t>(std::min<int64_t>(n, 65535), iq_score_rows_ / n_kv));
        const float w_scale = 1.0f / std::sqrt((float) idim * (float) iheads);
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int m = std::min(chunk, n - c0);
            if (kv_q4_ || kv_q8_) {
                nc_idx_score_q8(iq_q_ + (size_t) c0 * iheads * idim, iq_w_ + (size_t) c0 * iheads, B.idx_k_q8,
                                B.idx_k_s, iq_score_, idim, iheads, n_kv, m, w_scale, st_, pos + c0);
            } else {
                nc_idx_score(iq_q_ + (size_t) c0 * iheads * idim, iq_w_ + (size_t) c0 * iheads, B.idx_k, iq_score_,
                             idim, iheads, n_kv, m, w_scale, st_, pos + c0);
            }
            prof_mark(1);
            nc_idx_topk(iq_score_, n_kv, itopk, iq_sel_ + (size_t) c0 * itopk, m, st_);
            prof_mark(2);
        }
        sel = iq_sel_;
        n_sel = itopk;
    }

    // 5. The MQA attention: dense below top_k positions, sparse on the selection past it.
    const float scale = 1.0f / std::sqrt((float) hd);
    prof_mark(0);   // below top_k positions: the projections only (the mark above did not run)
    if (kv_q4_) {
        nc_mqa_attend_q4(mq_q_, B.mqa_k_q4, B.mqa_v_q4, sel, n_sel, mq_out_, hd, nh, n_kv, scale, pos, n, st_, true);
    } else if (kv_q8_) {
        nc_mqa_attend_q8(mq_q_, B.mqa_k_q8, B.mqa_k_s, B.mqa_v_q8, B.mqa_v_s, sel, n_sel, mq_out_, hd, nh, n_kv,
                         scale, pos, n, st_, true);
    } else {
        nc_mqa_attend(mq_q_, B.mqa_k, B.mqa_v, sel, n_sel, mq_out_, hd, nh, n_kv, scale, pos, n, st_, true);
    }
    prof_mark(3);

    // 6. The output projection.  Lot 6 fix: mq_out_ (n_head*head_dim floats) is not xn_ — xq_ holds
    // Q8_1(xn_) (n_embd floats), and lin_raw would read w.n_in Q8_1 blocks from it (past the valid data
    // when w.n_in > n_embd).  The 4-arg form quantizes mq_out_ itself.
    lin(B.attn_output, mq_out_, ao_, n);
    prof_mark(0);
}

// Lot 6 (logits parity protocol): write `words` floats from a device buffer to
// <dump_dir_>/<tag>_p<pos_>.f32 (raw float32).  No-op when NC_DUMP_LAYERS is unset.  Synchronous on
// purpose: the dump is a diagnosis tool, not a hot path.
void NemoChonk::dump_dev(const char* tag, const float* dev, size_t words) {
    // Read the directory lazily: --dump-logits sets NC_DUMP_LAYERS in dump_logits_run, AFTER the engine is
    // open (load_geometry has already run); the load_geometry read covers a variable set before the open.
    if (dump_dir_.empty()) {
        const char* d = std::getenv("NC_DUMP_LAYERS");
        if (!d || !*d) return;
        dump_dir_ = d;
    }
    std::vector<float> h(words);
    ck(cudaMemcpyAsync(h.data(), dev, words * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: dump");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: dump");
    char name[96];
    std::snprintf(name, sizeof name, "%s_p%lld.f32", tag, (long long) pos_);
    const std::string path = dump_dir_ + "\\" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("nemochonk: cannot write " + path);
    std::fwrite(h.data(), sizeof(float), words, f);
    std::fclose(f);
}

// Lot 6 (logits parity protocol): dump the post-block streams of block il.  layer_head always works on r_
// from offset 0 (the core's shift_rows() moves a half's rows there before the call), so the n rows the block
// just processed are r_[0 .. n*hc*n_embd), layout [row][stream][embd], embd fastest.  The reference's
// l_out-<il> node (llama.cpp build_trunk's cb(streams, "l_out", il)) holds the same streams as a ggml tensor
// with ne = [hc, n_embd*n_tokens], i.e. [token][embd][stream], stream fastest — the comparison script
// transposes one of the two.
void NemoChonk::dump_layer_streams(int il, int n) {
    char tag[32];
    std::snprintf(tag, sizeof tag, "poly_L%d", il);
    dump_dev(tag, r_, (size_t) n * (size_t) geo_.hc * (size_t) n_embd_);
}

// The trunk's head for a block: read the hc streams with the block's attn read weights, norm, and run the
// mixer.  Lot 3 runs the recurrent blocks' Householder mixer; lot 4 runs the attention blocks' MQA +
// lightning-indexer mixer.  Both write their output back into the streams (before the FFN read would see
// them, as the reference's build_trunk does).  Lot 5 runs the FFN sublayer here too — inside layer_head,
// because the trunk only calls moe_shared()/layer_tail() for layers with L.moe set, and this architecture
// keeps L.moe false (see load_layer): a MoE block's router shortcut is read from the streams BEFORE the
// mixer's write (the reference builds it at the top of its loop), the FFN read after it.

void NemoChonk::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const bool dense = geo_.has_dense(il), moe = geo_.has_moe(il);
    // Lot 6: the streams as they enter block 0 (the repeated token embedding) — compared against the
    // reference's "embd" node to isolate the embedding read from the block math.
    if (il == 0) dump_dev("poly_embedstreams", r_, (size_t) n * (size_t) geo_.hc * (size_t) n_embd_);
    // Lot 5: a MoE block's router shortcut — the HC read with hc_moe_read, RMSNormed with
    // ffn_pre_exp_norm — from the streams as they are BEFORE the mixer's write.
    if (moe) {
        nc_hc_read(r_, fp(B.hc_moe_read), ff_sc_, n_embd_, n, st_);
        rms_norm(ff_sc_, fp(B.ffn_pre_exp_norm), ff_sc_, n_embd_, n, rms_eps_, st_);
    }
    // HC read: cur_ = sum_s hc_attn_read[s] * r_[t][s][:], then RMSNorm with attn_norm into xn_
    nc_hc_read(r_, fp(B.hc_attn_read), cur_, n_embd_, n, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    // Lot 6: the mixer's input (the HC read RMSNormed) — compared against the reference's
    // "attn_norm-<il>" node to isolate the HC read + norm from the mixer math.
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_attn_L%d", il);
        dump_dev(tag, xn_, (size_t) n * (size_t) n_embd_);
    }
    if (rows_of_) not_implemented("layer_head mixer (step()'s multi-sequence rows, lot 6)");
    if (geo_.is_attn(il))
        run_mqa(B, il, n);
    else
        run_householder(B, il, n);
    // Lot 6: the mixer's output, before the attention HC write (poly_mixer_L<il>).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_mixer_L%d", il);
        dump_dev(tag, ao_, (size_t) n * (size_t) n_embd_);
    }
    // HC write: the mixer's output back into the streams, in place (nc_hc_write of lot 2)
    nc_hc_write(fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, r_, n_embd_, n, st_);
    // Lot 6: the streams after the attention write, before the FFN read (poly_postattn_L<il>).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_postattn_L%d", il);
        dump_dev(tag, r_, (size_t) n * (size_t) geo_.hc * (size_t) n_embd_);
    }
    if (!dense && !moe) {   // the recurrent blocks with no FFN sublayer (2, 6, 11, ...)
        dump_layer_streams(il, n);   // lot 6
        return;
    }
    // The FFN sublayer (lot 5): the HC read with hc_ffn_read, RMSNormed with ffn_norm — from the streams
    // as the mixer's write left them (the reference reads it after write(hc_attn_mix, ...)).
    nc_hc_read(r_, fp(B.hc_ffn_read), cur_, n_embd_, n, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    // Lot 6: the FFN's input (poly_ffnin_L<il>).
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_ffnin_L%d", il);
        dump_dev(tag, xn_, (size_t) n * (size_t) n_embd_);
    }
    if (dense)
        run_dense_ffn(B, il, n);
    else
        run_moe(B, il, n);
    // HC write: the FFN's output back into the streams.
    nc_hc_write(fp(B.hc_ffn_mix), fp(B.hc_ffn_write), ao_, r_, n_embd_, n, st_);
    dump_layer_streams(il, n);   // lot 6
}

// The dense FFN sublayer on xn_ (lot 5a): up -> the squared ReLU (tanh soft-clamp at 16, kernel
// nc_relu_sq_clamp) -> down, leaving the output in ao_.  The reference's build_ffn with LLM_FFN_RELU_SQR
// and no gate (up-only).  Lot 6: fine-grained dumps of the up projection, the activation and the output
// for the parity localization (poly_ffnup_ / poly_ffnact_ / poly_ffnout_).
void NemoChonk::run_dense_ffn(Block& B, int il, int n) {
    const int64_t ffd = geo_.ff_dense[(size_t) il];
    lin(B.ffn_up, xn_, ff_up_, n);
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_ffnup_L%d", il);
        dump_dev(tag, ff_up_, (size_t) n * (size_t) ffd);
    }
    nc_relu_sq_clamp(ff_up_, ff_act_, (int)((int64_t) n * ffd), 16.0f, st_);
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_ffnact_L%d", il);
        dump_dev(tag, ff_act_, (size_t) n * (size_t) ffd);
    }
    lin(B.ffn_down, ff_act_, ao_, n);
    {
        char tag[32];
        std::snprintf(tag, sizeof tag, "poly_ffnout_L%d", il);
        dump_dev(tag, ao_, (size_t) n * (size_t) n_embd_);
    }
}

// The latent MoE sublayer (lot 5a/5b).  The reference's build_moe(x, routed): the router logits and the
// latent projection both read the shortcut (ff_sc_, the ffn_pre_exp_norm read taken before the mixer's
// write); the experts work in the latent space (up-only, squared ReLU); the shared expert reads xn_ (the
// ffn_norm read); the output is shared + latent_up(rms_norm(routed)).
void NemoChonk::run_moe(Block& B, int il, int n) {
    // The router on the shortcut read: logits, then route_rows's gate 1 — sigmoid probabilities, the
    // pick on the probabilities + exp_probs_b.bias (router_bias_space "score"), the unbiased
    // probabilities of the picked experts divided by their sum (ggml's floor under it) and scaled by
    // expert_weights_scale.  ids and weights land on the card (r_ids_, r_w_).
    lin(B.ffn_gate_inp, ff_sc_, ff_logits_, n);
    route_rows(ff_logits_, geo_.n_expert, geo_.n_used, n, 1, 1.0f, fp(B.probs_b_dev), nullptr, geo_.w_norm,
               geo_.w_scale, r_ids_, r_w_, st_);
    // The latent projection of the shortcut read.
    lin(B.ffn_latent_down, ff_sc_, ff_lat_, n);
    // The shared expert on xn_: up -> squared ReLU -> down (up-only, as the dense FFN).
    const int64_t ffe = geo_.ff_exp[(size_t) il];
    lin(B.ffn_up_shexp, xn_, ff_up_, n);
    nc_relu_sq_clamp(ff_up_, ff_act_, (int)((int64_t) n * ffe), 16.0f, st_);
    lin(B.ffn_down_shexp, ff_act_, ff_shared_, n);
    // The routed experts: on the GPU through the VRAM expert cache when it is configured and every type
    // has a native_mmvq_ids kernel (lot 5c; the arena is allocated lazily on the first call), on the CPU
    // from the mapped file otherwise (lot 5b, the reference correctness path).
    if (xcap_bytes_ > 0 && xgpu_ok_)
        gpu_routed_experts(B, il, n);
    else
        cpu_routed_experts(B, il, n);
    // The routed output's RMSNorm in the latent space, latent_up back to n_embd, plus the shared expert.
    rms_norm(ff_routed_, fp(B.ffn_routed_norm), ff_routed_, geo_.latent, n, rms_eps_, st_);
    lin(B.ffn_latent_up, ff_routed_, ao_, n);
    axpy(ff_shared_, 1.0f, ao_, (int)((int64_t) n * n_embd_), true, st_);
}

// The routed experts (lot 5b): on the CPU from the mapped file.  The latent rows and the router's
// selection come down to pinned host memory; each selected expert's up rows are dequanted (strata::quant's
// dequant_row, ggml's arithmetic) and dotted with the rows that picked it — an expert several rows use is
// read once for all of them — activated (the squared ReLU, tanh soft-clamp at 16), dotted through the
// down rows and accumulated weighted into the rows' outputs; the result goes back up to ff_routed_.
// Reference correctness path: scalar dequant and double-precision dots, parallel over the unique experts
// (on_threads).  The GPU grouped kernels and the expert cache are lot 5c.
void NemoChonk::cpu_routed_experts(Block& B, int il, int n) {
    const int d = geo_.latent, f = geo_.ff_exp[(size_t) il], k = geo_.n_used, ne = geo_.n_expert;
    // Down to pinned host memory: the latent rows, the router's ids and weights.
    ck(cudaMemcpyAsync(h_lat_, ff_lat_, (size_t) n * d * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: latent to host");
    ck(cudaMemcpyAsync(h_ids_, r_ids_, (size_t) n * k * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: router ids to host");
    ck(cudaMemcpyAsync(h_w_, r_w_, (size_t) n * k * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: router weights to host");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: latent to host");

    std::memset(h_routed_, 0, (size_t) n * d * sizeof(float));

    // Group the (row, weight) pairs by expert: an expert several rows use is read once for all of them.
    std::vector<std::vector<std::pair<int, float>>> by_expert((size_t) ne);
    std::vector<int> uniq;
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = h_ids_[(size_t) t * k + j];
            const float w = h_w_[(size_t) t * k + j];
            if (e < 0 || e >= ne || w == 0.0f) continue;
            if (by_expert[(size_t) e].empty()) uniq.push_back(e);
            by_expert[(size_t) e].emplace_back(t, w);
        }
    if (uniq.empty()) return;

    // The activation, the reference's build_relu_clamp + ggml_sqr (LLM_FFN_RELU_SQR, relu_clamp 16).
    const auto act = [](float x) {
        const float v = 16.0f * std::tanh(x / 16.0f);
        const float r = v > 0.0f ? v : 0.0f;
        return r * r;
    };

    const size_t up_row = strata::quant::row_bytes((int) B.up_type, d);
    const size_t dn_row = strata::quant::row_bytes((int) B.down_type, f);

    // Warm the dequant tables on this thread before the workers touch them.
    {
        std::vector<float> warm((size_t) std::max(d, f));
        strata::quant::dequant_row((strata::quant::Type) B.up_type, B.exp_up, warm.data(), d);
        strata::quant::dequant_row((strata::quant::Type) B.down_type, B.exp_down, warm.data(), f);
    }

    // Each expert's unweighted output for its rows (combined below, on this thread: no race on h_routed_).
    std::vector<std::vector<float>> partial(uniq.size());
    on_threads((int) uniq.size(), [&](int i) {
        const int e = uniq[(size_t) i];
        const auto& rows_e = by_expert[(size_t) e];
        const uint8_t* up_e = B.exp_up + (size_t) e * B.up_stride;
        const uint8_t* dn_e = B.exp_down + (size_t) e * B.down_stride;
        std::vector<float> rowbuf((size_t) std::max(d, f));
        std::vector<float> actbuf((size_t) rows_e.size() * f);
        std::vector<float>& out = partial[(size_t) i];
        out.assign((size_t) rows_e.size() * d, 0.0f);
        // up: row r of the expert's up matrix dotted with each row's latent, activated.
        for (int r = 0; r < f; ++r) {
            strata::quant::dequant_row((strata::quant::Type) B.up_type, up_e + (size_t) r * up_row,
                                       rowbuf.data(), d);
            for (size_t q = 0; q < rows_e.size(); ++q) {
                const float* lat = h_lat_ + (size_t) rows_e[q].first * d;
                double s = 0.0;
                for (int c = 0; c < d; ++c) s += (double) rowbuf[(size_t) c] * (double) lat[c];
                actbuf[q * f + r] = act((float) s);
            }
        }
        // down: row j of the expert's down matrix dotted with each row's activation.
        for (int j = 0; j < d; ++j) {
            strata::quant::dequant_row((strata::quant::Type) B.down_type, dn_e + (size_t) j * dn_row,
                                       rowbuf.data(), f);
            for (size_t q = 0; q < rows_e.size(); ++q) {
                const float* a = actbuf.data() + q * f;
                double s = 0.0;
                for (int c = 0; c < f; ++c) s += (double) rowbuf[(size_t) c] * (double) a[c];
                out[q * d + j] = (float) s;
            }
        }
    });

    // Combine the experts' outputs, weighted, into the rows (the reference's weighted sum over the selected
    // experts).  Lot 9: each row accumulates its experts in ITS OWN router order (slot j = 0..k-1), the order a
    // token alone gets.  Lot 5b accumulated in the experts' first-appearance order over the whole call, so a row
    // of a window (or of a prompt batch) summed in another order than the same token alone, and float addition
    // is not associative: the last bits differed, and the Q8_1 roundings downstream turned them into logits that
    // differ by ~1e-2 - enough to flip a near-tie between a window's verification and the no-draft run.
    {
        std::vector<int> uidx((size_t) ne, -1);   // expert -> its place in uniq
        for (size_t i = 0; i < uniq.size(); ++i) uidx[(size_t) uniq[i]] = (int) i;
        std::vector<int> qof((size_t) n * k, -1);   // (row, slot) -> the row's place in the expert's rows
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < k; ++j) {
                const int e = h_ids_[(size_t) t * k + j];
                const float w = h_w_[(size_t) t * k + j];
                if (e < 0 || e >= ne || w == 0.0f) continue;
                const auto& rows_e = by_expert[(size_t) e];
                size_t q = 0;
                while (q < rows_e.size() && rows_e[q].first != t) ++q;   // rows_e is in row order
                qof[(size_t) t * k + j] = (int) q;
            }
        for (int t = 0; t < n; ++t) {
            float* acc = h_routed_ + (size_t) t * d;
            for (int j = 0; j < k; ++j) {
                const int q = qof[(size_t) t * k + j];
                if (q < 0) continue;
                const int e = h_ids_[(size_t) t * k + j];
                const float w = h_w_[(size_t) t * k + j];
                const float* out = partial[(size_t) uidx[(size_t) e]].data() + (size_t) q * d;
                for (int c = 0; c < d; ++c) acc[c] += w * out[c];
            }
        }
    }

    // Back up to the card.
    ck(cudaMemcpyAsync(ff_routed_, h_routed_, (size_t) n * d * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk: routed to card");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: routed to card");
}

// ---- lot 5c: the VRAM expert cache and the GPU grouped path ----

// Allocates the expert cache's VRAM arena and the per-block device pointer tables, on the first
// gpu_routed_experts call.  Sized from cudaMemGetInfo's free VRAM at that point — the engine's own
// allocations (dense weights, scratch, attention caches) are done by then — capped by NC_EXPERT_VRAM_MIB
// and leaving a 2 GiB safety margin for the attention caches' growth.  Lot 10 (NC_DRAFT_VRAM_MIB): the
// draft block's dedicated mini-cache is allocated here too, FIRST (the trunk's arena takes everything
// left up to its cap), and subtracted from what the trunk's arena sizes from.  No-op when both caches are
// disabled (caps 0), unsupported (a type without a native_mmvq_ids kernel), or already allocated.
void NemoChonk::ensure_cache_allocated() {
    const bool want_trunk = !xarena_ && xcap_bytes_ > 0 && xgpu_ok_ && xchunk_bytes_ > 0;
    const bool want_draft = !xdarena_ && xdcap_bytes_ > 0 && xdgpu_ok_ && xdchunk_bytes_ > 0;
    if (!want_trunk && !want_draft) return;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "nemochonk: cudaMemGetInfo failed: expert cache disabled, CPU experts (lot 5b)\n");
        if (want_trunk) xgpu_ok_ = false;
        if (want_draft) xdgpu_ok_ = false;
        return;
    }
    // leave a 2 GiB margin for the attention caches' growth and the engine's own needs
    const size_t margin = (size_t) 2 << 30;
    size_t usable = free_b > margin ? free_b - margin : 0;
    // Lot 10 (NC_DRAFT_VRAM_MIB): the draft block's dedicated mini-cache FIRST — the trunk's arena below
    // takes everything left up to its cap, so after it there would be nothing for the draft.
    if (want_draft) {
        size_t d_bytes = std::min(xdcap_bytes_, usable);
        d_bytes = std::min(d_bytes, (size_t) geo_.n_expert * xdchunk_bytes_);   // never over-allocate
        const int dchunks = (int) (d_bytes / xdchunk_bytes_);
        if (dchunks < geo_.n_used) {
            // a draft step picks n_used experts and a victim is never an expert the call reads: fewer
            // chunks than n_used can leave the planner no victim
            std::fprintf(stderr,
                         "nemochonk: draft expert cache: %zu MiB usable fits %d chunks of %zu bytes, fewer "
                         "than the %d experts a draft step picks: NC_DRAFT_VRAM_MIB too small, CPU draft "
                         "experts (lot 5b)\n",
                         usable >> 20, dchunks, xdchunk_bytes_, geo_.n_used);
            xdgpu_ok_ = false;
            xdcap_bytes_ = 0;
        } else {
            const size_t arena_bytes = (size_t) dchunks * xdchunk_bytes_;
            try {
                xdarena_ = (uint8_t*) dmalloc(arena_bytes, "the draft expert cache");
                usable -= arena_bytes;   // committed: the trunk's arena sizes from what remains
                Block& DB = blocks_[(size_t) geo_.n_layer];
                DB.h_xtable.assign((size_t) geo_.n_expert, nullptr);
                DB.d_xtable = (void**) dmalloc((size_t) geo_.n_expert * sizeof(void*),
                                               "the draft expert cache's device table");
                ck(cudaMemsetAsync(DB.d_xtable, 0, (size_t) geo_.n_expert * sizeof(void*), cs(st_)),
                   "nemochonk: clear the draft expert table");
                xdslots_.assign((size_t) dchunks, XSlot{});
                for (int i = 0; i < dchunks; ++i)
                    xdslots_[(size_t) i].ptr = xdarena_ + (size_t) i * xdchunk_bytes_;
                xdmap_.assign((size_t) geo_.n_expert, -1);
                xdchunks_ = dchunks;
                // two pinned staging buffers of one draft chunk each for the misses' file reads
                // (read_expert): the trunk's xstage_ buffers are sized on its own smaller xchunk_bytes_
                // and belong to load_experts(), so the draft gets its own.
                for (int i = 0; i < 2; ++i) {
                    xdstage_[i] = (uint8_t*) hmalloc(xdchunk_bytes_, "pinned memory");
                    cudaEvent_t ev = nullptr;
                    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nemochonk: draft staging event");
                    xdstage_ev_[i] = ev;
                }
                std::fprintf(stderr,
                             "nemochonk: draft expert cache (blk.%d): %d chunks of %zu bytes (%zu MiB arena, "
                             "cap %zu MiB)\n",
                             geo_.n_layer, xdchunks_, xdchunk_bytes_, arena_bytes >> 20, xdcap_bytes_ >> 20);
            } catch (const FatalGpuError&) {
                throw;
            } catch (const std::exception& ex) {
                // never block the trunk's arena: fall back to the CPU draft experts
                std::fprintf(stderr,
                             "nemochonk: draft expert cache not allocated (%s): CPU draft experts (lot 5b)\n",
                             ex.what());
                xdarena_ = nullptr;
                xdchunks_ = 0;
                xdgpu_ok_ = false;
                xdcap_bytes_ = 0;
                xdslots_.clear();
                xdmap_.clear();
                for (int i = 0; i < 2; ++i) {
                    xdstage_[i] = nullptr;
                    xdstage_ev_[i] = nullptr;
                    xdstage_busy_[i] = false;
                }
            }
        }
    }
    if (!want_trunk) return;   // draft-only configuration: the trunk's staging, read-ahead and host tier stay off
    const size_t bytes = std::min(xcap_bytes_, usable);
    xchunks_ = bytes / xchunk_bytes_;
    if (xchunks_ == 0) {
        std::fprintf(stderr,
                     "nemochonk: %zu MiB free (%zu MiB usable after the margin) fits no expert chunk "
                     "(%zu bytes): cache disabled, CPU experts (lot 5b)\n",
                     free_b >> 20, usable >> 20, xchunk_bytes_);
        xgpu_ok_ = false;
        return;
    }
    xarena_bytes_ = xchunks_ * xchunk_bytes_;
    xarena_ = (uint8_t*) dmalloc(xarena_bytes_, "the nemochonk expert cache");
    xslots_.assign(xchunks_, XSlot{});
    for (size_t i = 0; i < xchunks_; ++i) xslots_[i].ptr = xarena_ + i * xchunk_bytes_;
    xmap_.assign(xmoe_blocks_.size() * (size_t) geo_.n_expert, -1);
    // one device pointer table per MoE block, and its host staging
    for (size_t bi = 0; bi < xmoe_blocks_.size(); ++bi) {
        Block& B = blocks_[(size_t) xmoe_blocks_[bi]];
        B.h_xtable.assign((size_t) geo_.n_expert, nullptr);
        B.d_xtable = (void**) dmalloc((size_t) geo_.n_expert * sizeof(void*),
                                      "the expert cache's device table");
        ck(cudaMemsetAsync(B.d_xtable, 0, (size_t) geo_.n_expert * sizeof(void*), cs(st_)),
           "nemochonk: clear the expert table");
    }
    // Lot 9: two pinned staging buffers of 24 chunks for load_experts() (about 160 MiB in all)
    if (xloader_) {
        // NC_STAGE_ITEMS: chunks per staging group (default 24; each of the two buffers is that many chunks)
        xstage_items_ = 24;
        if (const char* si = std::getenv("NC_STAGE_ITEMS"); si && *si) xstage_items_ = std::clamp(std::atoi(si), 4, 256);
        for (int i = 0; i < 2; ++i) {
            xstage_[i] = (uint8_t*) hmalloc((size_t) xstage_items_ * xchunk_bytes_, "pinned memory");
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nemochonk: staging event");
            xstage_ev_[i] = ev;
        }
        // NC_READ_AHEAD (Opus 3, see read_ahead): 0 off, 1 (the default) a block's worth of chunks, N > 1 N chunks.
        // Allocated before the host tier, whose size leaves 6 GiB of RAM free counting this buffer.
        {
            size_t want = (size_t) geo_.n_expert;
            if (const char* ra = std::getenv("NC_READ_AHEAD"); ra && *ra) {
                const long long v = std::atoll(ra);
                want = v <= 0 ? 0 : v == 1 ? (size_t) geo_.n_expert : std::min<size_t>((size_t) v, (size_t) geo_.n_expert);
            }
            if (want > 0) {
                try {
                    xpre_ = (uint8_t*) hmalloc(want * xchunk_bytes_, "the expert read-ahead buffer");
                    xpre_chunks_ = want;
                    xpre_slot_.assign((size_t) geo_.n_expert, -1);
                    xl_touch_.assign(xmoe_blocks_.size() * (size_t) geo_.n_expert, 0);
                    std::fprintf(stderr, "nemochonk: expert read-ahead (opus 3): %zu chunks (%zu MiB pinned RAM)\n", want,
                                 (want * xchunk_bytes_) >> 20);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "nemochonk: expert read-ahead not allocated (%s): off\n", ex.what());
                    xpre_ = nullptr;
                    xpre_chunks_ = 0;
                }
            }
        }
        // NC_HOST_CACHE_MIB: the host tier (see load_experts); never more than what leaves 6 GiB of RAM free
        // (and on Windows, 2 GiB of Commit Charge free: WDDM + HIP commit ~VRAM-sized backing before this runs).
        if (const char* hm = std::getenv("NC_HOST_CACHE_MIB"); hm && *hm && std::atoll(hm) > 0) {
            const size_t req_want = (size_t) std::atoll(hm) << 20;
            size_t want = req_want;
#ifdef _WIN32
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms)) {
                const uint64_t phys_keep = (uint64_t) 6 << 30;
                const uint64_t commit_keep = (uint64_t) 2 << 30;
                const uint64_t avail_phys_cap = ms.ullAvailPhys > phys_keep ? ms.ullAvailPhys - phys_keep : 0;
                const uint64_t avail_commit_cap =
                    ms.ullAvailPageFile > commit_keep ? ms.ullAvailPageFile - commit_keep : 0;
                const uint64_t cap = std::min(avail_phys_cap, avail_commit_cap);
                if (cap < want) {
                    const char* by = avail_commit_cap < avail_phys_cap ? "Windows commit charge"
                                     : avail_phys_cap < avail_commit_cap
                                         ? "available RAM"
                                         : "available RAM and Windows commit charge";
                    std::fprintf(stderr,
                                 "nemochonk: expert host tier capped by %s: requested %zu MiB -> %zu MiB "
                                 "(availPhys %llu MiB, availCommit %llu MiB)\n",
                                 by, want >> 20, (size_t) (cap >> 20),
                                 (unsigned long long) (ms.ullAvailPhys >> 20),
                                 (unsigned long long) (ms.ullAvailPageFile >> 20));
                    want = (size_t) cap;
                }
            }
#endif
            size_t nchunks = want / xchunk_bytes_;
            if (nchunks == 0) {
                std::fprintf(stderr,
                             "nemochonk: expert host tier disabled (%zu MiB usable after cap, requested %zu MiB, "
                             "chunk %zu bytes): off\n",
                             want >> 20, req_want >> 20, xchunk_bytes_);
            } else {
                const size_t min_bytes = (size_t) 128 << 20;
                const size_t initial_chunks = nchunks;
                std::string last_err;
                while (nchunks > 0) {
                    try {
                        xhost_ = (uint8_t*) hmalloc(nchunks * xchunk_bytes_, "the expert host cache");
                        break;
                    } catch (const FatalGpuError&) {
                        throw;
                    } catch (const std::exception& ex) {
                        last_err = ex.what();
                        xhost_ = nullptr;
                        const size_t next = nchunks / 2;
                        if (next == 0 || next * xchunk_bytes_ < min_bytes) break;
                        std::fprintf(stderr,
                                     "nemochonk: expert host tier OOM at %zu chunks (%zu MiB: %s), "
                                     "retrying at %zu chunks (%zu MiB)\n",
                                     nchunks, (nchunks * xchunk_bytes_) >> 20, ex.what(), next,
                                     (next * xchunk_bytes_) >> 20);
                        nchunks = next;
                    }
                }
                if (xhost_) {
                    xhost_chunks_ = nchunks;
                    const size_t keys = xmoe_blocks_.size() * (size_t) geo_.n_expert;
                    xhost_map_.assign(keys, -1);
                    xhost_freq_.assign(keys, 0);
                    xhost_owner_.assign(nchunks, 0);
                    xhost_stamp_.assign(nchunks, 0);
                    if (nchunks < initial_chunks)
                        std::fprintf(stderr,
                                     "nemochonk: expert host tier (lot 9): %zu chunks (%zu MiB pinned RAM, "
                                     "reduced from %zu chunks after OOM)\n",
                                     nchunks, (nchunks * xchunk_bytes_) >> 20, initial_chunks);
                    else
                        std::fprintf(stderr,
                                     "nemochonk: expert host tier (lot 9): %zu chunks (%zu MiB pinned RAM)\n",
                                     nchunks, (nchunks * xchunk_bytes_) >> 20);
                } else {
                    std::fprintf(stderr, "nemochonk: expert host tier not allocated (%s): off\n", last_err.c_str());
                    xhost_chunks_ = 0;
                }
            }
        }
    }
    std::fprintf(stderr,
                 "nemochonk: expert cache (lot 5c): %zu chunks of %zu bytes (%zu MiB arena, cap %zu MiB, "
                 "%zu MiB free) over %zu MoE blocks, %d experts each\n",
                 xchunks_, xchunk_bytes_, xarena_bytes_ >> 20, xcap_bytes_ >> 20, free_b >> 20,
                 xmoe_blocks_.size(), geo_.n_expert);
}

// Ensures expert e of block il is in the VRAM cache, loading it from the mapped file on a miss (evicting
// the LRU chunk when the arena is full) and updating the block's device pointer table.  Returns the VRAM
// address of the expert's up bytes (its down bytes at + up_stride).  The block index il is mapped to the
// cache's block axis through xmoe_blocks_.
uint8_t* NemoChonk::expert_in_vram(Block& B, int il, int e) {
    // the cache's block axis index for il
    int bi = -1;
    for (size_t i = 0; i < xmoe_blocks_.size(); ++i)
        if (xmoe_blocks_[i] == il) { bi = (int) i; break; }
    if (bi < 0) throw std::runtime_error("nemochonk: expert_in_vram on a block without a MoE");
    const size_t key = (size_t) bi * (size_t) geo_.n_expert + (size_t) e;
    const int slot = xmap_[key];
    if (slot >= 0) {
        // hit: refresh the LRU tick
        ++xhit_;
        xslots_[(size_t) slot].last = ++xtick_;
        return xslots_[(size_t) slot].ptr;
    }
    // miss: find a free chunk, or evict the LRU one
    ++xmiss_;
    int victim = -1;
    for (size_t i = 0; i < xchunks_; ++i)
        if (xslots_[i].il < 0) { victim = (int) i; break; }
    if (victim < 0) {
        // the arena is full: evict the least recently used chunk
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < xchunks_; ++i)
            if (xslots_[i].last < oldest) { oldest = xslots_[i].last; victim = (int) i; }
        XSlot& out = xslots_[(size_t) victim];
        // clear the evicted expert's entry in its block's device table
        int out_bi = -1;
        for (size_t i = 0; i < xmoe_blocks_.size(); ++i)
            if (xmoe_blocks_[i] == out.il) { out_bi = (int) i; break; }
        if (out_bi >= 0) {
            const size_t out_key = (size_t) out_bi * (size_t) geo_.n_expert + (size_t) out.e;
            xmap_[out_key] = -1;
            Block& OB = blocks_[(size_t) out.il];
            OB.h_xtable[(size_t) out.e] = nullptr;
            ck(cudaMemcpyAsync(OB.d_xtable + (size_t) out.e, &OB.h_xtable[(size_t) out.e], sizeof(void*),
                               cudaMemcpyHostToDevice, cs(st_)),
               "nemochonk: clear the evicted expert's table entry");
        }
        ++xevict_;
    }
    XSlot& S = xslots_[(size_t) victim];
    // load the expert's up+down bytes from the mapped file into the chunk
    const size_t bytes = B.up_stride + B.down_stride;
    ck(cudaMemcpyAsync(S.ptr, B.exp_up + (size_t) e * B.up_stride, B.up_stride, cudaMemcpyHostToDevice,
                       cs(st_)),
       "nemochonk: load an expert's up bytes");
    ck(cudaMemcpyAsync(S.ptr + B.up_stride, B.exp_down + (size_t) e * B.down_stride, B.down_stride,
                       cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk: load an expert's down bytes");
    xbytes_ += bytes;
    S.il = il;
    S.e = e;
    S.last = ++xtick_;
    xmap_[key] = victim;
    // publish the chunk's address in the block's device table
    B.h_xtable[(size_t) e] = S.ptr;
    ck(cudaMemcpyAsync(B.d_xtable + (size_t) e, &B.h_xtable[(size_t) e], sizeof(void*),
                       cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk: publish the expert's table entry");
    return S.ptr;
}

// One miss's bytes (up then down) into dst: from the model's file through the file cache (Windows: the
// cache reads ahead in large requests, 3.2 GB/s where the mapping's page faults read a few pages at a time,
// 0.5 GB/s measured here), else, or when the file does not hold the span (the draft's own file), copied
// from the mapping.  `worker` indexes this thread's file handles.
void NemoChonk::read_expert(int worker, const Block& B, int e, uint8_t* dst) {
    const uint8_t* const src[2] = {B.exp_up + (size_t) e * B.up_stride, B.exp_down + (size_t) e * B.down_stride};
    const size_t len[2] = {B.up_stride, B.down_stride};
    for (int part = 0; part < 2; ++part) {
        uint8_t* to = dst + (part ? B.up_stride : 0);
        bool done = false;
#ifdef _WIN32
        const auto [file, off] = gg_->place(src[part]);
        if (file >= 0) {
            const size_t nfiles = gg_->paths().size();
            void*& hh = xfile_[(size_t) worker * nfiles + (size_t) file];
            if (!hh)
                hh = CreateFileA(gg_->paths()[(size_t) file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, 0, nullptr);
            if (hh && hh != INVALID_HANDLE_VALUE) {
                done = true;
                for (size_t at = 0; at < len[part] && done; ) {
                    OVERLAPPED o{};
                    o.Offset = (DWORD) (off + at);
                    o.OffsetHigh = (DWORD) ((off + at) >> 32);
                    DWORD got = 0;
                    const DWORD want = (DWORD) std::min<size_t>(len[part] - at, size_t(1) << 22);
                    if (!ReadFile((HANDLE) hh, to + at, want, &got, &o) || got == 0) done = false;
                    else at += got;
                }
            }
        }
#endif
        if (!done) std::memcpy(to, src[part], len[part]);
    }
}

// Loads the cache chunks of `miss` (the experts of block B, `slot[i]` the chunk of miss[i]).  A few misses
// are copied straight from the mapping.  Many (a prompt batch's: up to every expert of the block) go through
// two pinned staging buffers: a group of misses is read in parallel by the CPU threads, its copies to the card
// are queued (asynchronous, from pinned memory) and the next group is read into the other buffer meanwhile.
void NemoChonk::load_experts(Block& B, int bi, const std::vector<int>& miss, const std::vector<int>& slot) {
    const size_t bytes = B.up_stride + B.down_stride;
    xbytes_ += bytes * miss.size();
    // The host tier's plan for this call: from[i] is a host chunk that already holds miss[i] (copied to the card
    // straight from it), or fill[i] a host chunk the file's bytes are read into (then copied from it).
    std::vector<const uint8_t*> from(miss.size(), nullptr);
    std::vector<uint8_t*> fill(miss.size(), nullptr);
    if (xhost_) {
        const size_t ne = (size_t) geo_.n_expert;
        for (size_t i = 0; i < miss.size(); ++i) {
            const size_t key = (size_t) bi * ne + (size_t) miss[i];
            const int h = xhost_map_[key];
            if (h >= 0) {
                xhost_stamp_[(size_t) h] = xl_call_;
                from[i] = xhost_ + (size_t) h * xchunk_bytes_;
                ++xhost_hits_;
            } else {
                ++xhost_freq_[key];
                const int a = host_admit(key);
                if (a >= 0) fill[i] = xhost_ + (size_t) a * xchunk_bytes_;
            }
        }
    }
    // The read-ahead's chunks (read_ahead): pre[i] holds miss[i]'s bytes already; copied to the card from there, or
    // into the host chunk the tier admitted for it, instead of read from the file.
    std::vector<const uint8_t*> pre(miss.size(), nullptr);
    if (xpre_bi_ == bi)
        for (size_t i = 0; i < miss.size(); ++i) {
            if (from[i]) continue;
            const int c = xpre_slot_[(size_t) miss[i]];
            if (c < 0) continue;
            pre[i] = xpre_ + (size_t) c * xchunk_bytes_;
            ++xpre_used_;
            if (!fill[i]) from[i] = pre[i];
        }
    // the bytes of miss[i] that from[i] does not hold yet, into dst
    const auto bytes_of = [&](int worker, size_t i, uint8_t* dst) {
        if (pre[i]) std::memcpy(dst, pre[i], bytes);
        else read_expert(worker, B, miss[i], dst);
    };
#ifdef _WIN32
    if (xfile_.empty()) xfile_.assign((size_t) 64 * std::max<size_t>(1, gg_->paths().size()), nullptr);
#endif
    if (miss.size() < 4 || !xstage_[0]) {
        for (size_t i = 0; i < miss.size(); ++i) {
            XSlot& S = xslots_[(size_t) slot[i]];
            if (!from[i] && fill[i]) {
                bytes_of(0, i, fill[i]);
                from[i] = fill[i];
            }
            if (from[i]) {
                ck(cudaMemcpyAsync(S.ptr, from[i], bytes, cudaMemcpyHostToDevice, cs(st_)),
                   "nemochonk: copy an expert from the host tier");
                continue;
            }
            ck(cudaMemcpyAsync(S.ptr, B.exp_up + (size_t) miss[i] * B.up_stride, B.up_stride, cudaMemcpyHostToDevice,
                               cs(st_)), "nemochonk: load an expert's up bytes");
            ck(cudaMemcpyAsync(S.ptr + B.up_stride, B.exp_down + (size_t) miss[i] * B.down_stride, B.down_stride,
                               cudaMemcpyHostToDevice, cs(st_)), "nemochonk: load an expert's down bytes");
        }
        return;
    }
    // NC_READ_THREADS: readers per group (default 8, at most the CPU threads of --threads)
    static const int read_cap = [] {
        const char* v = std::getenv("NC_READ_THREADS");
        return v && *v ? std::clamp(std::atoi(v), 1, 64) : 8;
    }();
    const int nt = std::max(1, std::min(threads() > 0 ? threads() : 1, read_cap));
    int buf = 0;
    for (size_t g0 = 0; g0 < miss.size(); g0 += (size_t) xstage_items_) {
        const int m = (int) std::min<size_t>((size_t) xstage_items_, miss.size() - g0);
        if (xstage_busy_[buf]) ck(cudaEventSynchronize((cudaEvent_t) xstage_ev_[buf]), "nemochonk: staging buffer");
        uint8_t* stage = xstage_[buf];
        const int w = std::min(nt, m);
        on_threads(w, [&](int t) {
            for (int i = t; i < m; i += w) {
                const size_t j = g0 + (size_t) i;
                if (from[j]) continue;   // the host tier or the read-ahead holds it: nothing to read
                bytes_of(t, j, fill[j] ? fill[j] : stage + (size_t) i * xchunk_bytes_);
            }
        });
        for (int i = 0; i < m; ++i) {
            const size_t j = g0 + (size_t) i;
            const uint8_t* src = from[j] ? from[j] : fill[j] ? fill[j] : stage + (size_t) i * xchunk_bytes_;
            ck(cudaMemcpyAsync(xslots_[(size_t) slot[j]].ptr, src, bytes, cudaMemcpyHostToDevice, cs(st_)),
               "nemochonk: copy an expert to the card");
        }
        ck(cudaEventRecord((cudaEvent_t) xstage_ev_[buf], cs(st_)), "nemochonk: staging event");
        xstage_busy_[buf] = true;
        buf ^= 1;
    }
}

// Opus 3: reads ahead the experts of MoE block bi (B) that its last prompt batch touched and that neither the VRAM
// cache nor the host tier holds, in expert order (the file's order), into xpre_ — called while the card still runs
// the layers queued since the last MoE block, before this thread waits for the router's ids.  A prediction: an
// expert the batch does not route to was read for nothing (the counters tell how often), one it routes to that was
// not predicted is read by load_experts() as before.
void NemoChonk::read_ahead(Block& B, int bi) {
    xpre_bi_ = -1;
    const size_t ne = (size_t) geo_.n_expert;
    const uint8_t* touched = xl_touch_.data() + (size_t) bi * ne;
    std::vector<int>& want = xpre_list_;
    want.clear();
    for (size_t e = 0; e < ne && want.size() < xpre_chunks_; ++e) {
        const size_t key = (size_t) bi * ne + e;
        if (!touched[e] || xmap_[key] >= 0 || (xhost_ && xhost_map_[key] >= 0)) continue;
        want.push_back((int) e);
    }
    if (want.empty()) return;
    std::fill(xpre_slot_.begin(), xpre_slot_.end(), -1);
    for (size_t i = 0; i < want.size(); ++i) xpre_slot_[(size_t) want[i]] = (int) i;
#ifdef _WIN32
    if (xfile_.empty()) xfile_.assign((size_t) 64 * std::max<size_t>(1, gg_->paths().size()), nullptr);
#endif
    static const int read_cap = [] {
        const char* v = std::getenv("NC_READ_THREADS");
        return v && *v ? std::clamp(std::atoi(v), 1, 64) : 8;
    }();
    const int m = (int) want.size();
    const int w = std::min(m, std::max(1, std::min(threads() > 0 ? threads() : 1, read_cap)));
    on_threads(w, [&](int t) {
        for (int i = t; i < m; i += w) read_expert(t, B, want[(size_t) i], xpre_ + (size_t) i * xchunk_bytes_);
    });
    xpre_bi_ = bi;
    xpre_reads_ += (uint64_t) m;
}

// A host chunk for expert `key` (block index * n_expert + e): a free one, else the least-missed resident chunk not
// used by this call, replaced only if `key` has missed more often.  -1: none (the bytes go through staging only).
int NemoChonk::host_admit(size_t key) {
    int s = -1;
    if (xhost_used_ < xhost_chunks_) {
        s = (int) xhost_used_++;
    } else {
        uint32_t best = UINT32_MAX;
        for (size_t c = 0; c < xhost_chunks_; ++c) {
            if (xhost_stamp_[c] == xl_call_) continue;
            const uint32_t f = xhost_freq_[xhost_owner_[c]];
            if (f < best) { best = f; s = (int) c; }
        }
        // hysteresis: a sweep makes every expert miss about as often, and a plain "more than" would swap them in turn
        if (s < 0 || xhost_freq_[key] <= best + best / 2 + 2) return -1;
        xhost_map_[xhost_owner_[(size_t) s]] = -1;
        ++xhost_swaps_;
    }
    xhost_owner_[(size_t) s] = key;
    xhost_map_[key] = s;
    xhost_stamp_[(size_t) s] = xl_call_;
    ++xhost_fills_;
    return s;
}

// The routed experts of n >= group_rows_ rows, sorted by expert (lot 9, the sub-batching of Basalt #3131 with a
// different mechanism).  native_mmvq_ids runs a product for every (token, expert) pair and reads the expert's
// bytes for each of them: a 1,024-row batch reads 10,240 expert slots where 512 experts exist.  Here the pairs
// are counting-sorted by expert on the host (the ids are there for the cache anyway), the latents' Q8_1 rows are
// gathered in that order, and each expert's matrix is read once for up to 8 of its columns (native_mmvq: each
// column comes out as it would alone).  The sorted array is walked in windows of gcap_pairs_ pairs so the
// up/activation scratch stays small whatever the batch; the products stay in the sorted order and
// nc_moe_sum_sorted sums them back per token in slot order.
void NemoChonk::grouped_experts(Block& B, int il, int bi, int n) {
    const int d = geo_.latent, f = geo_.ff_exp[(size_t) il], k = geo_.n_used, ne = geo_.n_expert;
    const int rr = n * k;
    xl_cnt_.assign((size_t) ne + 1, 0);
    for (int p = 0; p < rr; ++p) ++xl_cnt_[(size_t) h_ids_[p] + 1];
    xl_start_.assign((size_t) ne + 1, 0);
    for (int e = 0; e < ne; ++e) xl_start_[(size_t) e + 1] = xl_start_[(size_t) e] + xl_cnt_[(size_t) e + 1];
    std::vector<int>& fill = xl_cnt_;   // reused as the write cursor
    for (int e = 0; e < ne; ++e) fill[(size_t) e] = xl_start_[(size_t) e];
    for (int p = 0; p < rr; ++p) {
        const int s = fill[(size_t) h_ids_[p]]++;
        h_gidx_[s] = p / k;   // the token whose latent sorted row s reads
        h_inv_[p] = s;        // the sorted row of pair p
    }
    ck(cudaMemcpyAsync(d_gidx_, h_gidx_, (size_t) rr * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk: sorted pairs to the card");
    ck(cudaMemcpyAsync(d_inv_, h_inv_, (size_t) rr * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk: pair inverse to the card");
    const size_t qd = kernels::native_q8_1_bytes(d), qf = kernels::native_q8_1_bytes(f);
    nc_gather_rows(xq_lat_, xg_, d_gidx_, rr, qd, st_);
    // the sorted pairs in windows
    for (int w0 = 0; w0 < rr; w0 += gcap_pairs_) {
        const int w1 = std::min(rr, w0 + gcap_pairs_), cntw = w1 - w0;
        // the experts that have a pair in [w0, w1): the segments of the sorted array
        const auto each_segment = [&](const auto& fn) {
            int e = (int) (std::upper_bound(xl_start_.begin(), xl_start_.end(), w0) - xl_start_.begin()) - 1;
            for (; e < ne && xl_start_[(size_t) e] < w1; ++e) {
                const int a = std::max(w0, xl_start_[(size_t) e]), b = std::min(w1, xl_start_[(size_t) e + 1]);
                if (b > a) fn(e, a, b);
            }
        };
        each_segment([&](int e, int a, int b) {
            const uint8_t* wgt = xslots_[(size_t) xmap_[(size_t) bi * ne + e]].ptr;
            for (int c = a; c < b; c += 8)
                kernels::native_mmvq((int) B.up_type, wgt, (const uint8_t*) xg_ + (size_t) c * qd,
                                     ff_gup_ + (size_t) (c - w0) * f, d, f, std::min(8, b - c), st_);
        });
        nc_relu_sq_clamp(ff_gup_, ff_gup_, cntw * f, 16.0f, st_);
        kernels::native_quantize_q8_1(ff_gup_, q8_act_, cntw * f, 1, st_);
        each_segment([&](int e, int a, int b) {
            const uint8_t* wgt = xslots_[(size_t) xmap_[(size_t) bi * ne + e]].ptr + B.up_stride;
            for (int c = a; c < b; c += 8)
                kernels::native_mmvq((int) B.down_type, wgt, (const uint8_t*) q8_act_ + (size_t) (c - w0) * qf,
                                     ff_gdown_ + (size_t) c * d, f, d, std::min(8, b - c), st_);
        });
    }
    ck(cudaMemsetAsync(ff_routed_, 0, (size_t) n * d * sizeof(float), cs(st_)), "nemochonk: clear the routed output");
    nc_moe_sum_sorted(ff_gdown_, d_inv_, r_w_, ff_routed_, d, k, n, st_);
}

// The routed experts on the GPU through the VRAM expert cache (lot 5c).  The router's selection (r_ids_,
// r_w_, on the card) comes down to pinned host memory for the cache lookup; every selected expert is
// ensured in VRAM; then the products run on the card, the latents and the activations quantized to Q8_1, the
// squared-ReLU clamp 16 in place between the up and the down, and the weighted combination into ff_routed_.
//
// Lot 9: the lookup is planned for the whole call before anything loads (hits' ticks refreshed first, so the
// victims are never experts this call reads), the misses are loaded by load_experts() (parallel reads, staged
// pinned copies), a block's device table is uploaded once instead of an entry at a time, and n >= group_rows_
// rows run the sorted grouped products (grouped_experts()) where fewer rows (decode, a window's verification)
// run the pair-by-pair native_mmvq_ids of lot 5c, whose bits a token alone gets.
//
// The pair-by-pair path's up projection reads each token's latent (shared by its n_used experts: x_every =
// n_used); the down projection reads each pair's own activation row (x_every = 1).  The expert's down bytes sit
// at + up_stride in its cache chunk (MmvqIds::offset).
void NemoChonk::gpu_routed_experts(Block& B, int il, int n) {
    ensure_cache_allocated();
    if (!xarena_) {   // the cache could not be allocated (no free VRAM): fall back to the CPU path
        cpu_routed_experts(B, il, n);
        return;
    }
    const int d = geo_.latent, f = geo_.ff_exp[(size_t) il], k = geo_.n_used, ne = geo_.n_expert;
    const int rr = n * k;
    using PClock = std::chrono::steady_clock;
    static const bool prof = [] { const char* v = std::getenv("NC_PROF"); return v && *v == '1'; }();
    xprof_ = prof;
    PClock::time_point p0{}, p1{}, p2{}, p3{};
    // Opus 3: the read-ahead, while the card runs what is queued (a prompt batch's calls only)
    int bi = -1;
    for (size_t i = 0; i < xmoe_blocks_.size(); ++i)
        if (xmoe_blocks_[i] == il) { bi = (int) i; break; }
    if (bi < 0) throw std::runtime_error("nemochonk: gpu_routed_experts on a block without a MoE");
    const bool batch_call = xloader_ && xpre_ && n >= group_rows_;
    if (batch_call) {
        const PClock::time_point r0 = PClock::now();
        read_ahead(B, bi);
        if (prof) xp_pre_ += std::chrono::duration<double, std::milli>(PClock::now() - r0).count();
    }
    if (prof) {
        const PClock::time_point w0 = PClock::now();
        ck(cudaStreamSynchronize(cs(st_)), "nemochonk: prof");
        p0 = PClock::now();
        if (batch_call) xp_wait_ += std::chrono::duration<double, std::milli>(p0 - w0).count();
    }
    // The router's selection down to pinned host memory for the cache lookup.
    ck(cudaMemcpyAsync(h_ids_, r_ids_, (size_t) rr * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: router ids to host");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: router ids to host");
    if (prof) p1 = PClock::now();
    if (batch_call) {   // what this batch touches: the next batch's read-ahead for this block
        uint8_t* touched = xl_touch_.data() + (size_t) bi * (size_t) ne;
        std::fill(touched, touched + ne, (uint8_t) 0);
        for (int p = 0; p < rr; ++p)
            if (h_ids_[p] >= 0 && h_ids_[p] < ne) touched[h_ids_[p]] = 1;
    }
    if (!xloader_) {
        // NC_LOADER=0: lot 5c's lookup, one expert at a time from the mapping
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < k; ++j) {
                const int e = h_ids_[(size_t) t * k + j];
                if (e >= 0 && e < ne) expert_in_vram(B, il, e);
            }
    } else {
        // 1. Plan: the hits first (their ticks are refreshed before any victim is picked), then a chunk for
        //    each miss, in the order the call first meets them.
        if (xl_seen_.size() != (size_t) ne) xl_seen_.assign((size_t) ne, 0);
        ++xl_call_;
        std::vector<int>& miss = xl_miss_;
        std::vector<int>& slot = xl_slot_;
        miss.clear();
        slot.clear();
        for (int p = 0; p < rr; ++p) {
            const int e = h_ids_[p];
            if (e < 0 || e >= ne) continue;
            if (xmap_[(size_t) bi * ne + e] >= 0) {
                ++xhit_;
                xslots_[(size_t) xmap_[(size_t) bi * ne + e]].last = ++xtick_;
            } else if (xl_seen_[(size_t) e] == xl_call_) {
                ++xhit_;   // met earlier in this call: it loads once
            } else {
                xl_seen_[(size_t) e] = xl_call_;
                miss.push_back(e);
                ++xmiss_;
            }
        }
        const uint64_t floor_tick = xtick_;   // a chunk touched by this call has a tick above this - never a victim
        std::vector<char> dirty(xmoe_blocks_.size(), 0);
        size_t free_at = 0;
        for (int e : miss) {
            int victim = -1;
            for (; free_at < xchunks_; ++free_at)
                if (xslots_[free_at].il < 0) { victim = (int) free_at++; break; }
            if (victim < 0) {
                uint64_t oldest = UINT64_MAX;
                for (size_t i = 0; i < xchunks_; ++i)
                    if (xslots_[i].last < oldest) { oldest = xslots_[i].last; victim = (int) i; }
                if (victim < 0 || oldest > floor_tick)
                    throw std::runtime_error(
                        "nemochonk: a call needs more experts than the cache has chunks (" + std::to_string(xchunks_) +
                        "; a call may touch all " + std::to_string(ne) +
                        " of a block's): lower --prompt-batch (a long --max-context leaves the cache fewer chunks) or "
                        "raise NC_EXPERT_VRAM_MIB");
                XSlot& out = xslots_[(size_t) victim];
                int out_bi = -1;
                for (size_t i = 0; i < xmoe_blocks_.size(); ++i)
                    if (xmoe_blocks_[i] == out.il) { out_bi = (int) i; break; }
                if (out_bi >= 0) {
                    xmap_[(size_t) out_bi * ne + out.e] = -1;
                    blocks_[(size_t) out.il].h_xtable[(size_t) out.e] = nullptr;
                    dirty[(size_t) out_bi] = 1;
                }
                ++xevict_;
            }
            XSlot& S = xslots_[(size_t) victim];
            S.il = il;
            S.e = e;
            S.last = ++xtick_;
            xmap_[(size_t) bi * ne + e] = victim;
            B.h_xtable[(size_t) e] = S.ptr;
            dirty[(size_t) bi] = 1;
            slot.push_back(victim);
        }
        // 2. Load the misses, 3. publish the tables that changed (one copy a block, not one an expert).
        if (!miss.empty()) load_experts(B, bi, miss, slot);
        for (size_t b = 0; b < dirty.size(); ++b)
            if (dirty[b]) {
                Block& DB = blocks_[(size_t) xmoe_blocks_[b]];
                ck(cudaMemcpyAsync(DB.d_xtable, DB.h_xtable.data(), (size_t) ne * sizeof(void*), cudaMemcpyHostToDevice,
                                   cs(st_)), "nemochonk: publish the expert table");
            }
    }
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: expert cache loads");
    if (prof) p2 = PClock::now();
    // The latents quantized to Q8_1 (one vector of n * d floats; row t at byte t * q8_1_bytes(d)).
    kernels::native_quantize_q8_1(ff_lat_, xq_lat_, n * d, 1, st_);
    if (xloader_ && n >= group_rows_ && n * k <= (int) ((size_t) rows_ * k)) {
        grouped_experts(B, il, bi, n);
    } else {
        // The grouped up projections: slot j = (token j/k, expert r_ids_[j]) reads the token's quantized
        // latent (x_every = k) and writes ff_gup_ + j * f.
        const kernels::MmvqIds up_ids{B.d_xtable, r_ids_, 0, xq_lat_, kernels::native_q8_1_bytes(d), k, ff_gup_,
                                      (size_t) f, false, nullptr, false};
        kernels::native_mmvq_ids((int) B.up_type, up_ids, rr, d, f, st_);
        // The squared-ReLU clamp 16 in place (the reference's build_relu_clamp + ggml_sqr).
        nc_relu_sq_clamp(ff_gup_, ff_gup_, rr * f, 16.0f, st_);
        // The activations quantized to Q8_1 (one vector of rr * f floats; row j at byte j * q8_1_bytes(f)).
        kernels::native_quantize_q8_1(ff_gup_, q8_act_, rr * f, 1, st_);
        // The grouped down projections: slot j reads its own activation row (x_every = 1) from the expert's
        // down bytes (offset up_stride) and writes ff_gdown_ + j * d.
        const kernels::MmvqIds down_ids{B.d_xtable, r_ids_, B.up_stride, q8_act_, kernels::native_q8_1_bytes(f), 1,
                                        ff_gdown_, (size_t) d, false, nullptr, false};
        kernels::native_mmvq_ids((int) B.down_type, down_ids, rr, f, d, st_);
        // The weighted combination into ff_routed_ (zeroed first: moe_sum accumulates).
        ck(cudaMemsetAsync(ff_routed_, 0, (size_t) n * d * sizeof(float), cs(st_)),
           "nemochonk: clear the routed output");
        moe_sum(ff_gdown_, r_w_, ff_routed_, d, k, n, st_);
    }
    if (prof) {
        ck(cudaStreamSynchronize(cs(st_)), "nemochonk: prof");
        p3 = PClock::now();
        const auto ms = [](PClock::time_point a_, PClock::time_point b_) {
            return std::chrono::duration<double, std::milli>(b_ - a_).count();
        };
        xp_route_ += ms(p0, p1);
        xp_load_ += ms(p1, p2);
        xp_comp_ += ms(p2, p3);
        ++xp_calls_;
        xp_rows_ += (uint64_t) n;
    }
}

// Lot 10 (NC_DRAFT_VRAM_MIB): the draft block's routed experts on the GPU through its OWN VRAM mini-cache
// (xdarena_ / xdslots_ / xdmap_), independent of the trunk's cache — gpu_routed_experts() is not reused
// because its arena, block axis (xmoe_blocks_ / xmap_) and staging (xstage_, sized on the trunk's smaller
// chunks) all belong to the trunk.  Called from run_draft_moe() with n == 1 (draft_step): the router's ids
// come down to pinned host memory, the picked experts are ensured in the draft arena (the hits' ticks are
// refreshed before any victim is picked, so a victim is never an expert this call reads), the misses are
// read from the file into the pinned staging buffers (read_expert) and copied to the card, the block's
// device table is uploaded once, and the pair-by-pair products run exactly as gpu_routed_experts()' n == 1
// path.  Falls back to cpu_routed_experts() when the mini-cache is disabled or could not be allocated.
void NemoChonk::gpu_draft_routed_experts(Block& B, int il, int n) {
    ensure_cache_allocated();
    if (!xdarena_ || !xdgpu_ok_) {   // the mini-cache could not be allocated: the CPU path
        cpu_routed_experts(B, il, n);
        return;
    }
    const int d = geo_.latent, f = geo_.ff_exp[(size_t) il], k = geo_.n_used, ne = geo_.n_expert;
    const int rr = n * k;
    // The router's selection down to pinned host memory for the cache lookup.
    ck(cudaMemcpyAsync(h_ids_, r_ids_, (size_t) rr * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
       "nemochonk: router ids to host");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: router ids to host");
    // 1. Plan: the hits first (their ticks are refreshed before any victim is picked), then a chunk for
    //    each miss, in the order the call first meets them.  xl_seen_ / xl_call_ are shared with
    //    gpu_routed_experts()' planner: the calls are sequential on this thread and the marks are per call.
    if (xl_seen_.size() != (size_t) ne) xl_seen_.assign((size_t) ne, 0);
    ++xl_call_;
    std::vector<int> miss, slot;
    for (int p = 0; p < rr; ++p) {
        const int e = h_ids_[p];
        if (e < 0 || e >= ne) continue;
        if (xdmap_[(size_t) e] >= 0) {
            ++xdhit_;
            xdslots_[(size_t) xdmap_[(size_t) e]].last = ++xdtick_;
        } else if (xl_seen_[(size_t) e] == xl_call_) {
            ++xdhit_;   // met earlier in this call: it loads once
        } else {
            xl_seen_[(size_t) e] = xl_call_;
            miss.push_back(e);
            ++xdmiss_;
        }
    }
    const uint64_t floor_tick = xdtick_;   // a chunk touched by this call has a tick above this - never a victim
    bool table_dirty = false;
    size_t free_at = 0;
    for (int e : miss) {
        int victim = -1;
        for (; free_at < (size_t) xdchunks_; ++free_at)
            if (xdslots_[free_at].il < 0) { victim = (int) free_at++; break; }
        if (victim < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < xdchunks_; ++i)
                if (xdslots_[(size_t) i].last < oldest) { oldest = xdslots_[(size_t) i].last; victim = i; }
            if (victim < 0 || oldest > floor_tick) {
                // defensive: the allocation requires xdchunks_ >= n_used, so a call (n == 1) always finds
                // a victim; if that ever changes, run this call on the CPU rather than crash the session
                std::fprintf(stderr,
                             "nemochonk: draft expert cache: a call needs more experts than its %d chunks: "
                             "this call runs on the CPU (raise NC_DRAFT_VRAM_MIB)\n",
                             xdchunks_);
                cpu_routed_experts(B, il, n);
                return;
            }
            XSlot& out = xdslots_[(size_t) victim];
            xdmap_[(size_t) out.e] = -1;
            B.h_xtable[(size_t) out.e] = nullptr;   // the draft arena holds this block's experts only
            ++xdevict_;
            table_dirty = true;
        }
        XSlot& S = xdslots_[(size_t) victim];
        S.il = il;
        S.e = e;
        S.last = ++xdtick_;
        xdmap_[(size_t) e] = victim;
        B.h_xtable[(size_t) e] = S.ptr;
        table_dirty = true;
        slot.push_back(victim);
    }
    // 2. Load the misses: read from the file into the pinned staging buffers (two, ping-pong, so the next
    //    read runs while the last copy is in flight), then one async copy a chunk.  The trunk's xstage_
    //    buffers are deliberately NOT used: they are sized on the trunk's xchunk_bytes_ < xdchunk_bytes_.
#ifdef _WIN32
    if (xfile_.empty()) xfile_.assign((size_t) 64 * std::max<size_t>(1, gg_->paths().size()), nullptr);
#endif
    int buf = 0;
    for (size_t i = 0; i < miss.size(); ++i) {
        if (xdstage_busy_[buf])
            ck(cudaEventSynchronize((cudaEvent_t) xdstage_ev_[buf]), "nemochonk: draft staging buffer");
        uint8_t* stage = xdstage_[buf];
        read_expert(0, B, miss[i], stage);
        XSlot& S = xdslots_[(size_t) slot[i]];
        ck(cudaMemcpyAsync(S.ptr, stage, xdchunk_bytes_, cudaMemcpyHostToDevice, cs(st_)),
           "nemochonk: load a draft expert");
        ck(cudaEventRecord((cudaEvent_t) xdstage_ev_[buf], cs(st_)), "nemochonk: draft staging event");
        xdstage_busy_[buf] = true;
        buf ^= 1;
    }
    xdbytes_ += (uint64_t) (B.up_stride + B.down_stride) * (uint64_t) miss.size();
    // 3. Publish the table once if any entry changed.
    if (table_dirty)
        ck(cudaMemcpyAsync(B.d_xtable, B.h_xtable.data(), (size_t) ne * sizeof(void*), cudaMemcpyHostToDevice,
                           cs(st_)), "nemochonk: publish the draft expert table");
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk: draft expert cache loads");
    // The products, exactly gpu_routed_experts()' pair-by-pair path (n == 1): the latents quantized to
    // Q8_1, the grouped up projections (slot j = (token j/k, expert r_ids_[j]) reads the token's quantized
    // latent, x_every = k), the squared-ReLU clamp 16 in place, the activations quantized to Q8_1, the
    // grouped down projections (x_every = 1, the expert's down bytes at + up_stride) and moe_sum.
    kernels::native_quantize_q8_1(ff_lat_, xq_lat_, n * d, 1, st_);
    const kernels::MmvqIds up_ids{B.d_xtable, r_ids_, 0, xq_lat_, kernels::native_q8_1_bytes(d), k, ff_gup_,
                                  (size_t) f, false, nullptr, false};
    kernels::native_mmvq_ids((int) B.up_type, up_ids, rr, d, f, st_);
    nc_relu_sq_clamp(ff_gup_, ff_gup_, rr * f, 16.0f, st_);
    kernels::native_quantize_q8_1(ff_gup_, q8_act_, rr * f, 1, st_);
    const kernels::MmvqIds down_ids{B.d_xtable, r_ids_, B.up_stride, q8_act_, kernels::native_q8_1_bytes(f), 1,
                                    ff_gdown_, (size_t) d, false, nullptr, false};
    kernels::native_mmvq_ids((int) B.down_type, down_ids, rr, f, d, st_);
    ck(cudaMemsetAsync(ff_routed_, 0, (size_t) n * d * sizeof(float), cs(st_)),
       "nemochonk: clear the routed output");
    moe_sum(ff_gdown_, r_w_, ff_routed_, d, k, n, st_);
}

// The trunk's tail: write the sublayer's output back into the streams.  Never called for this architecture:
// the trunk only calls layer_tail() for layers with L.moe set, and NemoChonk keeps L.moe false (see
// load_layer) — the whole sublayer, FFN included, runs inside layer_head (lot 5).
void NemoChonk::layer_tail(Layer&, int, int) {
    not_implemented("layer_tail (unreached: L.moe stays false, the sublayer runs in layer_head)");
}

// The model's output for `rows` tokens from row `first`: the head read of the streams (hc_head_read weighted
// sum) then the output norm.  This is the lot-2 head: fully implemented, no mixer needed.
void NemoChonk::output_rows(int first, int rows, float* h) {
    nc_hc_read(r_ + (size_t) first * geo_.hc * n_embd_, fp(hc_head_read_), cur_, n_embd_, rows, st_);
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// The router and shared-expert hooks: never called for this architecture (the trunk gates them on L.moe,
// which stays false — see load_layer); the routing runs inside layer_head via route_rows (lot 5a).
void NemoChonk::route(int, const float*, int32_t, int*, float*, float*) const {
    not_implemented("route (unreached: L.moe stays false, the router runs in layer_head, lot 5a)");
}
void NemoChonk::moe_shared(const Layer&, int, int) {
    not_implemented("moe_shared (unreached: L.moe stays false, the shared expert runs in layer_head, lot 5a)");
}

// ---- lot 7: the MTP draft block (block n_layer, the nextn.* tensors) ----

// Validates the draft block's own tensors.  The base load_shape() has already probed nextn.eh_proj.weight
// to set draft_; here we check the shapes the MTP math needs and that the block is the attention+MoE layer
// the geometry requires (parse_nemochonk_geometry enforces that already).
void NemoChonk::check_draft_block() {
    const int il = n_layer_;
    const int64_t e = n_embd_;
    struct {
        const char* name;
        int64_t a, b;
    } need[] = {
        {"nextn.eh_proj.weight", 2 * e, e},
        {"nextn.enorm.weight", e, 1},
        {"nextn.hnorm.weight", e, 1},
        {"nextn.shared_head_norm.weight", e, 1},
        {"attn_norm.weight", e, 1},
        {"ffn_norm.weight", e, 1},
    };
    for (const auto& n : need) {
        const TensorInfo* t = tensor(il, n.name);
        if (!t) throw std::runtime_error(std::string("nemochonk: the MTP draft block has no ") + n.name);
        const std::vector<int64_t> d = leading_dims(*t);
        if (d.size() < 1 || d[0] != n.a || (n.b > 1 && (d.size() < 2 || d[1] != n.b)))
            throw std::runtime_error(std::string("nemochonk: the MTP draft block's ") + n.name +
                                     " has an unexpected shape");
    }
}

// Uploads the nextn.* tensors through the base implementation (which reads exactly these tensor names),
// after the NemoChonk-specific shape check.  Then, opt-in, packs the shared output matrix into the 2-bit
// shortlist table --draft-screen scores the draft's guesses through (pick_guess), so draft_step can skip
// the native head product.
void NemoChonk::load_drafter() {
    check_draft_block();
    Engine::load_drafter();
#if !defined(STRATA_GPU_METAL)
    // --draft-screen (STRATA_POLY_DRAFT_SCREEN=1): one packed 2-bit table of output_.p's first draft_rows()
    // rows, reused by every draft step.  Only when drafting actually runs (--no-draft / --window 1 would
    // waste the table), the head's type and width are supported, and it is not packed yet (load_drafter runs
    // once per load pass; output_.p is null on the measuring pass, so this fires on the filling pass only).
    // On insufficient VRAM or any allocation failure, log and keep the native path (mtp_screen_active_ stays
    // false).  The dmalloc'd buffers stay registered in the engine's dev_allocs_ and are freed at
    // destruction, so the fallback only nulls the members.
    const bool draft_on = draft_ && opt_.draft && opt_.window != 1;
    if (!screen_table_ && draft_on && draft_head_screen_enabled() && output_.p &&
        draft_head_screen_supported(output_.type, n_embd_)) {
        const int64_t n_rows = (int64_t) draft_rows();
        const size_t tbl_bytes = draft_head_screen_bytes(n_embd_, n_rows);
        bool fits = true;
        sync_st("nemochonk: draft screen check");
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b < tbl_bytes + (size_t(256) << 20)) {
                std::fprintf(stderr,
                             "nemochonk: --draft-screen needs %.1f MiB (+256 MiB margin), only %.1f MiB free; "
                             "keeping the native draft head\n",
                             (double) tbl_bytes / 1048576.0, (double) free_b / 1048576.0);
                fits = false;
            }
        } else {
            (void) cudaGetLastError();
        }
        if (fits) {
            try {
                screen_table_ = dmalloc(tbl_bytes, "nemochonk: 2-bit draft screen table");
                const size_t sc_bytes = std::max(draft_head_screen_top1_scratch_bytes(n_rows),
                                                 draft_head_screen_topk_scratch_bytes(n_rows, 1));
                screen_scratch_ = dmalloc(sc_bytes, "nemochonk: draft screen scratch");
                mtp_top_val_ = (float*) dmalloc(16 * sizeof(float), "nemochonk: draft screen top_val");
                mtp_top_tok_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "nemochonk: draft screen top_tok");
                d_screen_id_ = (int32_t*) dmalloc(sizeof(int32_t), "nemochonk: draft screen id");
                d_screen_logit_ = (float*) dmalloc(sizeof(float), "nemochonk: draft screen logit");
                d_screen_prob_ = (float*) dmalloc(sizeof(float), "nemochonk: draft screen prob");
                screen_xq_ = dmalloc(kernels::native_q8_1_bytes(n_embd_, 1), "nemochonk: draft screen x_q8_1");
                draft_head_screen_pack(output_.p, output_.type, n_embd_, output_.n_out, nullptr, n_rows,
                                       screen_table_, st_);
                ck(cudaStreamSynchronize(cs(st_)), "nemochonk: draft screen pack");
                screen_rows_ = n_rows;
                mtp_screen_active_ = true;
                std::fprintf(stderr, "nemochonk: --draft-screen active (%lld rows x %d, %.1f MiB)\n",
                             (long long) screen_rows_, n_embd_,
                             (double) draft_head_screen_bytes(n_embd_, screen_rows_) / 1048576.0);
            } catch (const std::exception& e) {
                std::fprintf(stderr,
                             "nemochonk: --draft-screen setup failed (%s); keeping the native draft head\n",
                             e.what());
                screen_table_ = nullptr;
                screen_scratch_ = nullptr;
                mtp_top_val_ = nullptr;
                mtp_top_tok_ = nullptr;
                d_screen_id_ = nullptr;
                d_screen_logit_ = nullptr;
                d_screen_prob_ = nullptr;
                screen_xq_ = nullptr;
                screen_rows_ = 0;
                mtp_screen_active_ = false;
            }
        }
    }
#endif
}

// The draft block's MQA mixer at an explicit position (the draft token sits at pos_ + i, not pos_).  Same
// math as run_mqa — the projections, the K/V and indexer-K cache stores, the top-k indexer past idx_topk
// positions, the MQA attention and the output projection — but the position comes from the caller because
// the core's draft_step/draft_rows pass pos_ + i while run_mqa reads the member pos_.
void NemoChonk::run_draft_mqa(Block& B, int64_t pos, int n) {
    const int64_t saved = pos_;
    pos_ = pos;
    run_mqa(B, n_layer_, n);
    pos_ = saved;
}

// The draft block's MoE sublayer (lot 7).  The reference's build_mtp wires it differently from the trunk's
// MoE blocks: the router and the latent projection read `routed` = RMSNorm(x, ffn_pre_exp_norm) where x is
// the nextn.eh_proj output (NOT the post-attention residual), and the shared expert reads `cur` =
// RMSNorm(residual, ffn_norm).  The expert math itself (latent space, up-only squared ReLU clamp 16, routed
// norm, latent_up, shared expert in the model's space) is the same as run_moe.
//
// Inputs:  fo_   = cur    = RMSNorm(residual, ffn_norm)   (the shared expert's input)
//          ff_sc_ = routed = RMSNorm(x, ffn_pre_exp_norm)  (the router's and latent projection's input)
// Output:  ao_   = shared + latent_up(RMSNorm(routed_experts(latent)))
void NemoChonk::run_draft_moe(Block& B, int il, int n) {
    // The router on `routed` (ff_sc_): logits, then route_rows's gate 1 — same as run_moe.
    lin(B.ffn_gate_inp, ff_sc_, ff_logits_, n);
    route_rows(ff_logits_, geo_.n_expert, geo_.n_used, n, 1, 1.0f, fp(B.probs_b_dev), nullptr, geo_.w_norm,
               geo_.w_scale, r_ids_, r_w_, st_);
    // The latent projection of `routed`.
    lin(B.ffn_latent_down, ff_sc_, ff_lat_, n);
    // The shared expert on `cur` (fo_): up -> squared ReLU clamp 16 -> down.
    const int64_t ffe = geo_.ff_exp[(size_t) il];
    lin(B.ffn_up_shexp, fo_, ff_up_, n);
    nc_relu_sq_clamp(ff_up_, ff_act_, (int)((int64_t) n * ffe), 16.0f, st_);
    lin(B.ffn_down_shexp, ff_act_, ff_shared_, n);
    // The routed experts: GPU through the draft block's own VRAM mini-cache when NC_DRAFT_VRAM_MIB
    // configured one (lot 10), else through the trunk's cache when NC_DRAFT_CACHE=1 shares it (gpu_ok),
    // else CPU from the mapped file.  The draft block's MXFP4 experts may not have a GPU kernel even when
    // the trunk's IQ2_S/IQ3_S do — the per-block checks keep the trunk on GPU and the draft on CPU in that
    // case.  The condition reads the configuration, not xdarena_: the arena is allocated lazily on the
    // first call, and gpu_draft_routed_experts() falls back to the CPU path itself when the allocation
    // failed.
    const bool gpu_ok = xcap_bytes_ > 0 && xgpu_ok_ && (xdraft_cached_ || il < geo_.n_layer) &&
        kernels::native_mmvq_ids_supported((int) B.up_type) &&
        kernels::native_mmvq_ids_supported((int) B.down_type);
    if (xdcap_bytes_ > 0 && xdgpu_ok_)
        gpu_draft_routed_experts(B, il, n);
    else if (gpu_ok)
        gpu_routed_experts(B, il, n);
    else
        cpu_routed_experts(B, il, n);
    // The routed output's RMSNorm in the latent space, latent_up back to n_embd, plus the shared expert.
    rms_norm(ff_routed_, fp(B.ffn_routed_norm), ff_routed_, geo_.latent, n, rms_eps_, st_);
    lin(B.ffn_latent_up, ff_routed_, ao_, n);
    axpy(ff_shared_, 1.0f, ao_, (int)((int64_t) n * n_embd_), true, st_);
}

// Stores the draft block's K/V and indexer-K for n tokens at [pos, pos + n), from xn_ (prepared by
// draft_input: xn_ = RMSNorm(x, attn_norm)).  Called by draft_rows after the trunk has processed tokens, to
// populate the draft block's own caches; the projections are the first half of run_draft_mqa.
void NemoChonk::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    const int hd = geo_.head_dim;
    const int idim = geo_.idx_dim;
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    lin(B.attn_k, xn_, mq_k_, n, xq_);
    lin(B.attn_v, xn_, mq_v_, n, xq_);
    if (kv_q4_) {
        store_q4(mq_k_, B.mqa_k_q4, hd, pos, n, st_);
        store_q4(mq_v_, B.mqa_v_q4, hd, pos, n, st_);
    } else if (kv_q8_) {
        store_q8(mq_k_, B.mqa_k_q8, B.mqa_k_s, hd, pos, n, st_);
        store_q8(mq_v_, B.mqa_v_q8, B.mqa_v_s, hd, pos, n, st_);
    } else {
        ck(cudaMemcpyAsync(B.mqa_k + (size_t) pos * hd, mq_k_, (size_t) n * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "nemochonk: store draft mqa k");
        ck(cudaMemcpyAsync(B.mqa_v + (size_t) pos * hd, mq_v_, (size_t) n * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "nemochonk: store draft mqa v");
    }
    lin(B.idx_attn_k, xn_, iq_k_, n, xq_);
    layer_norm(iq_k_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), iq_k_, idim, n, geo_.norm_eps, st_);
    if (kv_q4_ || kv_q8_) {
        store_q8(iq_k_, B.idx_k_q8, B.idx_k_s, idim, pos, n, st_);
    } else {
        ck(cudaMemcpyAsync(B.idx_k + (size_t) pos * idim, iq_k_, (size_t) n * idim * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "nemochonk: store draft indexer k");
    }
}

// The draft block's attention at an explicit position: the full mixer (projections, cache stores, indexer,
// attention, output projection) from xn_ into ao_.  Called by draft_step.
void NemoChonk::block_attend(int64_t pos, int n) {
    run_draft_mqa(blocks_[(size_t) n_layer_], pos, n);
}

// The draft block over the trunk's tokens after an eval/window: prepares each token's input through
// draft_input (the nextn.eh_proj of the normed embedding and trunk output) and stores the block's K/V via
// block_rows, so the draft block's own caches cover the same positions as the trunk's.  Then shifts the
// last trunk output into hn_[0..n_embd) for the next draft() call, as the base implementation does.
//
// The h offset is hn_ + n_embd_ + first * n_embd_: the core's eval() writes the trunk's outputs at
// hn_ + n_embd_ (output_rows(0, n, hn_ + n_embd_)), so token first's trunk output sits at
// hn_ + n_embd_ + first * n_embd_ — the base draft_rows passes hn_ + first * n_embd_, one n_embd_ short.
void NemoChonk::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + e + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through the full MTP draft block, at pos_ + i.  The math follows the reference's build_mtp:
//   x       = nextn.eh_proj([RMSNorm(embd, enorm); RMSNorm(h, hnorm)])     (draft_input)
//   cur_att = RMSNorm(x, attn_norm)                                          (draft_input leaves it in xn_)
//   residual = x + MQA(cur_att)                                              (block_attend -> ao_)
//   cur     = RMSNorm(residual, ffn_norm)                                    (-> fo_)
//   routed  = RMSNorm(x, ffn_pre_exp_norm)                                   (-> ff_sc_)
//   out     = residual + MoE(cur, routed)                                    (run_draft_moe -> ao_)
//   own     = RMSNorm(out, nextn.shared_head_norm)                           (-> hn_ + n_embd_)
//   logits  = output(own)                                                    (-> d_logits_)
// The core's draft_step cannot be reused: its moe_router/moe_shared/moe calls are the core's L.moe-gated
// hooks, which this architecture keeps false (the whole sublayer runs through this class's own wiring).
// The logits go to d_logits_ (this class's own buffer), not the shared logits_ scratch (isolation, see
// alloc_caches).  pick_guess() reads the guess from d_logits_.
void NemoChonk::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
#if !defined(STRATA_GPU_METAL)
    mtp_draw_slot_ = i;   // the stochastic draw's counter salt (read by pick_guess)
    mtp_drew_stochastic_ = false;
#endif
    // 1. draft_input: e = RMSNorm(embd, enorm), h = RMSNorm(hidden, hnorm), x = eh_proj([e; h]),
    //    xn_ = RMSNorm(x, attn_norm).  Returns x (points into r_).
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    // Save x (the eh_proj output): run_draft_moe needs it for routed = RMSNorm(x, ffn_pre_exp_norm), and
    // the residual add below overwrites x in place.
    ck(cudaMemcpyAsync(cur_, x, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "nemochonk: save draft x");
    // 2. The MQA mixer on xn_ -> ao_ (stores K/V at pos_ + i in the draft block's own caches).
    block_attend(pos_ + i, 1);
    // 3. residual = x + ao_ (x is overwritten in place; the eh_proj output is safe in cur_).
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    // Save residual into xn_ (xn_ held RMSNorm(x, attn_norm), consumed by the mixer).
    ck(cudaMemcpyAsync(xn_, x, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "nemochonk: save draft residual");
    // 4. cur = RMSNorm(residual, ffn_norm) -> fo_ (the shared expert's input).
    rms_norm(x, fp(L.ffn_norm), fo_, n_embd_, 1, rms_eps_, st_);
    // 5. routed = RMSNorm(x_ehproj, ffn_pre_exp_norm) -> ff_sc_ (the router's and latent projection's input).
    rms_norm(cur_, fp(B.ffn_pre_exp_norm), ff_sc_, n_embd_, 1, rms_eps_, st_);
    // 6. The MoE sublayer -> ao_.
    run_draft_moe(B, n_layer_, 1);
    // 7. out = residual + ao_ (xn_ still holds the residual).
    axpy(ao_, 1.f, xn_, n_embd_, true, st_);
    // 8. own = RMSNorm(out, nextn.shared_head_norm) -> hn_ + n_embd_.
    rms_norm(xn_, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    // 9. The guess's logits from the shared output matrix, into this class's own buffer.  n_out is
    //    draft_rows() (the getter): the whole vocabulary by default (guess_vocab() = 0, lot 8), NC_DRAFT_VOCAB=N
    //    limits it.  Lot 7 limited it to 131072 to hide a divergence blamed on n_out = 262144; the cause was
    //    the recurrent mixer's missing window snapshots (see run_householder).
#if !defined(STRATA_GPU_METAL)
    if (mtp_screen_active_) {
        // --draft-screen: pick_guess() scores own through the packed 2-bit shortlist and rescores exactly
        // against output_.p, so the native head product is skipped.  Quantize own to Q8_1 for the screening
        // pass into screen_xq_ (not xq_: xq_ belongs to the mixer's projections and would collide).
        kernels::native_quantize_q8_1(own, screen_xq_, n_embd_, 1, st_);
        draft_logits_rows_ = (int) screen_rows_;
        return;
    }
#endif
    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, d_logits_, 1);
    finish_logits(d_logits_, 1);
    draft_logits_rows_ = (int) head.n_out;
}

// Lot 7: picks the draft's guess from d_logits_ (the draft's own logits buffer, written by draft_step)
// instead of the shared logits_ scratch.  Returns true so the core's draft() does not re-pick from logits_.
// Off Metal, --draft-screen replaces the native product with the 2-bit shortlist + exact rescoring, and
// --leviathan --stochastic-mtp (dflash2_draw_context()'s temperature > 0) draws the guess stochastically
// from the exact top-16 instead of the greedy argmax, keeping the 16-entry proposal for on_draft_picked().
bool NemoChonk::pick_guess(Likeliest* out) {
#if !defined(STRATA_GPU_METAL)
    mtp_drew_stochastic_ = false;
    const auto& dctx = dflash2_draw_context();
    const bool want_stoch = dctx.temperature > 0.0f;
    if (mtp_screen_active_) {
        if (want_stoch) {
            // 2-bit shortlist top-16 + exact rescoring against output_.p, then the Philox draw over the
            // exact top-16 (the proposal goes to d_mtp_q_ids_/d_mtp_q_p_ for on_draft_picked).
            ensure_leviathan_scratch();
            draft_head_screen_topk(screen_table_, output_.p, output_.type, screen_xq_, hn_ + n_embd_, n_embd_,
                                   screen_rows_, 1, 16, output_.scale, nullptr, screen_scratch_, mtp_top_val_,
                                   mtp_top_tok_, st_);
            draft_head_screen_sample_topk16(mtp_top_val_, mtp_top_tok_, 16, dctx.temperature, dctx.seed,
                                            dctx.counter + (uint64_t) mtp_draw_slot_, d_screen_id_,
                                            d_screen_prob_, d_mtp_q_ids_, d_mtp_q_p_, st_);
            ck(cudaMemcpyAsync(&out->token, d_screen_id_, sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "nemochonk: draft screen id to host");
            ck(cudaMemcpyAsync(&out->prob, d_screen_prob_, sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "nemochonk: draft screen prob to host");
            ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "nemochonk: mtp q_ids to host");
            ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "nemochonk: mtp q_p to host");
            ck(cudaStreamSynchronize(cs(st_)), "nemochonk: draft pick to host");
            mtp_drew_stochastic_ = true;
            return true;
        }
        // Greedy: the screen's exact argmax + softmax probability over all screen_rows_ rows.
        draft_head_screen_top1(screen_table_, output_.p, output_.type, screen_xq_, hn_ + n_embd_, n_embd_,
                               screen_rows_, output_.scale, nullptr, screen_scratch_, d_screen_id_,
                               d_screen_logit_, d_screen_prob_, st_);
        ck(cudaMemcpyAsync(&out->token, d_screen_id_, sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk: draft screen id to host");
        ck(cudaMemcpyAsync(&out->prob, d_screen_prob_, sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk: draft screen prob to host");
        ck(cudaStreamSynchronize(cs(st_)), "nemochonk: draft pick to host");
        return true;
    }
    if (want_stoch) {
        // --leviathan --stochastic-mtp without --draft-screen: the exact top-16 draw straight from
        // d_logits_.  q4_mtp_logits_topk16_sample takes a Likeliest* (out is the engine's pinned h_guess_,
        // which its kernels write directly, like likeliest() below), not separate id/prob pointers.
        ensure_leviathan_scratch();
        const int64_t nrows = draft_logits_rows_ > 0 ? (int64_t) draft_logits_rows_ : (int64_t) output_.n_out;
        q4_mtp_logits_topk16_sample(d_logits_, nullptr, nrows, dctx.temperature, dctx.seed,
                                    dctx.counter + (uint64_t) mtp_draw_slot_, mtp_topk_scratch_, out,
                                    d_mtp_q_ids_, d_mtp_q_p_, st_);
        ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk: mtp q_ids to host");
        ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk: mtp q_p to host");
        ck(cudaStreamSynchronize(cs(st_)), "nemochonk: draft pick to host");
        mtp_drew_stochastic_ = true;
        return true;
    }
#endif
    likeliest(d_logits_, draft_logits_rows_ > 0 ? draft_logits_rows_ : (int) output_.n_out, out, st_);
    return true;
}

#if !defined(STRATA_GPU_METAL)
// The tiny Leviathan buffers, on first stochastic pick: q4_mtp_logits_topk16_sample's 8 KiB scratch and
// the draw's 16-entry proposal on the card (~9 KiB all told).
void NemoChonk::ensure_leviathan_scratch() {
    if (!d_mtp_q_ids_) {
        d_mtp_q_ids_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "nemochonk: Leviathan q_ids");
        d_mtp_q_p_ = (float*) dmalloc(16 * sizeof(float), "nemochonk: Leviathan q_p");
    }
    if (!mtp_topk_scratch_)
        mtp_topk_scratch_ = dmalloc(q4_mtp_logits_topk16_scratch_bytes(), "nemochonk: Leviathan topk scratch");
}

// Publishes the stochastic draw's 16-entry proposal into dflash2_draw_context() for Leviathan's rejection
// sampling.  Called by the core's draft() right after pick_guess(), on the same thread, once the stream is
// synced (engine.cpp: draft_step -> pick_guess -> sync_st("draft") -> on_draft_picked(i)).
void NemoChonk::on_draft_picked(int i) {
    if (!mtp_drew_stochastic_) return;
    mtp_drew_stochastic_ = false;
    if (i < 0 || i >= DFlash2Drafter::kMaxDrafts) return;
    auto& dctx = dflash2_draw_context();
    std::memcpy(dctx.q_ids + (size_t) i * 16u, h_mtp_q_ids_, 16u * sizeof(int32_t));
    std::memcpy(dctx.q_p + (size_t) i * 16u, h_mtp_q_p_, 16u * sizeof(float));
    dctx.n_drafts = std::max(dctx.n_drafts, i + 1);
    dctx.top_k = 16;
    dctx.valid = true;
}
#endif

}  // namespace strata::poly
