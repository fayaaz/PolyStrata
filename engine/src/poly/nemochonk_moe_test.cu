// src/poly/nemochonk_moe_test.cu - the NemoChonk FFN/MoE sublayer's new kernels (lot 5a: the squared-ReLU
// activation nc_relu_sq_clamp, and the router route_rows taken at gate 1 — sigmoid probabilities, the pick
// on the probabilities + exp_probs_b.bias, the unbiased probabilities normalized and scaled by
// expert_weights_scale) against CPU oracles written from the reference math (llama.cpp's llama-graph.cpp
// build_relu_clamp + ggml_sqr for LLM_FFN_RELU_SQR with relu_clamp 16, and build_moe_ffn's SIGMOID gating
// with the bias on the probabilities, master 752103e9) in double precision.  Synthetic tensors at the real
// geometry (512 experts top-10, bias, norm, scale 3.16 — the real GGUF's metadata) and small ones, with
// ties injected.  Lot 5b: the CPU routed experts' math pattern.  Lot 5c: the GPU grouped routed experts'
// chain (native_mmvq_ids up -> nc_relu_sq_clamp -> native_quantize_q8_1 -> native_mmvq_ids down -> moe_sum)
// and the expert cache's LRU logic.
//
// usage: poly_nemochonk_moe_test   (exit 0: all agree; exit 77: no HIP device, skip)
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#ifdef NC_MOE_HAVE_QUANT
#include "strata/quant/dequant.hpp"
#include <cuda_fp16.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace k = strata::poly;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}

template <typename T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return v;
}

void free_dev(void* p) { (void) cudaFree(p); }

double max_rel_err(const std::vector<float>& a, const std::vector<double>& b) {
    double most = 0.0, largest = 0.0;
    for (double v : b) largest = std::max(largest, std::fabs(v));
    if (largest == 0.0) largest = 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (d > most) most = d;
    }
    return most / largest;
}

// ---- nc_relu_sq_clamp: y = (relu(limit * tanh(x / limit)))^2 ----

int test_relu_sq(std::mt19937& rng, int n, float limit, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n);
    for (float& v : x) v = nd(rng) * 8.0f;   // spread wide enough to exercise the tanh clamp and the ReLU
    // a few exact edge values
    if (n >= 6) {
        x[0] = 0.0f; x[1] = -100.0f; x[2] = 100.0f; x[3] = limit; x[4] = -limit; x[5] = 1e-30f;
    }
    float* dx = up(x);
    float* dy = dev<float>((size_t) n);
    k::nc_relu_sq_clamp(dx, dy, n, limit, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> y = down(dy, (size_t) n);

    // CPU oracle (double): the reference's build_relu_clamp then ggml_sqr.
    std::vector<double> ref((size_t) n);
    for (int i = 0; i < n; ++i) {
        const double v = (double) limit * std::tanh((double) x[i] / (double) limit);
        const double r = v > 0.0 ? v : 0.0;
        ref[(size_t) i] = r * r;
    }
    const double err = max_rel_err(y, ref);
    const bool ok = err < 1e-5;
    std::fprintf(stderr, "  %-22s n=%6d limit=%5.1f: err %.3e %s\n", tag, n, (double) limit, err,
                 ok ? "OK" : "FAIL");
    free_dev(dx); free_dev(dy);
    return ok ? 0 : 1;
}

// ---- route_rows at gate 1 (NemoChonk's router) ----
// Oracle (double), from build_moe_ffn with SIGMOID gating and the bias on the probabilities
// (router_bias_space "score"): probs = sigmoid(logits); pick = probs + bias; the n_used largest picks
// (the lower expert first among equals); weights = the UNBIASED probs of the picked experts, divided by
// their sum (floored at ggml's 6.103515625e-5) when norm, times w_scale.

int test_route(std::mt19937& rng, int n_expert, int n_used, int rows, bool norm, float w_scale,
               bool inject_ties, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> logits((size_t) rows * n_expert), bias((size_t) n_expert);
    for (float& v : logits) v = nd(rng);
    for (float& v : bias) v = nd(rng) * 0.1f;
    if (inject_ties && n_expert >= 4) {
        // exact ties: identical logits give identical sigmoid probabilities and identical picks
        for (int t = 0; t < rows; ++t) {
            logits[(size_t) t * n_expert + 1] = logits[(size_t) t * n_expert + 0];
            logits[(size_t) t * n_expert + 3] = logits[(size_t) t * n_expert + 2];
        }
        bias[1] = bias[0];
        bias[3] = bias[2];
    }
    float* dl = up(logits);
    float* db = up(bias);
    int32_t* dids = dev<int32_t>((size_t) rows * n_used);
    float* dw = dev<float>((size_t) rows * n_used);
    k::route_rows(dl, n_expert, n_used, rows, 1, 1.0f, db, nullptr, norm, w_scale, dids, dw, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<int32_t> ids = down(dids, (size_t) rows * n_used);
    std::vector<float> w = down(dw, (size_t) rows * n_used);

    // CPU oracle (double).
    int fails = 0;
    double worst = 0.0;
    for (int t = 0; t < rows; ++t) {
        std::vector<double> probs((size_t) n_expert), pick((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            const double x = (double) logits[(size_t) t * n_expert + e];
            probs[(size_t) e] = 1.0 / (1.0 + std::exp(-x));
            pick[(size_t) e] = probs[(size_t) e] + (double) bias[(size_t) e];
        }
        std::vector<int> ord((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) ord[(size_t) e] = e;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (pick[(size_t) a] != pick[(size_t) b]) return pick[(size_t) a] > pick[(size_t) b];
            return a < b;   // the lower expert first among equals
        });
        double sum = 0.0;
        for (int j = 0; j < n_used; ++j) sum += probs[(size_t) ord[(size_t) j]];
        const double denom = norm ? std::max(sum, 6.103515625e-5) : 1.0;
        for (int j = 0; j < n_used; ++j) {
            const int e = ord[(size_t) j];
            double ref = probs[(size_t) e] / denom;
            if (w_scale != 0.0f) ref *= (double) w_scale;
            const int got_id = ids[(size_t) t * n_used + j];
            const double got_w = (double) w[(size_t) t * n_used + j];
            if (got_id != e) {
                std::fprintf(stderr, "  %s row %d slot %d: id %d, oracle %d FAIL\n", tag, t, j, got_id, e);
                ++fails;
                continue;
            }
            const double d = std::fabs(got_w - ref);
            if (d > worst) worst = d;
        }
    }
    // relative to the largest weight (weights are O(w_scale))
    double largest = 1.0;
    for (float v : w) largest = std::max(largest, (double) std::fabs(v));
    const double err = worst / largest;
    const bool ok = fails == 0 && err < 1e-5;
    std::fprintf(stderr, "  %-24s experts=%3d used=%2d rows=%2d norm=%d scale=%.2f ties=%d: err %.3e %s\n",
                 tag, n_expert, n_used, rows, (int) norm, (double) w_scale, (int) inject_ties, err,
                 ok ? "OK" : "FAIL");
    free_dev(dl); free_dev(db); free_dev(dids); free_dev(dw);
    return ok ? 0 : 1;
}

#ifdef NC_MOE_HAVE_QUANT
// ---- the CPU routed experts' math pattern (lot 5b) ----
// NemoChonk::cpu_routed_experts reads each selected expert's up rows ([latent] values a row, ff_exp rows an
// expert) and down rows ([ff_exp] values a row, latent rows an expert) from the mapped file with
// strata::quant::dequant_row, dots them with the rows' latents / activations in double, applies the squared
// ReLU (tanh soft-clamp 16) between, and accumulates the experts weighted.  This test runs the same pattern
// on synthetic Q8_0 experts (hand-encoded) with the same stride math, against a double oracle over the
// manually dequanted values.  (The method itself is exercised end-to-end by the partial run on the real
// GGUF's IQ2_S/IQ3_S experts; the quant layer's own self-check covers the IQ dequantizers.)

void q8_0_encode_row(const float* x, int n, uint8_t* out) {
    // n a multiple of 32; per block of 32: an fp16 scale then 32 int8 quants (ggml's block_q8_0, 34 bytes).
    for (int b = 0; b < n / 32; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        const __half h = __float2half(scale);
        std::memcpy(out + b * 34, &h, 2);
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lround(xb[i] * inv);
            q = std::max(-127, std::min(127, q));
            out[b * 34 + 2 + i] = (uint8_t) (int8_t) q;
        }
    }
}

int test_cpu_expert_chain(std::mt19937& rng, int d, int f, int n_experts, int rows, int k, const char* tag) {
    namespace Q = strata::quant;
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t up_row = Q::row_bytes((int) Q::Type::Q8_0, d);
    const size_t dn_row = Q::row_bytes((int) Q::Type::Q8_0, f);
    if (up_row != (size_t) (d / 32) * 34 || dn_row != (size_t) (f / 32) * 34) {
        std::fprintf(stderr, "  %s: row_bytes(Q8_0) unexpected (%zu, %zu) FAIL\n", tag, up_row, dn_row);
        return 1;
    }
    // the rows' latents, the router's ids and weights
    std::vector<float> lat((size_t) rows * d), w((size_t) rows * k);
    std::vector<int> ids((size_t) rows * k);
    for (float& v : lat) v = nd(rng);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < k; ++j) {
            ids[(size_t) t * k + j] = (int) (rng() % (uint32_t) n_experts);
            w[(size_t) t * k + j] = 0.05f + 0.1f * (float) (rng() % 100u) / 100.0f;
        }
    // the experts' float matrices, then their Q8_0 encodings with the method's strides
    std::vector<float> up_f((size_t) n_experts * f * d), dn_f((size_t) n_experts * d * f);
    for (float& v : up_f) v = nd(rng) * 0.05f;
    for (float& v : dn_f) v = nd(rng) * 0.05f;
    const size_t up_stride = (size_t) f * up_row, dn_stride = (size_t) d * dn_row;
    std::vector<uint8_t> up_q((size_t) n_experts * up_stride), dn_q((size_t) n_experts * dn_stride);
    for (int e = 0; e < n_experts; ++e) {
        for (int r = 0; r < f; ++r)
            q8_0_encode_row(up_f.data() + ((size_t) e * f + r) * d, d, up_q.data() + (size_t) e * up_stride + (size_t) r * up_row);
        for (int r = 0; r < d; ++r)
            q8_0_encode_row(dn_f.data() + ((size_t) e * d + r) * f, f, dn_q.data() + (size_t) e * dn_stride + (size_t) r * dn_row);
    }
    const auto act = [](float x) {
        const float v = 16.0f * std::tanh(x / 16.0f);
        const float r = v > 0.0f ? v : 0.0f;
        return r * r;
    };
    // the method's pattern: dequant_row + double dots, per (row, slot)
    std::vector<float> got((size_t) rows * d, 0.0f), rowbuf((size_t) std::max(d, f)), actbuf((size_t) f);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = ids[(size_t) t * k + j];
            const float wt = w[(size_t) t * k + j];
            const uint8_t* up_e = up_q.data() + (size_t) e * up_stride;
            const uint8_t* dn_e = dn_q.data() + (size_t) e * dn_stride;
            for (int r = 0; r < f; ++r) {
                Q::dequant_row(Q::Type::Q8_0, up_e + (size_t) r * up_row, rowbuf.data(), d);
                double s = 0.0;
                for (int c = 0; c < d; ++c) s += (double) rowbuf[(size_t) c] * (double) lat[(size_t) t * d + c];
                actbuf[(size_t) r] = act((float) s);
            }
            for (int r = 0; r < d; ++r) {
                Q::dequant_row(Q::Type::Q8_0, dn_e + (size_t) r * dn_row, rowbuf.data(), f);
                double s = 0.0;
                for (int c = 0; c < f; ++c) s += (double) rowbuf[(size_t) c] * (double) actbuf[(size_t) c];
                got[(size_t) t * d + r] += wt * (float) s;
            }
        }
    // the oracle: the same chain over the manually dequanted values (double scale * q), in double
    std::vector<double> ref((size_t) rows * d, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = ids[(size_t) t * k + j];
            const double wt = (double) w[(size_t) t * k + j];
            std::vector<double> a((size_t) f);
            for (int r = 0; r < f; ++r) {
                double s = 0.0;
                for (int c = 0; c < d; ++c) {
                    const size_t off = ((size_t) e * f + r) * d + c;
                    const int b = (int) (c / 32), i = c % 32;
                    __half h;
                    std::memcpy(&h, up_q.data() + (size_t) e * up_stride + (size_t) r * up_row + b * 34, 2);
                    const double scale = (double) __half2float(h);
                    const double q = (double) (int8_t) up_q[(size_t) e * up_stride + (size_t) r * up_row + b * 34 + 2 + i];
                    s += scale * q * (double) lat[(size_t) t * d + c];
                    (void) off;
                }
                const double v = 16.0 * std::tanh(s / 16.0);
                a[(size_t) r] = v > 0.0 ? v * v : 0.0;
            }
            for (int r = 0; r < d; ++r) {
                double s = 0.0;
                for (int c = 0; c < f; ++c) {
                    const int b = (int) (c / 32), i = c % 32;
                    __half h;
                    std::memcpy(&h, dn_q.data() + (size_t) e * dn_stride + (size_t) r * dn_row + b * 34, 2);
                    const double scale = (double) __half2float(h);
                    const double q = (double) (int8_t) dn_q[(size_t) e * dn_stride + (size_t) r * dn_row + b * 34 + 2 + i];
                    s += scale * q * a[(size_t) c];
                }
                ref[(size_t) t * d + r] += wt * s;
            }
        }
    double most = 0.0, largest = 1.0;
    for (double v : ref) largest = std::max(largest, std::fabs(v));
    for (size_t i = 0; i < got.size(); ++i) most = std::max(most, std::fabs((double) got[i] - ref[i]));
    const double err = most / largest;
    const bool ok = err < 1e-5;
    std::fprintf(stderr, "  %-28s d=%3d f=%4d experts=%2d rows=%d k=%d: err %.3e %s\n", tag, d, f, n_experts,
                 rows, k, err, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
#endif  // NC_MOE_HAVE_QUANT

#ifdef NC_MOE_HAVE_QUANT
// ---- lot 5c: the GPU grouped routed experts' chain ----
// The exact launch sequence gpu_routed_experts runs (nemochonk.cpp): the latents quantized to Q8_1, the
// grouped up projections through native_mmvq_ids (a device table of per-expert VRAM pointers, the router's
// ids on the card, x_every = n_used so each token's latent serves its k experts), the squared-ReLU clamp
// 16 in place, the activations quantized to Q8_1, the grouped down projections (x_every = 1, each pair's
// own activation row, the expert's down bytes at + up_stride), and moe_sum's weighted combination.  The
// experts are synthetic Q8_0 (a type native_mmvq_ids serves on HIP too) in a VRAM arena carved like the
// cache's chunks; the oracle is the same chain in double over the manually dequanted values.

int test_gpu_expert_chain(std::mt19937& rng, int d, int f, int n_experts, int rows, int k, const char* tag) {
    namespace Q = strata::quant;
    namespace K = strata::kernels;
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t up_row = Q::row_bytes((int) Q::Type::Q8_0, d);
    const size_t dn_row = Q::row_bytes((int) Q::Type::Q8_0, f);
    const size_t up_stride = (size_t) f * up_row, dn_stride = (size_t) d * dn_row;
    const size_t chunk = up_stride + dn_stride;
    const int rr = rows * k;

    // the rows' latents, the router's ids and weights
    std::vector<float> lat((size_t) rows * d), w((size_t) rows * k);
    std::vector<int32_t> ids((size_t) rows * k);
    for (float& v : lat) v = nd(rng);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < k; ++j) {
            ids[(size_t) t * k + j] = (int32_t) (rng() % (uint32_t) n_experts);
            w[(size_t) t * k + j] = 0.05f + 0.1f * (float) (rng() % 100u) / 100.0f;
        }

    // the experts' float matrices, then their Q8_0 encodings
    std::vector<float> up_f((size_t) n_experts * f * d), dn_f((size_t) n_experts * d * f);
    for (float& v : up_f) v = nd(rng) * 0.05f;
    for (float& v : dn_f) v = nd(rng) * 0.05f;
    std::vector<uint8_t> arena((size_t) n_experts * chunk);
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* slot = arena.data() + (size_t) e * chunk;
        for (int r = 0; r < f; ++r)
            q8_0_encode_row(up_f.data() + ((size_t) e * f + r) * d, d, slot + (size_t) r * up_row);
        for (int r = 0; r < d; ++r)
            q8_0_encode_row(dn_f.data() + ((size_t) e * d + r) * f, f, slot + up_stride + (size_t) r * dn_row);
    }

    // upload the arena and build the device pointer table (one pointer per expert, into the arena)
    uint8_t* d_arena = nullptr;
    ck(cudaMalloc(&d_arena, arena.size()), "malloc arena");
    ck(cudaMemcpy(d_arena, arena.data(), arena.size(), cudaMemcpyHostToDevice), "h2d arena");
    std::vector<void*> h_table((size_t) n_experts);
    for (int e = 0; e < n_experts; ++e) h_table[(size_t) e] = d_arena + (size_t) e * chunk;
    void** d_table = nullptr;
    ck(cudaMalloc(&d_table, h_table.size() * sizeof(void*)), "malloc table");
    ck(cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(void*), cudaMemcpyHostToDevice), "h2d table");

    // device buffers: latents, ids, weights, and the chain's scratch
    float* d_lat = up(lat);
    int32_t* d_ids = up(ids);
    float* d_w = up(w);
    const size_t q8_lat_bytes = K::native_q8_1_bytes(d);
    const size_t q8_act_bytes = K::native_q8_1_bytes(f);
    void* d_xq_lat = dev<uint8_t>((size_t) rows * q8_lat_bytes);
    void* d_q8_act = dev<uint8_t>((size_t) rr * q8_act_bytes);
    float* d_gup = dev<float>((size_t) rr * f);
    float* d_gdown = dev<float>((size_t) rr * d);
    float* d_routed = dev<float>((size_t) rows * d);

    // the chain, as gpu_routed_experts launches it (on a real stream: native MMVQ requires one)
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream create");
    try {
        K::native_quantize_q8_1(d_lat, d_xq_lat, rows * d, 1, stream);
        const K::MmvqIds up_ids{d_table, d_ids, 0, d_xq_lat, q8_lat_bytes, k, d_gup, (size_t) f, false, nullptr, false};
        if (!K::native_mmvq_ids_supported((int) Q::Type::Q8_0)) {
            std::fprintf(stderr, "  %s: native_mmvq_ids does not support Q8_0 on this build\n", tag);
            free_dev(d_arena); free_dev(d_table); free_dev(d_lat); free_dev(d_ids); free_dev(d_w);
            free_dev(d_xq_lat); free_dev(d_q8_act); free_dev(d_gup); free_dev(d_gdown); free_dev(d_routed);
            cudaStreamDestroy(stream);
            return 1;
        }
        if (!K::native_mmvq_ids((int) Q::Type::Q8_0, up_ids, rr, d, f, stream)) {
            std::fprintf(stderr, "  %s: native_mmvq_ids (up) returned false\n", tag);
            free_dev(d_arena); free_dev(d_table); free_dev(d_lat); free_dev(d_ids); free_dev(d_w);
            free_dev(d_xq_lat); free_dev(d_q8_act); free_dev(d_gup); free_dev(d_gdown); free_dev(d_routed);
            cudaStreamDestroy(stream);
            return 1;
        }
        k::nc_relu_sq_clamp(d_gup, d_gup, rr * f, 16.0f, stream);
        K::native_quantize_q8_1(d_gup, d_q8_act, rr * f, 1, stream);
        const K::MmvqIds down_ids{d_table, d_ids, up_stride, d_q8_act, q8_act_bytes, 1, d_gdown, (size_t) d, false,
                                  nullptr, false};
        if (!K::native_mmvq_ids((int) Q::Type::Q8_0, down_ids, rr, f, d, stream)) {
            std::fprintf(stderr, "  %s: native_mmvq_ids (down) returned false\n", tag);
            free_dev(d_arena); free_dev(d_table); free_dev(d_lat); free_dev(d_ids); free_dev(d_w);
            free_dev(d_xq_lat); free_dev(d_q8_act); free_dev(d_gup); free_dev(d_gdown); free_dev(d_routed);
            cudaStreamDestroy(stream);
            return 1;
        }
        ck(cudaMemsetAsync(d_routed, 0, (size_t) rows * d * sizeof(float), stream), "clear routed");
        k::moe_sum(d_gdown, d_w, d_routed, d, k, rows, stream);
        ck(cudaStreamSynchronize(stream), "sync");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "  %s: exception: %s\n", tag, ex.what());
        free_dev(d_arena); free_dev(d_table); free_dev(d_lat); free_dev(d_ids); free_dev(d_w);
        free_dev(d_xq_lat); free_dev(d_q8_act); free_dev(d_gup); free_dev(d_gdown); free_dev(d_routed);
        cudaStreamDestroy(stream);
        return 1;
    }
    cudaStreamDestroy(stream);

    std::vector<float> got = down(d_routed, (size_t) rows * d);

    // the oracle: the same chain in double over the manually dequanted values
    const auto act = [](double x) {
        const double v = 16.0 * std::tanh(x / 16.0);
        const double r = v > 0.0 ? v : 0.0;
        return r * r;
    };
    std::vector<double> ref((size_t) rows * d, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = ids[(size_t) t * k + j];
            const double wt = (double) w[(size_t) t * k + j];
            const uint8_t* up_e = arena.data() + (size_t) e * chunk;
            const uint8_t* dn_e = up_e + up_stride;
            std::vector<double> a((size_t) f);
            for (int r = 0; r < f; ++r) {
                double s = 0.0;
                for (int c = 0; c < d; ++c) {
                    const int b = c / 32, i = c % 32;
                    __half h;
                    std::memcpy(&h, up_e + (size_t) r * up_row + b * 34, 2);
                    const double scale = (double) __half2float(h);
                    const double q = (double) (int8_t) up_e[(size_t) r * up_row + b * 34 + 2 + i];
                    s += scale * q * (double) lat[(size_t) t * d + c];
                }
                a[(size_t) r] = act(s);
            }
            for (int r = 0; r < d; ++r) {
                double s = 0.0;
                for (int c = 0; c < f; ++c) {
                    const int b = c / 32, i = c % 32;
                    __half h;
                    std::memcpy(&h, dn_e + (size_t) r * dn_row + b * 34, 2);
                    const double scale = (double) __half2float(h);
                    const double q = (double) (int8_t) dn_e[(size_t) r * dn_row + b * 34 + 2 + i];
                    s += scale * q * a[(size_t) c];
                }
                ref[(size_t) t * d + r] += wt * s;
            }
        }

    double most = 0.0, largest = 1.0;
    for (double v : ref) largest = std::max(largest, std::fabs(v));
    for (size_t i = 0; i < got.size(); ++i) most = std::max(most, std::fabs((double) got[i] - ref[i]));
    const double err = most / largest;
    // The GPU path quantizes the latents AND the activations to Q8_1 (the engine's standard for quantized
    // weight products, as lin() and moe_card do): each Q8_1 rounding costs a few 1e-3 relative (the
    // engine's own native_expert_parity.cpp documents "a few 1e-3 relative" from activation rounding and
    // 2.1e-2..3.1e-2 for a Q5_0 down).  The oracle here uses the original floats, so the gap is the two
    // Q8_1 roundings, not a kernel bug.  3e-2 covers both roundings at these widths; the end-to-end
    // precision against the CPU path (lot 5b, full-float dequant) is lot 6's logits parity (threshold
    // 1e-3..1e-2 accepted by Frédéric).
    const bool ok = err < 3e-2;
    std::fprintf(stderr, "  %-28s d=%3d f=%4d experts=%2d rows=%d k=%d: err %.3e %s (Q8_1 activations)\n", tag, d, f,
                 n_experts, rows, k, err, ok ? "OK" : "FAIL");

    free_dev(d_arena); free_dev(d_table); free_dev(d_lat); free_dev(d_ids); free_dev(d_w);
    free_dev(d_xq_lat); free_dev(d_q8_act); free_dev(d_gup); free_dev(d_gdown); free_dev(d_routed);
    return ok ? 0 : 1;
}

// ---- lot 5c: the expert cache's LRU logic (host-side simulation of expert_in_vram's eviction) ----
// The cache is a fixed array of chunks, a map from (block, expert) to chunk, and an LRU tick.  A hit
// refreshes the tick; a miss takes a free chunk or evicts the least recently used.  This test drives the
// same algorithm the engine's expert_in_vram runs (nemochonk.cpp) over a small simulated cache and checks
// the map, the ticks and the eviction order.

int test_cache_lru() {
    struct Sim {
        struct Slot { int il = -1, e = -1; uint64_t last = 0; };
        std::vector<Slot> slots;
        std::vector<int> map;      // (bi * n_expert + e) -> chunk, -1
        std::vector<int> blocks;   // the block axis
        int n_expert = 0;
        uint64_t tick = 0, hit = 0, miss = 0, evict = 0;

        Sim(int n_blocks, int ne, int chunks) : slots((size_t) chunks), map((size_t) n_blocks * ne, -1),
                                                n_expert(ne) {
            for (int i = 0; i < n_blocks; ++i) blocks.push_back(i);   // block ids 0..n_blocks-1
        }
        int bi_of(int il) const {
            for (size_t i = 0; i < blocks.size(); ++i) if (blocks[i] == il) return (int) i;
            return -1;
        }
        // returns the chunk index, as expert_in_vram does
        int access(int il, int e) {
            const int bi = bi_of(il);
            const size_t key = (size_t) bi * n_expert + (size_t) e;
            const int slot = map[key];
            if (slot >= 0) { ++hit; slots[(size_t) slot].last = ++tick; return slot; }
            ++miss;
            int victim = -1;
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].il < 0) { victim = (int) i; break; }
            if (victim < 0) {
                uint64_t oldest = UINT64_MAX;
                for (size_t i = 0; i < slots.size(); ++i)
                    if (slots[i].last < oldest) { oldest = slots[i].last; victim = (int) i; }
                const Slot& out = slots[(size_t) victim];
                map[(size_t) bi_of(out.il) * n_expert + (size_t) out.e] = -1;
                ++evict;
            }
            slots[(size_t) victim].il = il;
            slots[(size_t) victim].e = e;
            slots[(size_t) victim].last = ++tick;
            map[key] = victim;
            return victim;
        }
    };

    int fails = 0;
    // 2 blocks x 4 experts, 3 chunks: the 4th distinct access evicts the LRU
    {
        Sim c(2, 4, 3);
        c.access(0, 0); c.access(0, 1); c.access(0, 2);   // fill the 3 chunks (miss=3)
        if (c.hit != 0 || c.miss != 3 || c.evict != 0) { std::fprintf(stderr, "  fill: hit=%llu miss=%llu evict=%llu FAIL\n", (unsigned long long) c.hit, (unsigned long long) c.miss, (unsigned long long) c.evict); ++fails; }
        c.access(0, 0);                                    // hit: refreshes chunk 0's tick (hit=1)
        if (c.hit != 1) { std::fprintf(stderr, "  hit not counted FAIL\n"); ++fails; }
        c.access(1, 0);                                    // miss on a full arena (miss=4): evicts the LRU
        // the LRU was chunk 1 (expert (0,1), last used before the hit on (0,0))
        if (c.evict != 1) { std::fprintf(stderr, "  evict not counted FAIL\n"); ++fails; }
        if (c.map[0 * 4 + 1] != -1) { std::fprintf(stderr, "  evicted expert still mapped FAIL\n"); ++fails; }
        if (c.map[1 * 4 + 0] < 0) { std::fprintf(stderr, "  new expert not mapped FAIL\n"); ++fails; }
        if (c.map[0 * 4 + 0] < 0) { std::fprintf(stderr, "  hit expert lost its map FAIL\n"); ++fails; }
        // access the evicted expert again: another miss (miss=5), evicts the new LRU (evict=2)
        c.access(0, 1);
        if (c.miss != 5 || c.evict != 2) { std::fprintf(stderr, "  second evict: miss=%llu evict=%llu FAIL\n", (unsigned long long) c.miss, (unsigned long long) c.evict); ++fails; }
    }
    // every chunk distinct: no eviction until full, then LRU order
    {
        Sim c2(2, 8, 8);
        for (int e = 0; e < 8; ++e) c2.access(0, e);
        if (c2.evict != 0) { std::fprintf(stderr, "  no evict before full FAIL\n"); ++fails; }
        // touch 0,2,4 (refresh their ticks), then access block 1 expert 0: a miss, evicts the LRU
        // (expert 1 of block 0, the oldest untouched)
        c2.access(0, 0); c2.access(0, 2); c2.access(0, 4);
        c2.access(1, 0);
        if (c2.evict != 1) { std::fprintf(stderr, "  LRU evict count FAIL\n"); ++fails; }
        if (c2.map[0 * 8 + 1] != -1) { std::fprintf(stderr, "  LRU victim (0,1) still mapped FAIL\n"); ++fails; }
        if (c2.map[0 * 8 + 0] < 0 || c2.map[0 * 8 + 2] < 0 || c2.map[0 * 8 + 4] < 0) {
            std::fprintf(stderr, "  refreshed experts lost FAIL\n"); ++fails;
        }
        if (c2.map[1 * 8 + 0] < 0) { std::fprintf(stderr, "  new expert (1,0) not mapped FAIL\n"); ++fails; }
    }
    const bool ok = fails == 0;
    std::fprintf(stderr, "  %-28s %s\n", "lru hit/miss/evict/order", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
#endif  // NC_MOE_HAVE_QUANT

}  // namespace

int main() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_moe_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_moe_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(20261218);
    int fails = 0;

    // ---- nc_relu_sq_clamp ----
    std::fprintf(stderr, "nc_relu_sq_clamp:\n");
    fails += test_relu_sq(rng, 12288, 16.0f, "real dense width");   // the dense FFN's width
    fails += test_relu_sq(rng, 4096, 16.0f, "real expert width");    // the experts' / shared expert's width
    fails += test_relu_sq(rng, 768, 16.0f, "latent width");
    fails += test_relu_sq(rng, 1000003, 16.0f, "odd count");
    fails += test_relu_sq(rng, 256, 16.0f, "small");

    // ---- route_rows, gate 1 (the NemoChonk router: sigmoid, bias on the probs, norm, scale 3.16) ----
    std::fprintf(stderr, "route_rows gate 1 (sigmoid + bias on probs + norm + scale):\n");
    // the real geometry: 512 experts, top-10, norm, scale 3.16 (the real GGUF's metadata)
    for (int rows : {1, 3, 8}) fails += test_route(rng, 512, 10, rows, true, 3.16f, false, "real 512 top-10");
    fails += test_route(rng, 512, 10, 4, true, 3.16f, true, "real 512 top-10 ties");
    // without the norm and the scale (the kernel's other paths, for completeness)
    fails += test_route(rng, 512, 10, 2, false, 0.0f, false, "real no norm no scale");
    fails += test_route(rng, 512, 10, 2, true, 0.0f, false, "real norm no scale");
    // small geometries, with ties
    fails += test_route(rng, 64, 6, 3, true, 3.16f, true, "small 64 top-6 ties");
    fails += test_route(rng, 33, 5, 2, true, 1.0f, false, "tiny 33 top-5");
    fails += test_route(rng, 8, 8, 2, true, 3.16f, false, "n_used == n_expert");

#ifdef NC_MOE_HAVE_QUANT
    // ---- the CPU routed experts' math pattern (lot 5b), synthetic Q8_0 experts ----
    std::fprintf(stderr, "cpu routed experts' math pattern (dequant_row + dots + squared ReLU + weighted sum):\n");
    fails += test_cpu_expert_chain(rng, 64, 128, 4, 3, 2, "small d64 f128");
    fails += test_cpu_expert_chain(rng, 768, 256, 8, 2, 3, "real latent d768");
    fails += test_cpu_expert_chain(rng, 32, 64, 2, 5, 2, "tiny d32 f64");

    // ---- lot 5c: the GPU grouped routed experts' chain (native_mmvq_ids up -> nc_relu_sq_clamp in place
    // -> native_quantize_q8_1 -> native_mmvq_ids down -> moe_sum), synthetic Q8_0 experts in a VRAM
    // arena with a device pointer table, against a double oracle over the manually dequanted values.
    // This is the exact launch sequence gpu_routed_experts runs, minus the cache lookup (tested
    // separately below).
    std::fprintf(stderr, "gpu grouped routed experts (native_mmvq_ids up/act/down + moe_sum):\n");
    fails += test_gpu_expert_chain(rng, 64, 128, 4, 3, 2, "small d64 f128");
    fails += test_gpu_expert_chain(rng, 768, 256, 8, 2, 3, "real latent d768");
    fails += test_gpu_expert_chain(rng, 32, 64, 2, 5, 2, "tiny d32 f64");
    fails += test_gpu_expert_chain(rng, 256, 512, 16, 4, 4, "mid d256 f512");

    // ---- lot 5c: the expert cache's LRU logic (host-side): hit refreshes the tick, a miss on a full
    // arena evicts the least recently used chunk, the map and the block's table stay consistent.
    std::fprintf(stderr, "expert cache LRU logic (hit/miss/evict):\n");
    fails += test_cache_lru();
#endif

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_moe_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_moe_test: all OK (relu_sq_clamp, route gate1 512 top-10, cpu expert chain, gpu grouped expert chain, cache LRU)\n");
    return 0;
}
