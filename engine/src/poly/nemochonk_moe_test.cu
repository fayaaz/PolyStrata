// src/poly/nemochonk_moe_test.cu - the NemoChonk FFN/MoE sublayer's new kernels (lot 5a: the squared-ReLU
// activation nc_relu_sq_clamp, and the router route_rows taken at gate 1 — sigmoid probabilities, the pick
// on the probabilities + exp_probs_b.bias, the unbiased probabilities normalized and scaled by
// expert_weights_scale) against CPU oracles written from the reference math (llama.cpp's llama-graph.cpp
// build_relu_clamp + ggml_sqr for LLM_FFN_RELU_SQR with relu_clamp 16, and build_moe_ffn's SIGMOID gating
// with the bias on the probabilities, master 752103e9) in double precision.  Synthetic tensors at the real
// geometry (512 experts top-10, bias, norm, scale 3.16 — the real GGUF's metadata) and small ones, with
// ties injected.
//
// usage: poly_nemochonk_moe_test   (exit 0: all agree; exit 77: no HIP device, skip)
#include "strata/poly/kernels.hpp"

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

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_moe_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_moe_test: all OK (relu_sq_clamp 12288/4096/768/odd, route gate1 512 top-10 norm+scale 3.16, ties)\n");
    return 0;
}
