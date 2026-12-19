// src/poly/nemochonk_mqa_test.cu - bit-exactness of the NC_MQA_TILE=1 packet kernel
// (nc_mqa_attend_tiled_kernel in kernels.cu) against the scalar nc_mqa_attend_kernel: the same inputs go
// through both paths and every output float is compared byte for byte (memcmp, so signed zeros and NaN
// payloads count as differences).  Cases: dense and selected keys, causal_sel on and off, n_keys not a
// multiple of the 8-key packet (tails), invalid selections (-1, past n_kv, future keys under causal_sel),
// an all-invalid selection (zero output), n_sel 1 / 7 / 2048, the supported head dims (256, 128, 64), head
// counts that tail the 16-head block (1, 7, 20, 33), the rows threshold (a short batch keeps the scalar
// launch) and unsupported dims (fallback).  The comparison is old kernel against new kernel, not against a
// CPU oracle: the scalar kernel is the reference the tiled one must reproduce bit for bit.
//
// usage: poly_nemochonk_mqa_test   (exit 0: all bit-identical; exit 77: no HIP device, skip)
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

void set_mqa_tile(bool on) {
#ifdef _WIN32
    _putenv_s("NC_MQA_TILE", on ? "1" : "0");
#else
    setenv("NC_MQA_TILE", on ? "1" : "0", 1);
#endif
}

// sel fill modes: 0 = a clean top-k-like row (random, sorted, deduped, -1 padding); 1 = a mix of valid
// entries, -1, past-n_kv entries and entries after the token's position (future keys, dropped only under
// causal_sel); 2 = all -1 (every key invalid: the output must be +0.0f on both paths).
void fill_sel(std::mt19937& rng, std::vector<int32_t>& sel, int rows, int n_sel, int n_kv, int64_t pos,
              int mode) {
    std::uniform_int_distribution<int> ui(0, n_kv - 1);
    for (int t = 0; t < rows; ++t) {
        int32_t* row = sel.data() + (size_t) t * n_sel;
        const int64_t p = pos + t;
        if (mode == 2) {
            for (int j = 0; j < n_sel; ++j) row[j] = -1;
            continue;
        }
        if (mode == 1) {
            for (int j = 0; j < n_sel; ++j) {
                switch (j % 5) {
                    case 0: row[j] = -1; break;
                    case 1: row[j] = n_kv + 3; break;                  // past n_kv
                    case 2: row[j] = ui(rng); break;
                    case 3: row[j] = (int32_t) (p + 1 + j % 7); break;   // after the token's own position
                    default: row[j] = ui(rng); break;
                }
            }
            continue;
        }
        for (int j = 0; j < n_sel; ++j) row[j] = ui(rng);
        std::sort(row, row + n_sel);
        const int32_t* end = std::unique(row, row + n_sel);
        for (int32_t* q = (int32_t*) end; q < row + n_sel; ++q) *q = -1;
    }
}

// One geometry through both paths, every output float compared byte for byte.  rows >= 8 puts the call over
// the tiled path's rows threshold (NC_MQA_TILE_MIN_ROWS) when dim is supported; the smaller-rows and
// unsupported-dim cases check that the dispatch falls back to the scalar launch.
int test_mqa_bitexact(std::mt19937& rng, int dim, int n_head, int n_kv, int rows, int64_t pos, bool sparse,
                      int n_sel, bool causal, int sel_mode, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t n_out = (size_t) rows * n_head * dim;
    std::vector<float> q(n_out), kk((size_t) n_kv * dim), vv((size_t) n_kv * dim);
    for (float& x : q) x = nd(rng);
    for (float& x : kk) x = nd(rng);
    for (float& x : vv) x = nd(rng);
    std::vector<int32_t> sel;
    if (sparse) {
        sel.resize((size_t) rows * n_sel);
        fill_sel(rng, sel, rows, n_sel, n_kv, pos, sel_mode);
    }
    const float scale = 1.0f / std::sqrt((float) dim);

    float* dq = up(q);
    float* dk = up(kk);
    float* dv = up(vv);
    int32_t* dsel = sparse ? up(sel) : nullptr;
    float* d_ref = dev<float>(n_out);
    float* d_new = dev<float>(n_out);
    set_mqa_tile(false);
    k::nc_mqa_attend(dq, dk, dv, dsel, sparse ? n_sel : 0, d_ref, dim, n_head, n_kv, scale, pos, rows, nullptr,
                     causal);
    ck(cudaGetLastError(), "nc_mqa_attend scalar launch");
    set_mqa_tile(true);
    k::nc_mqa_attend(dq, dk, dv, dsel, sparse ? n_sel : 0, d_new, dim, n_head, n_kv, scale, pos, rows, nullptr,
                     causal);
    ck(cudaGetLastError(), "nc_mqa_attend tiled launch");
    ck(cudaDeviceSynchronize(), "nc_mqa_attend sync");
    set_mqa_tile(false);
    const std::vector<float> ref = down(d_ref, n_out), got = down(d_new, n_out);
    for (void* p : {dq, dk, dv, d_ref, d_new}) free_dev(p);
    if (dsel) free_dev(dsel);

    int bad = 0;
    for (size_t i = 0; i < n_out; ++i)
        if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) ++bad;
    std::fprintf(stderr,
                 "  %-28s dim=%4d heads=%3d n_kv=%5d rows=%3d pos=%6lld %-6s n_sel=%4d causal=%d sel=%d: "
                 "%d bit differences %s\n",
                 tag, dim, n_head, n_kv, rows, (long long) pos, sparse ? "sparse" : "dense", n_sel, (int) causal,
                 sel_mode, bad, bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_mqa_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_mqa_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(20261220);
    int fails = 0;

    std::fprintf(stderr, "nc_mqa_attend bit-exactness (NC_MQA_TILE=1 vs scalar):\n");
    // The real geometry: head_dim 256, n_head 16, one shared k/v head.  rows >= 8 so the tiled path runs.
    // Dense rows see n_keys = min(n_kv, pos + t + 1), so a batch covers many packet tails at once.
    fails += test_mqa_bitexact(rng, 256, 16, 512, 32, 0, false, 0, false, 0, "real dense pos=0");
    fails += test_mqa_bitexact(rng, 256, 16, 512, 16, 100, false, 0, true, 0, "real dense pos=100 causal");
    fails += test_mqa_bitexact(rng, 256, 16, 8, 16, -1, false, 0, false, 0, "real dense n_keys<=0 row");
    fails += test_mqa_bitexact(rng, 256, 16, 2047, 8, 3000, false, 0, false, 0, "real dense 2047 keys");
    fails += test_mqa_bitexact(rng, 256, 16, 2048, 8, 2047, false, 0, true, 0, "real dense 2048 keys");
    // Sparse: the top-k selection, clean rows.
    fails += test_mqa_bitexact(rng, 256, 16, 4096, 8, 3000, true, 2048, false, 0, "real sparse k2048");
    fails += test_mqa_bitexact(rng, 256, 16, 4096, 8, 3000, true, 2047, true, 0, "real sparse k2047 causal");
    fails += test_mqa_bitexact(rng, 256, 16, 64, 8, 10, true, 1, false, 0, "real sparse k1");
    fails += test_mqa_bitexact(rng, 256, 16, 64, 8, 10, true, 7, false, 0, "real sparse k7");
    fails += test_mqa_bitexact(rng, 256, 16, 64, 8, 10, true, 9, true, 0, "real sparse k9 causal");
    // Sparse with invalid entries: -1, past n_kv, and future keys (dropped under causal_sel only).
    fails += test_mqa_bitexact(rng, 256, 16, 100, 8, 50, true, 13, true, 1, "real sparse invalid causal");
    fails += test_mqa_bitexact(rng, 256, 16, 100, 8, 50, true, 13, false, 1, "real sparse invalid nocausal");
    fails += test_mqa_bitexact(rng, 256, 16, 4096, 8, 100, true, 2048, true, 1, "real sparse k2048 invalid");
    fails += test_mqa_bitexact(rng, 256, 16, 100, 8, 50, true, 5, true, 2, "real sparse all invalid");
    // The other supported head dims.
    fails += test_mqa_bitexact(rng, 128, 8, 300, 16, 250, false, 0, false, 0, "128x8 dense");
    fails += test_mqa_bitexact(rng, 128, 8, 300, 8, 100, true, 33, true, 1, "128x8 sparse invalid");
    fails += test_mqa_bitexact(rng, 64, 4, 128, 8, 0, true, 7, false, 0, "64x4 sparse k7");
    fails += test_mqa_bitexact(rng, 64, 4, 128, 16, 100, false, 0, true, 0, "64x4 dense causal");
    // Head counts that tail the 16-head block (grid.x = ceil(n_head / 16)).
    fails += test_mqa_bitexact(rng, 256, 7, 512, 8, 100, true, 13, true, 1, "heads=7 tail block");
    fails += test_mqa_bitexact(rng, 256, 20, 512, 8, 100, false, 0, false, 0, "heads=20 two blocks");
    fails += test_mqa_bitexact(rng, 256, 1, 64, 8, 0, false, 0, false, 0, "heads=1");
    fails += test_mqa_bitexact(rng, 256, 33, 256, 8, 0, true, 7, false, 0, "heads=33 three blocks");
    // Dispatch guards: a batch under the rows threshold and unsupported dims keep the scalar launch, so
    // both paths must still agree (and must not crash).
    fails += test_mqa_bitexact(rng, 256, 16, 512, 3, 100, true, 13, true, 1, "rows=3 under threshold");
    fails += test_mqa_bitexact(rng, 512, 4, 128, 8, 0, false, 0, false, 0, "dim=512 fallback");
    fails += test_mqa_bitexact(rng, 100, 3, 64, 8, 10, true, 7, false, 0, "dim=100 fallback sparse");

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_mqa_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_mqa_test: all bit-identical (dense+sparse, causal on/off, packet tails, "
                "invalid keys, n_sel 1/7/2048, dims 256/128/64, head tails, dispatch fallbacks)\n");
    return 0;
}
