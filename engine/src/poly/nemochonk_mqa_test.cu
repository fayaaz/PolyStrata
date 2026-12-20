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

void set_idx_tile(bool on) {
#ifdef _WIN32
    _putenv_s("NC_IDX_TILE", on ? "1" : "0");
#else
    setenv("NC_IDX_TILE", on ? "1" : "0", 1);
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

int test_kv_q8(std::mt19937& rng) {
    // Verify store_q8 + nc_mqa_attend_q8 (scalar vs tiled bit-exact, and vs FP32 within Q8_0 tolerance)
    // and store_q8 + nc_idx_score_q8 (scalar vs tiled bit-exact, and vs FP32 within Q8_0 tolerance).
    int fails = 0;
    const int dim = 256, n_head = 16, n_kv = 256, rows = 16;
    const int64_t pos = 100;
    const float scale = 1.0f / std::sqrt((float) dim);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hq((size_t) rows * n_head * dim), hk((size_t) n_kv * dim), hv((size_t) n_kv * dim);
    for (float& x : hq) x = dist(rng);
    for (float& x : hk) x = dist(rng);
    for (float& x : hv) x = dist(rng);

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_f32 = nullptr, *do_q8_s = nullptr, *do_q8_t = nullptr;
    int8_t *dk_q8 = nullptr, *dv_q8 = nullptr;
    uint16_t *dk_s = nullptr, *dv_s = nullptr;
    const size_t qbytes = hq.size() * sizeof(float), kbytes = hk.size() * sizeof(float);
    ck(cudaMalloc(&dq, qbytes), "malloc dq");
    ck(cudaMalloc(&dk, kbytes), "malloc dk");
    ck(cudaMalloc(&dv, kbytes), "malloc dv");
    ck(cudaMalloc(&do_f32, qbytes), "malloc do_f32");
    ck(cudaMalloc(&do_q8_s, qbytes), "malloc do_q8_s");
    ck(cudaMalloc(&do_q8_t, qbytes), "malloc do_q8_t");
    ck(cudaMalloc(&dk_q8, hk.size()), "malloc dk_q8");
    ck(cudaMalloc(&dv_q8, hv.size()), "malloc dv_q8");
    ck(cudaMalloc(&dk_s, (hk.size() / 32) * sizeof(uint16_t)), "malloc dk_s");
    ck(cudaMalloc(&dv_s, (hv.size() / 32) * sizeof(uint16_t)), "malloc dv_s");
    ck(cudaMemcpy(dq, hq.data(), qbytes, cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, hk.data(), kbytes, cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, hv.data(), kbytes, cudaMemcpyHostToDevice), "h2d v");

    strata::poly::store_q8(dk, dk_q8, dk_s, dim, 0, n_kv, nullptr);
    strata::poly::store_q8(dv, dv_q8, dv_s, dim, 0, n_kv, nullptr);

    set_mqa_tile(false);
    strata::poly::nc_mqa_attend(dq, dk, dv, nullptr, 0, do_f32, dim, n_head, n_kv, scale, pos, rows, nullptr, true);
    strata::poly::nc_mqa_attend_q8(dq, dk_q8, dk_s, dv_q8, dv_s, nullptr, 0, do_q8_s, dim, n_head, n_kv, scale, pos,
                                   rows, nullptr, true);
    set_mqa_tile(true);
    strata::poly::nc_mqa_attend_q8(dq, dk_q8, dk_s, dv_q8, dv_s, nullptr, 0, do_q8_t, dim, n_head, n_kv, scale, pos,
                                   rows, nullptr, true);
    ck(cudaDeviceSynchronize(), "sync mqa q8");

    std::vector<float> f32(hq.size()), q8s(hq.size()), q8t(hq.size());
    ck(cudaMemcpy(f32.data(), do_f32, qbytes, cudaMemcpyDeviceToHost), "d2h f32");
    ck(cudaMemcpy(q8s.data(), do_q8_s, qbytes, cudaMemcpyDeviceToHost), "d2h q8s");
    ck(cudaMemcpy(q8t.data(), do_q8_t, qbytes, cudaMemcpyDeviceToHost), "d2h q8t");
    int bit_diff = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < hq.size(); ++i) {
        if (std::memcmp(&q8s[i], &q8t[i], sizeof(float)) != 0) ++bit_diff;
        max_err = std::max(max_err, std::fabs(f32[i] - q8t[i]));
    }
    const bool mqa_ok = (bit_diff == 0) && (max_err < 0.02f);
    std::fprintf(stderr, "  mqa_q8 (256x16, n_kv=256, rows=16): scalar-vs-tiled bit_diff=%d max_err_vs_f32=%.6f %s\n",
                 bit_diff, max_err, mqa_ok ? "OK" : "FAIL");
    if (!mqa_ok) ++fails;

    free_dev(dq); free_dev(dk); free_dev(dv); free_dev(do_f32); free_dev(do_q8_s); free_dev(do_q8_t);
    free_dev(dk_q8); free_dev(dv_q8); free_dev(dk_s); free_dev(dv_s);

    // Indexer Q8_0: dim=128, heads=4, n_kv=128, rows=16
    const int idim = 128, iheads = 4, inkv = 128, irows = 16;
    const float w_scale = 1.0f / std::sqrt((float) idim * (float) iheads);
    std::vector<float> hiq((size_t) irows * iheads * idim), hiw((size_t) irows * iheads), hik((size_t) inkv * idim);
    for (float& x : hiq) x = dist(rng);
    for (float& x : hiw) x = dist(rng);
    for (float& x : hik) x = dist(rng);
    float *diq = nullptr, *diw = nullptr, *dik = nullptr, *ds_f32 = nullptr, *ds_q8_s = nullptr, *ds_q8_t = nullptr;
    int8_t* dik_q8 = nullptr; uint16_t* dik_s = nullptr;
    const size_t sbytes = (size_t) irows * inkv * sizeof(float);
    ck(cudaMalloc(&diq, hiq.size() * sizeof(float)), "malloc diq");
    ck(cudaMalloc(&diw, hiw.size() * sizeof(float)), "malloc diw");
    ck(cudaMalloc(&dik, hik.size() * sizeof(float)), "malloc dik");
    ck(cudaMalloc(&ds_f32, sbytes), "malloc ds_f32");
    ck(cudaMalloc(&ds_q8_s, sbytes), "malloc ds_q8_s");
    ck(cudaMalloc(&ds_q8_t, sbytes), "malloc ds_q8_t");
    ck(cudaMalloc(&dik_q8, hik.size()), "malloc dik_q8");
    ck(cudaMalloc(&dik_s, (hik.size() / 32) * sizeof(uint16_t)), "malloc dik_s");
    ck(cudaMemcpy(diq, hiq.data(), hiq.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iq");
    ck(cudaMemcpy(diw, hiw.data(), hiw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iw");
    ck(cudaMemcpy(dik, hik.data(), hik.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ik");

    strata::poly::store_q8(dik, dik_q8, dik_s, idim, 0, inkv, nullptr);
    set_idx_tile(false);
    strata::poly::nc_idx_score(diq, diw, dik, ds_f32, idim, iheads, inkv, irows, w_scale, nullptr, 64);
    strata::poly::nc_idx_score_q8(diq, diw, dik_q8, dik_s, ds_q8_s, idim, iheads, inkv, irows, w_scale, nullptr, 64);
    set_idx_tile(true);
    strata::poly::nc_idx_score_q8(diq, diw, dik_q8, dik_s, ds_q8_t, idim, iheads, inkv, irows, w_scale, nullptr, 64);
    ck(cudaDeviceSynchronize(), "sync idx q8");

    std::vector<float> sf32((size_t) irows * inkv), sq8s(sf32.size()), sq8t(sf32.size());
    ck(cudaMemcpy(sf32.data(), ds_f32, sbytes, cudaMemcpyDeviceToHost), "d2h sf32");
    ck(cudaMemcpy(sq8s.data(), ds_q8_s, sbytes, cudaMemcpyDeviceToHost), "d2h sq8s");
    ck(cudaMemcpy(sq8t.data(), ds_q8_t, sbytes, cudaMemcpyDeviceToHost), "d2h sq8t");
    int ibit_diff = 0;
    float imax_err = 0.0f;
    for (size_t i = 0; i < sf32.size(); ++i) {
        if (std::memcmp(&sq8s[i], &sq8t[i], sizeof(float)) != 0) ++ibit_diff;
        if (std::isfinite(sf32[i]) || std::isfinite(sq8t[i]))
            imax_err = std::max(imax_err, std::fabs(sf32[i] - sq8t[i]));
    }
    const bool idx_ok = (ibit_diff == 0) && (imax_err < 0.05f);
    std::fprintf(stderr, "  idx_q8 (128x4, n_kv=128, rows=16): scalar-vs-tiled bit_diff=%d max_err_vs_f32=%.6f %s\n",
                 ibit_diff, imax_err, idx_ok ? "OK" : "FAIL");
    if (!idx_ok) ++fails;

    free_dev(diq); free_dev(diw); free_dev(dik); free_dev(ds_f32); free_dev(ds_q8_s); free_dev(ds_q8_t);
    free_dev(dik_q8); free_dev(dik_s);
    return fails;
}

int test_kv_q4(std::mt19937& rng) {
    // Verify store_q4 + nc_mqa_attend_q4: scalar vs tiled bit-exact (memcmp), and vs the FP32
    // nc_mqa_attend reference within Q4_0 tolerance, in dense mode (sel null) and sparse mode (the
    // indexer's top-k selection with valid, -1, past-n_kv and future entries, the latter dropped under
    // causal_sel).
    int fails = 0;
    const int dim = 256, n_head = 16, n_kv = 256, rows = 16;
    const float scale = 1.0f / std::sqrt((float) dim);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hq((size_t) rows * n_head * dim), hk((size_t) n_kv * dim), hv((size_t) n_kv * dim);
    for (float& x : hq) x = dist(rng);
    for (float& x : hk) x = dist(rng);
    for (float& x : hv) x = dist(rng);

    const size_t qbytes = hq.size() * sizeof(float), kbytes = hk.size() * sizeof(float);
    const size_t q4bytes = (size_t) n_kv * (dim / 32) * sizeof(k::block_q4_0);
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_f32 = nullptr, *do_q4_s = nullptr, *do_q4_t = nullptr;
    k::block_q4_0 *dk_q4 = nullptr, *dv_q4 = nullptr;
    ck(cudaMalloc(&dq, qbytes), "malloc dq");
    ck(cudaMalloc(&dk, kbytes), "malloc dk");
    ck(cudaMalloc(&dv, kbytes), "malloc dv");
    ck(cudaMalloc(&do_f32, qbytes), "malloc do_f32");
    ck(cudaMalloc(&do_q4_s, qbytes), "malloc do_q4_s");
    ck(cudaMalloc(&do_q4_t, qbytes), "malloc do_q4_t");
    ck(cudaMalloc(&dk_q4, q4bytes), "malloc dk_q4");
    ck(cudaMalloc(&dv_q4, q4bytes), "malloc dv_q4");
    ck(cudaMemcpy(dq, hq.data(), qbytes, cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(dk, hk.data(), kbytes, cudaMemcpyHostToDevice), "h2d k");
    ck(cudaMemcpy(dv, hv.data(), kbytes, cudaMemcpyHostToDevice), "h2d v");

    strata::poly::store_q4(dk, dk_q4, dim, 0, n_kv, nullptr);
    strata::poly::store_q4(dv, dv_q4, dim, 0, n_kv, nullptr);

    // One mode through the FP32 reference and both Q4_0 paths (scalar, then tiled); bit_diff counts the
    // scalar-vs-tiled differences (memcmp, so signed zeros count), max_err the worst |Q4_0 - FP32| element.
    auto run_case = [&](int64_t pos, bool sparse, int n_sel, int sel_mode, const char* tag) -> int {
        std::vector<int32_t> sel;
        int32_t* dsel = nullptr;
        if (sparse) {
            sel.resize((size_t) rows * n_sel);
            fill_sel(rng, sel, rows, n_sel, n_kv, pos, sel_mode);
            dsel = up(sel);
        }
        set_mqa_tile(false);
        strata::poly::nc_mqa_attend(dq, dk, dv, dsel, sparse ? n_sel : 0, do_f32, dim, n_head, n_kv, scale,
                                    pos, rows, nullptr, true);
        strata::poly::nc_mqa_attend_q4(dq, dk_q4, dv_q4, dsel, sparse ? n_sel : 0, do_q4_s, dim, n_head, n_kv,
                                       scale, pos, rows, nullptr, true);
        set_mqa_tile(true);
        strata::poly::nc_mqa_attend_q4(dq, dk_q4, dv_q4, dsel, sparse ? n_sel : 0, do_q4_t, dim, n_head, n_kv,
                                       scale, pos, rows, nullptr, true);
        ck(cudaGetLastError(), "nc_mqa_attend_q4 launch");
        ck(cudaDeviceSynchronize(), "sync mqa q4");
        set_mqa_tile(false);
        if (dsel) free_dev(dsel);

        std::vector<float> f32(hq.size()), q4s(hq.size()), q4t(hq.size());
        ck(cudaMemcpy(f32.data(), do_f32, qbytes, cudaMemcpyDeviceToHost), "d2h f32");
        ck(cudaMemcpy(q4s.data(), do_q4_s, qbytes, cudaMemcpyDeviceToHost), "d2h q4s");
        ck(cudaMemcpy(q4t.data(), do_q4_t, qbytes, cudaMemcpyDeviceToHost), "d2h q4t");
        int bit_diff = 0;
        float max_err = 0.0f;
        for (size_t i = 0; i < hq.size(); ++i) {
            if (std::memcmp(&q4s[i], &q4t[i], sizeof(float)) != 0) ++bit_diff;
            max_err = std::max(max_err, std::fabs(f32[i] - q4t[i]));
        }
        const bool ok = (bit_diff == 0) && (max_err < 0.15f);
        std::fprintf(stderr,
                     "  mqa_q4 %-24s (256x16, n_kv=256, rows=16, pos=%lld): scalar-vs-tiled bit_diff=%d "
                     "max_err_vs_f32=%.6f %s\n",
                     tag, (long long) pos, bit_diff, max_err, ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    };

    fails += run_case(100, false, 0, 0, "dense causal");
    fails += run_case(200, true, 64, 1, "sparse k64 invalid causal");

    free_dev(dq); free_dev(dk); free_dev(dv); free_dev(do_f32); free_dev(do_q4_s); free_dev(do_q4_t);
    free_dev(dk_q4); free_dev(dv_q4);
    return fails;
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

    std::fprintf(stderr, "nc_mqa_attend_q8 & nc_idx_score_q8 (Q8_0 KV + indexer cache):\n");
    fails += test_kv_q8(rng);

    std::fprintf(stderr, "nc_mqa_attend_q4 (Q4_0 KV):\n");
    fails += test_kv_q4(rng);

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_mqa_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_mqa_test: all bit-identical (dense+sparse, causal on/off, packet tails, "
                "invalid keys, n_sel 1/7/2048, dims 256/128/64, head tails, dispatch fallbacks)\n");
    return 0;
}
