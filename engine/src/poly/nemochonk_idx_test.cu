// src/poly/nemochonk_idx_test.cu - the NemoChonk attention mixer's kernels (lot 4: the lightning indexer's
// scores nc_idx_score, the top-k selection nc_idx_topk, and the MQA attention nc_mqa_attend, dense and
// sparse) against CPU oracles written from the reference math (llama.cpp's src/models/nemochonk.cpp
// build_indexer_mask and build_mqa over ggml's lightning_indexer and top_k ops, master 752103e9) in double
// precision.  Synthetic tensors at the real geometry (idx 4x128 top-2048, MQA 16 heads of 256, one shared
// k/v head) and small ones, several row and key counts.
//
// usage: poly_nemochonk_idx_test   (exit 0: all agree; exit 77: no HIP device, skip)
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

// ---- nc_idx_score: score[t][j] = sum_h max(0, q[t][h] . k[j]) * w[t][h] * w_scale ----

int test_idx_score(std::mt19937& rng, int dim, int heads, int n_kv, int rows, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * heads * dim), w((size_t) rows * heads), kk((size_t) n_kv * dim);
    for (float& x : q) x = nd(rng);
    for (float& x : w) x = nd(rng);
    for (float& x : kk) x = nd(rng);
    const float w_scale = 1.0f / std::sqrt((float) dim * (float) heads);

    // CPU oracle (double).
    std::vector<double> ref((size_t) rows * n_kv, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < n_kv; ++j) {
            double s = 0.0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int i = 0; i < dim; ++i)
                    dot += (double) q[((size_t) t * heads + h) * dim + i] * (double) kk[(size_t) j * dim + i];
                s += std::max(dot, 0.0) * (double) w[(size_t) t * heads + h];
            }
            ref[(size_t) t * n_kv + j] = s * (double) w_scale;
        }

    float* dq = up(q); float* dw = up(w); float* dk = up(kk);
    float* ds = dev<float>((size_t) rows * n_kv);
    k::nc_idx_score(dq, dw, dk, ds, dim, heads, n_kv, rows, w_scale, nullptr);
    ck(cudaDeviceSynchronize(), "nc_idx_score sync");
    const std::vector<float> gpu = down(ds, (size_t) rows * n_kv);
    for (void* p : {dq, dw, dk, ds}) free_dev(p);

    const double err = max_rel_err(gpu, ref);
    const bool ok = err <= 1e-5;
    std::fprintf(stderr, "  %-26s dim=%3d heads=%2d n_kv=%5d rows=%3d: err %.3g %s\n", tag, dim, heads, n_kv,
                 rows, err, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// Lot 9: the causal mask.  Row t is the token at position pos + t: the keys after it score -inf, the others as
// without the mask; a chunk of rows (c0 > 0) is the same rows scored on their own with pos + c0.
int test_idx_score_causal(std::mt19937& rng, int dim, int heads, int n_kv, int rows, int64_t pos, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * heads * dim), w((size_t) rows * heads), kk((size_t) n_kv * dim);
    for (float& x : q) x = nd(rng);
    for (float& x : w) x = nd(rng);
    for (float& x : kk) x = nd(rng);
    const float w_scale = 1.0f / std::sqrt((float) dim * (float) heads);
    float* dq = up(q); float* dw = up(w); float* dk = up(kk);
    float* ds = dev<float>((size_t) rows * n_kv);
    float* du = dev<float>((size_t) rows * n_kv);
    k::nc_idx_score(dq, dw, dk, ds, dim, heads, n_kv, rows, w_scale, nullptr, pos);        // masked
    k::nc_idx_score(dq, dw, dk, du, dim, heads, n_kv, rows, w_scale, nullptr);             // unmasked
    // the rows in two chunks, as run_mqa() does: the same bits
    const int c1 = rows / 2;
    float* dc = dev<float>((size_t) rows * n_kv);
    k::nc_idx_score(dq, dw, dk, dc, dim, heads, n_kv, c1, w_scale, nullptr, pos);
    k::nc_idx_score(dq + (size_t) c1 * heads * dim, dw + (size_t) c1 * heads, dk, dc + (size_t) c1 * n_kv, dim, heads,
                    n_kv, rows - c1, w_scale, nullptr, pos + c1);
    ck(cudaDeviceSynchronize(), "nc_idx_score causal sync");
    const std::vector<float> m = down(ds, (size_t) rows * n_kv), u = down(du, (size_t) rows * n_kv),
                             c = down(dc, (size_t) rows * n_kv);
    for (void* p : {dq, dw, dk, ds, du, dc}) free_dev(p);
    int bad = 0;
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < n_kv; ++j) {
            const size_t i = (size_t) t * n_kv + j;
            const bool future = (int64_t) j > pos + t;
            if (future ? !(std::isinf(m[i]) && m[i] < 0) : m[i] != u[i]) ++bad;
            if (c[i] != m[i]) ++bad;
        }
    std::fprintf(stderr, "  %-26s dim=%3d heads=%2d n_kv=%5d rows=%3d pos=%4lld: %d wrong %s\n", tag, dim, heads, n_kv,
                 rows, (long long) pos, bad, bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

void set_idx_tile(bool on) {
#ifdef _WIN32
    _putenv_s("NC_IDX_TILE", on ? "1" : "0");
#else
    setenv("NC_IDX_TILE", on ? "1" : "0", 1);
#endif
}

// The opt-in tile must not merely be close to the scalar FP32 kernel: every output bit, including causal -inf and
// signed zero, is compared.  Tail tiles and a causal batch exercise the bounds and the mask.
int test_idx_score_tiled(std::mt19937& rng, int n_kv, int rows, int64_t pos, const char* tag) {
    constexpr int dim = 128, heads = 4;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * heads * dim), w((size_t) rows * heads), kk((size_t) n_kv * dim);
    for (float& x : q) x = nd(rng);
    for (float& x : w) x = nd(rng);
    for (float& x : kk) x = nd(rng);
    const float w_scale = 1.0f / std::sqrt((float) dim * (float) heads);
    float* dq = up(q); float* dw = up(w); float* dk = up(kk);
    float* ds = dev<float>((size_t) rows * n_kv);
    float* dt = dev<float>((size_t) rows * n_kv);
    set_idx_tile(false);
    k::nc_idx_score(dq, dw, dk, ds, dim, heads, n_kv, rows, w_scale, nullptr, pos);
    set_idx_tile(true);
    k::nc_idx_score(dq, dw, dk, dt, dim, heads, n_kv, rows, w_scale, nullptr, pos);
    ck(cudaDeviceSynchronize(), "nc_idx_score tiled sync");
    set_idx_tile(false);
    const std::vector<float> scalar = down(ds, (size_t) rows * n_kv), tiled = down(dt, (size_t) rows * n_kv);
    for (void* p : {dq, dw, dk, ds, dt}) free_dev(p);
    int bad = 0;
    for (size_t i = 0; i < scalar.size(); ++i)
        if (std::memcmp(&scalar[i], &tiled[i], sizeof(float)) != 0) ++bad;
    std::fprintf(stderr, "  %-26s n_kv=%5d rows=%3d pos=%4lld: %d bit differences %s\n", tag, n_kv, rows,
                 (long long) pos, bad, bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

// ---- nc_idx_topk: the k highest scores' indices, lower index first among equals, sorted ascending ----

int test_idx_topk(std::mt19937& rng, int n, int k, int rows, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> score((size_t) rows * n);
    for (float& x : score) x = nd(rng);
    // Inject some exact ties to exercise the tie-break (lower index first).
    for (int t = 0; t < rows; ++t)
        for (int j = 1; j < n; j += 97) score[(size_t) t * n + j] = score[(size_t) t * n + j - 1];

    // CPU oracle: partial_sort by score descending, ties to the lower index; then sort the chosen indices.
    std::vector<std::vector<int32_t>> ref(rows);
    for (int t = 0; t < rows; ++t) {
        const float* s = score.data() + (size_t) t * n;
        std::vector<int32_t> idx((size_t) n);
        for (int j = 0; j < n; ++j) idx[(size_t) j] = j;
        const int cnt = std::min(n, k);
        std::partial_sort(idx.begin(), idx.begin() + cnt, idx.end(),
                          [&](int32_t a, int32_t b) {
                              if (s[a] != s[b]) return s[a] > s[b];
                              return a < b;
                          });
        idx.resize((size_t) cnt);
        std::sort(idx.begin(), idx.end());
        ref[(size_t) t] = std::move(idx);
    }

    float* ds = up(score);
    int32_t* dout = dev<int32_t>((size_t) rows * k);
    k::nc_idx_topk(ds, n, k, dout, rows, nullptr);
    ck(cudaDeviceSynchronize(), "nc_idx_topk sync");
    const std::vector<int32_t> gpu = down(dout, (size_t) rows * k);
    free_dev(ds); free_dev(dout);

    // Compare as sets (the kernel sorts ascending; -1 past the count).
    int bad = 0;
    for (int t = 0; t < rows; ++t) {
        std::vector<int32_t> got;
        for (int i = 0; i < k; ++i) {
            const int32_t v = gpu[(size_t) t * k + i];
            if (v >= 0) got.push_back(v);
        }
        std::sort(got.begin(), got.end());
        if (got != ref[(size_t) t]) ++bad;
    }
    const bool ok = bad == 0;
    std::fprintf(stderr, "  %-26s n=%5d k=%4d rows=%3d: %s\n", tag, n, k, rows,
                 ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

// ---- idx_select: the shared-memory limit at 2048 chosen pools (the GLM 5.3 Flash indexer) ----

int test_idx_select_shared() {
    constexpr int n_top = 2048, kpool = 2, n_pool = n_top;
    constexpr int64_t pos = n_pool * kpool - 1;
    constexpr int sel_stride = n_top * kpool + kpool;
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> score(n_pool);
    for (float& x : score) x = nd(rng);
    for (int j = 1; j < n_pool; j += 97) score[j] = score[j - 1];
    std::vector<int32_t> order(n_pool);
    for (int j = 0; j < n_pool; ++j) order[j] = j;
    std::partial_sort(order.begin(), order.begin() + n_top, order.end(), [&](int32_t a, int32_t b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return a < b;
    });

    float* ds = up(score);
    int32_t* dout = dev<int32_t>(sel_stride);
    k::idx_select(ds, n_pool, dout, sel_stride, n_top, kpool, pos, 1, nullptr);
    ck(cudaGetLastError(), "idx_select k2048 launch");
    ck(cudaDeviceSynchronize(), "idx_select k2048 sync");
    const std::vector<int32_t> gpu = down(dout, sel_stride);
    free_dev(ds); free_dev(dout);
    int bad = 0;
    for (int rank = 0; rank < n_top; ++rank)
        for (int j = 0; j < kpool; ++j)
            if (gpu[rank * kpool + j] != order[rank] * kpool + j) ++bad;
    std::fprintf(stderr, "  %-26s n_top=%d kpool=%d shared=%d bytes: %d wrong %s\n", "idx_select shared", n_top,
                 kpool, 2 * n_top * 4 + 32 * 256 * 4 + 32 * 4 + 2 * 4, bad,
                 bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

// ---- nc_mqa_attend: out[t][h] = sum_j softmax_j(q[t][h] . k[j] * scale) * v[j] ----
// Dense: token t attends j <= pos + t.  Sparse: token t attends the n_sel positions of sel's row t.

int test_mqa(std::mt19937& rng, int dim, int n_head, int n_kv, int rows, int64_t pos, bool sparse, int n_sel,
             const char* tag, bool causal = false) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * n_head * dim), kk((size_t) n_kv * dim), vv((size_t) n_kv * dim);
    for (float& x : q) x = nd(rng);
    for (float& x : kk) x = nd(rng);
    for (float& x : vv) x = nd(rng);
    std::vector<int32_t> sel;
    if (sparse) {
        sel.resize((size_t) rows * n_sel);
        std::uniform_int_distribution<int> ui(0, n_kv - 1);
        for (int32_t& x : sel) x = ui(rng);
        // Sort each row ascending and dedup, as the top-k output would be.
        for (int t = 0; t < rows; ++t) {
            int32_t* row = sel.data() + (size_t) t * n_sel;
            std::sort(row, row + n_sel);
            const int32_t* end = std::unique(row, row + n_sel);
            for (int32_t* p = (int32_t*) end; p < row + n_sel; ++p) *p = -1;
        }
    }
    const float scale = 1.0f / std::sqrt((float) dim);

    // CPU oracle (double): online softmax over the attended positions.
    std::vector<double> ref((size_t) rows * n_head * dim, 0.0);
    for (int t = 0; t < rows; ++t) {
        const int64_t p = pos + t;
        int n_keys;
        if (sparse) {
            n_keys = n_sel;
        } else {
            n_keys = (int) std::min((int64_t) n_kv, p + 1);
        }
        for (int h = 0; h < n_head; ++h) {
            const float* qt = q.data() + ((size_t) t * n_head + h) * dim;
            // First pass: the scores and the max.
            std::vector<double> scores((size_t) n_keys);
            double mx = -INFINITY;
            int valid = 0;
            for (int j = 0; j < n_keys; ++j) {
                const int key_idx = sparse ? sel[(size_t) t * n_sel + j] : j;
                if (key_idx < 0 || key_idx >= n_kv || (causal && key_idx > p)) { scores[(size_t) j] = -INFINITY; continue; }
                double dot = 0.0;
                for (int i = 0; i < dim; ++i) dot += qt[i] * (double) kk[(size_t) key_idx * dim + i];
                scores[(size_t) j] = dot * (double) scale;
                mx = std::max(mx, scores[(size_t) j]);
                ++valid;
            }
            if (valid == 0) continue;
            // Second pass: exp and the weighted sum.
            double l = 0.0;
            std::vector<double> acc((size_t) dim, 0.0);
            for (int j = 0; j < n_keys; ++j) {
                if (scores[(size_t) j] == -INFINITY) continue;
                const int key_idx = sparse ? sel[(size_t) t * n_sel + j] : j;
                const double pj = std::exp(scores[(size_t) j] - mx);
                l += pj;
                for (int i = 0; i < dim; ++i) acc[(size_t) i] += pj * (double) vv[(size_t) key_idx * dim + i];
            }
            for (int i = 0; i < dim; ++i) ref[((size_t) t * n_head + h) * dim + i] = acc[(size_t) i] / l;
        }
    }

    float* dq = up(q); float* dk = up(kk); float* dv = up(vv);
    int32_t* dsel = sparse ? up(sel) : nullptr;
    float* dout = dev<float>((size_t) rows * n_head * dim);
    k::nc_mqa_attend(dq, dk, dv, dsel, sparse ? n_sel : 0, dout, dim, n_head, n_kv, scale, pos, rows, nullptr, causal);
    ck(cudaDeviceSynchronize(), "nc_mqa_attend sync");
    const std::vector<float> gpu = down(dout, (size_t) rows * n_head * dim);
    for (void* p : {dq, dk, dv, dout}) free_dev(p);
    if (dsel) free_dev(dsel);

    const double err = max_rel_err(gpu, ref);
    const bool ok = err <= 1e-5;
    std::fprintf(stderr, "  %-26s dim=%3d heads=%2d n_kv=%5d rows=%3d pos=%4lld %s: err %.3g %s\n", tag, dim,
                 n_head, n_kv, rows, (long long) pos, sparse ? "sparse" : "dense ", err, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_idx_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_idx_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(20261218);
    int fails = 0;

    // ---- nc_idx_score ----
    std::fprintf(stderr, "nc_idx_score:\n");
    // the real geometry: idx_dim 128, idx_heads 4
    for (int rows : {1, 3, 16}) fails += test_idx_score(rng, 128, 4, 256, rows, "real 128x4");
    fails += test_idx_score(rng, 128, 4, 4096, 2, "real 128x4 long");
    // a small geometry
    for (int rows : {1, 5}) fails += test_idx_score(rng, 64, 2, 128, rows, "small 64x2");
    // lot 9: the causal mask (a batch of rows at pos .. pos + rows - 1 over n_kv = pos + rows keys) and chunking
    fails += test_idx_score_causal(rng, 128, 4, 300, 12, 288, "causal batch tail");
    fails += test_idx_score_causal(rng, 128, 4, 300, 7, 100, "causal mid");
    fails += test_idx_score_tiled(rng, 256, 16, -1, "tiled full tiles");
    fails += test_idx_score_tiled(rng, 300, 12, 288, "tiled causal tail");
    fails += test_idx_score_tiled(rng, 259, 11, 100, "tiled causal mid");
    fails += test_idx_score_tiled(rng, 37, 3, -1, "tiled small tails");

    // ---- nc_idx_topk ----
    std::fprintf(stderr, "nc_idx_topk:\n");
    // the real top_k: 2048
    fails += test_idx_topk(rng, 4096, 2048, 2, "real k2048");
    fails += test_idx_topk(rng, 2048, 2048, 3, "n==k");
    fails += test_idx_topk(rng, 100, 2048, 2, "n<k");
    // small cases with ties
    fails += test_idx_topk(rng, 512, 64, 4, "small k64");
    fails += test_idx_topk(rng, 33, 7, 3, "tiny k7");

    // ---- idx_select's static + dynamic shared memory at the real 2048-pool selection (HIP limit checked here) ----
#if defined(STRATA_USE_HIP)
    std::fprintf(stderr, "idx_select:\n");
    fails += test_idx_select_shared();
#endif

    // ---- nc_mqa_attend ----
    std::fprintf(stderr, "nc_mqa_attend:\n");
    // the real geometry: head_dim 256, n_head 16, one shared k/v head
    for (int rows : {1, 2, 7}) fails += test_mqa(rng, 256, 16, 512, rows, 0, false, 0, "real 256x16 dense");
    fails += test_mqa(rng, 256, 16, 512, 3, 100, false, 0, "real dense pos=100");
    // sparse: the top-k selection
    fails += test_mqa(rng, 256, 16, 4096, 2, 3000, true, 2048, "real 256x16 sparse");
    fails += test_mqa(rng, 256, 16, 4096, 3, 100, true, 64, "real sparse k64");
    // a small geometry
    for (int rows : {1, 5}) fails += test_mqa(rng, 64, 4, 128, rows, 0, false, 0, "small 64x4 dense");
    fails += test_mqa(rng, 64, 4, 256, 3, 50, true, 32, "small 64x4 sparse");
    // lot 9: a selection holding keys after the token's own (a prompt batch's future keys) is skipped with causal_sel
    fails += test_mqa(rng, 256, 16, 512, 3, 100, true, 128, "real sparse causal", true);

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_idx_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_idx_test: all OK (idx_score 128x4/64x2, idx_topk k2048/k64/k7, mqa 256x16/64x4 dense+sparse)\n");
    return 0;
}
