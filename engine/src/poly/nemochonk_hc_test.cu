// src/poly/nemochonk_hc_test.cu - the NemoChonk hyper-connection kernels (nc_hc_read / nc_hc_write, hc x3,
// static weights) against a CPU reference.  Synthetic tensors at the real geometry (n_embd 3072, hc 3),
// several row counts.  The read is the weighted sum of the streams (the caller's rms_norm is the existing
// kernel, tested elsewhere); the write is the in-place mix @ streams + w outer update.
//
// usage: poly_nemochonk_hc_test   (exit 0: all agree; exit 77: no HIP device, skip)
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace k = strata::poly;

constexpr int N_EMBD = 3072;   // the real model's n_embd
constexpr int HC = 3;          // NemoChonk's hyper_connection.count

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

// CPU reference for the read: y[t][i] = sum_s w[s] * r[t][s][i]
void ref_read(const std::vector<float>& r, const std::vector<float>& w, std::vector<float>& y, int rows, int n) {
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < n; ++i) {
            float acc = 0.f;
            for (int s = 0; s < HC; ++s) acc += w[s] * r[((size_t) t * HC + s) * n + i];
            y[(size_t) t * n + i] = acc;
        }
}

// CPU reference for the write: r[t][dst][i] = sum_src mix[dst][src] * r[t][src][i] + w[dst] * x[t][i]
void ref_write(const std::vector<float>& mix, const std::vector<float>& w, const std::vector<float>& x,
               std::vector<float>& r, int rows, int n) {
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < n; ++i) {
            float in[HC], out[HC];
            for (int s = 0; s < HC; ++s) in[s] = r[((size_t) t * HC + s) * n + i];
            const float xi = x[(size_t) t * n + i];
            for (int dst = 0; dst < HC; ++dst) {
                float v = w[dst] * xi;
                for (int src = 0; src < HC; ++src) v += mix[dst * HC + src] * in[src];
                out[dst] = v;
            }
            for (int s = 0; s < HC; ++s) r[((size_t) t * HC + s) * n + i] = out[s];
        }
}

double max_rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double most = 0.0, largest = 0.0;
    for (float v : b) largest = std::max(largest, (double) std::fabs(v));
    if (largest == 0.0) largest = 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > most) most = d;
    }
    return most / largest;
}

}  // namespace

int main() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_hc_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_hc_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;

    for (int rows : {1, 2, 7, 64}) {
        // --- nc_hc_read ---
        std::vector<float> r((size_t) rows * HC * N_EMBD), w(HC), y_ref((size_t) rows * N_EMBD);
        for (float& v : r) v = nd(rng);
        for (float& v : w) v = nd(rng);
        ref_read(r, w, y_ref, rows, N_EMBD);

        float* dr = up(r);
        float* dw = up(w);
        float* dy = dev<float>((size_t) rows * N_EMBD);
        k::nc_hc_read(dr, dw, dy, N_EMBD, rows, nullptr);
        ck(cudaDeviceSynchronize(), "nc_hc_read sync");
        const std::vector<float> y_gpu = down(dy, (size_t) rows * N_EMBD);
        const double e_read = max_rel_err(y_gpu, y_ref);
        if (e_read > 1e-5) {
            std::fprintf(stderr, "FAIL read rows=%d: max rel err %.3g\n", rows, e_read);
            ++fails;
        }
        free_dev(dr); free_dev(dw); free_dev(dy);

        // --- nc_hc_write ---
        std::vector<float> mix(HC * HC), ww(HC), x((size_t) rows * N_EMBD), r2 = r;
        for (float& v : mix) v = 0.3f * nd(rng);
        for (float& v : ww) v = nd(rng);
        for (float& v : x) v = nd(rng);
        std::vector<float> r_ref = r2;
        ref_write(mix, ww, x, r_ref, rows, N_EMBD);

        float* dmix = up(mix);
        float* dww = up(ww);
        float* dx = up(x);
        float* dr2 = up(r2);
        k::nc_hc_write(dmix, dww, dx, dr2, N_EMBD, rows, nullptr);
        ck(cudaDeviceSynchronize(), "nc_hc_write sync");
        const std::vector<float> r_gpu = down(dr2, (size_t) rows * HC * N_EMBD);
        const double e_write = max_rel_err(r_gpu, r_ref);
        if (e_write > 1e-5) {
            std::fprintf(stderr, "FAIL write rows=%d: max rel err %.3g\n", rows, e_write);
            ++fails;
        }
        free_dev(dmix); free_dev(dww); free_dev(dx); free_dev(dr2);

        std::fprintf(stderr, "  rows=%3d: read err %.3g, write err %.3g %s\n", rows, e_read, e_write,
                     (e_read <= 1e-5 && e_write <= 1e-5) ? "OK" : "FAIL");
    }

    // --- in-place safety: write reads all streams before writing any (same thread) ---
    {
        const int rows = 4;
        std::vector<float> r((size_t) rows * HC * N_EMBD), mix(HC * HC), w(HC), x((size_t) rows * N_EMBD);
        for (float& v : r) v = nd(rng);
        for (float& v : mix) v = 0.3f * nd(rng);
        for (float& v : w) v = nd(rng);
        for (float& v : x) v = nd(rng);
        std::vector<float> r_ref = r;
        ref_write(mix, w, x, r_ref, rows, N_EMBD);
        float* dmix = up(mix); float* dw = up(w); float* dx = up(x); float* dr = up(r);
        k::nc_hc_write(dmix, dw, dx, dr, N_EMBD, rows, nullptr);
        ck(cudaDeviceSynchronize(), "in-place sync");
        const std::vector<float> r_gpu = down(dr, r.size());
        const double e = max_rel_err(r_gpu, r_ref);
        if (e > 1e-5) { std::fprintf(stderr, "FAIL in-place: max rel err %.3g\n", e); ++fails; }
        free_dev(dmix); free_dev(dw); free_dev(dx); free_dev(dr);
    }

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_hc_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_hc_test: all OK (n_embd %d, hc %d, rows 1/2/7/64 + in-place)\n", N_EMBD, HC);
    return 0;
}
