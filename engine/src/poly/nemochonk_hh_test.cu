// src/poly/nemochonk_hh_test.cu - the NemoChonk Householder recurrent mixer (nc_hh_step, r = 3 sub-steps of
// the gated delta net op) against a CPU reference.  Synthetic tensors at the real geometry (d 128, v 64,
// h 24, r 3) and a small one, several row counts, plus a decay-clamp case.  The CPU oracle is written from
// the reference math (llama.cpp's src/models/nemochonk.cpp build_gdp over ggml's gated_delta_net op, master
// 752103e9) in double precision: the token's r op rows (decay on the first, query read on the last), the
// queries' and keys' L2 norms with the op's 1/sqrt(d) folded into the query, the decay-then-delta state
// update, and the epilogue (last sub-step's low v rows, silu gate, RMS norm over v, output norm).  Both the
// epilogue's output and the final state are compared.
//
// usage: poly_nemochonk_hh_test   (exit 0: all agree; exit 77: no HIP device, skip)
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

constexpr float L2_EPS = 1e-6f;    // the reference's build_gdn_l2_norm eps (hardcoded in build_gdp)
constexpr float RMS_EPS = 1e-5f;  // attention.layer_norm_rms_epsilon of the reference file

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

// The CPU oracle, from the reference math.  Inputs are the short conv's outputs (qm/km/vm), the gates'
// projections (alpha/beta), dt, a, the output gate's projection and norm, and the initial state.  Outputs:
// gated (rows * h * v) and the final state (h * d * d).  All in double.
struct Oracle {
    int d, v, h, r, rows;
    float decay_min;
    std::vector<double> gated, state;

    Oracle(int d_, int v_, int h_, int r_, int rows_, float dm, const std::vector<float>& qm,
           const std::vector<float>& km, const std::vector<float>& vm, const std::vector<float>& alpha,
           const std::vector<float>& beta, const std::vector<float>& dt, const std::vector<float>& a,
           const std::vector<float>& gate, const std::vector<float>& o_norm, const std::vector<float>& s0)
        : d(d_), v(v_), h(h_), r(r_), rows(rows_), decay_min(dm) {
        const size_t hd = (size_t) h * d, hv = (size_t) h * v;
        gated.assign((size_t) rows * hv, 0.0);
        state.assign(s0.begin(), s0.end());
        std::vector<double> out((size_t) rows * r * hd, 0.0);
        for (int pos = 0; pos < rows; ++pos) {
            for (int step = 0; step < r; ++step) {
                const int row = pos * r + step;
                for (int hidx = 0; hidx < h; ++hidx) {
                    // the op row's query (zero but at the last step), key and value, L2-normed; the query
                    // also takes the op's 1/sqrt(d) output scale, as gdn_norm_kernel folds it in
                    std::vector<double> q(d, 0.0), kk(d), vv(d, 0.0);
                    double qs = 0.0, ks = 0.0;
                    for (int i = 0; i < d; ++i) {
                        if (step == r - 1) q[i] = qm[(size_t) pos * hd + (size_t) hidx * d + i];
                        kk[i] = km[((size_t) pos * r + step) * hd + (size_t) hidx * d + i];
                        if (i < v) vv[i] = vm[((size_t) pos * r + step) * hv + (size_t) hidx * v + i];
                        qs += q[i] * q[i];
                        ks += kk[i] * kk[i];
                    }
                    const double qscale = 1.0 / std::sqrt(qs + L2_EPS) / std::sqrt((double) d);
                    const double kscale = 1.0 / std::sqrt(ks + L2_EPS);
                    for (int i = 0; i < d; ++i) q[i] *= qscale, kk[i] *= kscale;
                    // the gates: the decay on the first sub-step only, the share sigmoided
                    double g = alpha[(size_t) pos * h + hidx] + dt[hidx];
                    g = (g > 20.0 ? g : std::log(1.0 + std::exp(g))) * a[hidx];
                    if (decay_min < 0.0f) g = std::min(std::max(g, (double) decay_min), 0.0);
                    const double decay = step == 0 ? std::exp(g) : 1.0;
                    const double x = beta[((size_t) pos * r + step) * h + hidx];
                    const double share = 1.0 / (1.0 + std::exp(-x));
                    // the decay-then-delta update of the head's d x d state, s[j * d + i] = S[i][j]
                    double* S = state.data() + (size_t) hidx * d * d;
                    for (int j = 0; j < d; ++j)
                        for (int i = 0; i < d; ++i) S[(size_t) j * d + i] *= decay;
                    std::vector<double> delta(d);
                    for (int j = 0; j < d; ++j) {
                        double sk = 0.0;
                        for (int i = 0; i < d; ++i) sk += S[(size_t) j * d + i] * kk[i];
                        delta[j] = (vv[j] - sk) * share;
                    }
                    for (int j = 0; j < d; ++j)
                        for (int i = 0; i < d; ++i) S[(size_t) j * d + i] += kk[i] * delta[j];
                    double* o = out.data() + (size_t) row * hd + (size_t) hidx * d;
                    for (int j = 0; j < d; ++j) {
                        double acc = 0.0;
                        for (int i = 0; i < d; ++i) acc += S[(size_t) j * d + i] * q[i];
                        o[j] = acc;
                    }
                }
            }
            // the epilogue: the last sub-step's low v rows, the silu gate, the RMS norm over v, the norm
            for (int hidx = 0; hidx < h; ++hidx) {
                const double* o = out.data() + ((size_t) pos * r + (r - 1)) * hd + (size_t) hidx * d;
                std::vector<double> val(v);
                double ss = 0.0;
                for (int j = 0; j < v; ++j) {
                    const double z = gate[(size_t) pos * hv + (size_t) hidx * v + j];
                    val[j] = o[j] * (z / (1.0 + std::exp(-z)));
                    ss += val[j] * val[j];
                }
                const double scale = 1.0 / std::sqrt(ss / v + RMS_EPS);
                for (int j = 0; j < v; ++j)
                    gated[(size_t) pos * hv + (size_t) hidx * v + j] =
                        val[j] * scale * o_norm[(size_t) hidx * v + j];
            }
        }
    }
};

// One test case at a geometry: random inputs, the GPU run, the oracle, both compared.
int run_case(std::mt19937& rng, int d, int v, int h, int r, int rows, float decay_min, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t hd = (size_t) h * d, hv = (size_t) h * v;
    std::vector<float> qm((size_t) rows * hd), km((size_t) rows * r * hd), vm((size_t) rows * r * hv);
    std::vector<float> alpha((size_t) rows * h), beta((size_t) rows * r * h), dt(h), a(h);
    std::vector<float> gate((size_t) rows * hv), o_norm(hv), s0((size_t) h * d * d);
    for (float& x : qm) x = nd(rng);
    for (float& x : km) x = nd(rng);
    for (float& x : vm) x = nd(rng);
    for (float& x : alpha) x = nd(rng);
    for (float& x : beta) x = nd(rng);
    for (float& x : gate) x = nd(rng);
    for (float& x : o_norm) x = nd(rng);
    for (float& x : dt) x = 0.1f * nd(rng);
    for (float& x : a) x = -1.0f - 0.5f * std::fabs(nd(rng));   // a log-decay, negative as in the file
    for (float& x : s0) x = 0.02f * nd(rng);

    Oracle ref(d, v, h, r, rows, decay_min, qm, km, vm, alpha, beta, dt, a, gate, o_norm, s0);

    float* dqm = up(qm); float* dkm = up(km); float* dvm = up(vm);
    float* dalpha = up(alpha); float* dbeta = up(beta); float* ddt = up(dt); float* da = up(a);
    float* dgate = up(gate); float* do_norm = up(o_norm); float* ds = up(s0);
    float* dqkv = dev<float>((size_t) rows * r * 3 * hd);
    float* ddecay = dev<float>((size_t) rows * r * h);
    float* dshare = dev<float>((size_t) rows * r * h);
    float* dout = dev<float>((size_t) rows * r * hd);
    float* dgated = dev<float>((size_t) rows * hv);
    k::nc_hh_step(dqm, dkm, dvm, dalpha, dbeta, ddt, da, dgate, do_norm, dqkv, ddecay, dshare, ds, dout, dgated,
                  d, v, h, r, rows, L2_EPS, RMS_EPS, decay_min, nullptr);
    ck(cudaDeviceSynchronize(), "nc_hh_step sync");
    const std::vector<float> gated_gpu = down(dgated, (size_t) rows * hv);
    const std::vector<float> state_gpu = down(ds, (size_t) h * d * d);
    for (void* p : {dqm, dkm, dvm, dalpha, dbeta, ddt, da, dgate, do_norm, ds, dqkv, ddecay, dshare, dout, dgated})
        free_dev(p);

    const double e_out = max_rel_err(gated_gpu, ref.gated);
    const double e_state = max_rel_err(state_gpu, ref.state);
    const bool ok = e_out <= 1e-5 && e_state <= 1e-5;
    std::fprintf(stderr, "  %-22s rows=%3d: out err %.3g, state err %.3g %s\n", tag, rows, e_out, e_state,
                 ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_hh_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_hh_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(1234);
    int fails = 0;
    // the real geometry: d 128, v 64, h 24, r 3 (ssm.state_size, inner/group, group_count, householder)
    for (int rows : {1, 2, 7, 64}) fails += run_case(rng, 128, 64, 24, 3, rows, 0.0f, "real d128 v64 h24");
    // a small geometry (another switch case of the state kernel) and the decay clamp the reference applies
    // only when ssm.decay_min is negative (absent from the reference file: no clamp there)
    for (int rows : {1, 5}) fails += run_case(rng, 64, 32, 2, 3, rows, 0.0f, "small d64 v32 h2");
    fails += run_case(rng, 64, 32, 2, 3, 5, -0.5f, "clamp decay_min=-0.5");

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_hh_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_hh_test: all OK (real d128 v64 h24 r3 rows 1/2/7/64, small d64 v32 h2, clamp)\n");
    return 0;
}
