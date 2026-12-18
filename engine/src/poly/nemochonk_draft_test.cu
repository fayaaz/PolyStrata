// src/poly/nemochonk_draft_test.cu - the mechanism NemoChonk's MTP draft stands on (lots 7-8), piece by piece
// against CPU oracles:
//
//   proposal      likeliest() over a full 262,144-token vocabulary: the guess and its probability;
//                 native_mmvq (Q8_0, the real output matrix's type, n_in 3072) at n_out 262,144 against a CPU
//                 oracle, and its first 131,072 rows bit for bit against the launch of 131,072 rows (lot 7 blamed
//                 the full-vocabulary product for a parity bug; lot 8 found the real cause below, and this keeps
//                 the product honest);
//   verification  the window's state snapshots (keep() puts back the recurrent state after the last right token):
//                 conv4_silu's and nc_hh_step's snapshots after the tokens of a mask against the state a run of just
//                 those tokens leaves (CPU oracle for the Householder state; the conv's is exact), and the
//                 acceptance replay: restoring the snapshot after token k and running tokens k+1.. gives the
//                 outputs and the final state the window itself gave (bit for bit);
//
// The acceptance rule itself (a guess is kept when the model's own pick at its place is the guess) lives in
// main.cpp's loop; its end-to-end check is the run parity of tmp/w7/lot8 (draft vs --no-draft, with guesses forced
// wrong).  Synthetic tensors at the real geometry (d 128, v 64, h 24, r 3; a conv slice of 3,072 channels).
//
// usage: poly_nemochonk_draft_test   (exit 0: all agree; exit 77: no HIP device, skip)
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

namespace k = strata::poly;
namespace K = strata::kernels;

constexpr float L2_EPS = 1e-6f;
constexpr float RMS_EPS = 1e-5f;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return (T*) p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return v;
}
void sync() { ck(cudaDeviceSynchronize(), "sync"); }

double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
    double most = 0.0, largest = 0.0;
    for (double v : b) largest = std::max(largest, std::fabs(v));
    if (largest == 0.0) largest = 1.0;
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs((double) a[i] - b[i]));
    return most / largest;
}
bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// ---------------------------------------------------------------------------------------------- proposal

int test_likeliest(std::mt19937& rng, int n, int planted, const char* tag) {
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> x((size_t) n);
    for (float& v : x) v = nd(rng);
    x[(size_t) planted] = 40.0f;   // the clear maximum
    float* dx = up(x);
    k::Likeliest* dout = dev<k::Likeliest>(1);
    k::likeliest(dx, n, dout, nullptr);
    sync();
    const k::Likeliest got = down(dout, 1)[0];
    // the oracle: the first maximum's index and 1 / sum(exp(v - max)) over the values within 20 of the maximum
    const auto mx = std::max_element(x.begin(), x.end());
    double sum = 0.0;
    for (float v : x)
        if (v > *mx - 20.0f) sum += std::exp((double) v - (double) *mx);
    const double prob = 1.0 / sum;
    const bool ok = got.token == (int) (mx - x.begin()) && std::fabs(got.prob - prob) <= 1e-5 * std::max(1.0, prob);
    std::fprintf(stderr, "  %-28s n=%6d: token %d (want %d), prob %.7f (want %.7f) %s\n", tag, n, got.token,
                 (int) (mx - x.begin()), got.prob, prob, ok ? "OK" : "FAIL");
    cudaFree(dx);
    cudaFree(dout);
    return ok ? 0 : 1;
}

// ggml's block_q8_0 (an fp16 scale, 32 int8: 34 bytes) of a row.
void q8_0_row(const float* x, int n, uint8_t* out) {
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

// The output matrix's product at the draft's sizes: Q8_0 weights of n_in 3072 (the real model's), one token.
int test_output_product(std::mt19937& rng, int n_in, int n_out) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t row_bytes = (size_t) (n_in / 32) * 34;
    // weights are built from 4096 distinct random rows, repeated with a per-row sign and a per-row scale, so the
    // 855 MB matrix costs seconds, and the rows still differ from each other
    const int base = 4096;
    std::vector<uint8_t> brow((size_t) base * row_bytes);
    std::vector<float> row(n_in);
    for (int r = 0; r < base; ++r) {
        for (float& v : row) v = nd(rng) * 0.05f;
        q8_0_row(row.data(), n_in, brow.data() + (size_t) r * row_bytes);
    }
    std::vector<uint8_t> w((size_t) n_out * row_bytes);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* dst = w.data() + (size_t) r * row_bytes;
        std::memcpy(dst, brow.data() + (size_t) (r % base) * row_bytes, row_bytes);
        // a per-row scale: the fp16 scale of every block multiplied by (1 + r / n_out), so rows differ
        const float f = 1.0f + (float) (r / base) / (float) (n_out / base);
        for (int b = 0; b < n_in / 32; ++b) {
            __half h;
            std::memcpy(&h, dst + b * 34, 2);
            h = __float2half(__half2float(h) * f);
            std::memcpy(dst + b * 34, &h, 2);
        }
    }
    std::vector<float> x(n_in);
    for (float& v : x) v = nd(rng);
    uint8_t* dw = up(w);
    float* dx = up(x);
    uint8_t* dq = (uint8_t*) dev<uint8_t>(K::native_q8_1_bytes(n_in));
    float* dy = dev<float>((size_t) n_out + 4096);
    float* dy_half = dev<float>((size_t) n_out / 2 + 4096);
    cudaStream_t stream = nullptr;   // native MMVQ requires a real stream
    ck(cudaStreamCreate(&stream), "stream create");
    K::native_quantize_q8_1(dx, dq, n_in, 1, stream);
    K::native_mmvq(8, dw, dq, dy, n_in, n_out, 1, stream);
    K::native_mmvq(8, dw, dq, dy_half, n_in, n_out / 2, 1, stream);
    ck(cudaStreamSynchronize(stream), "stream sync");
    sync();
    cudaStreamDestroy(stream);
    const std::vector<float> y = down(dy, (size_t) n_out);
    const std::vector<float> yh = down(dy_half, (size_t) n_out / 2);
    // the oracle: dequantized weights . x in double (the kernel quantizes x to Q8_1, hence the tolerance)
    std::vector<double> ref((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* src = w.data() + (size_t) r * row_bytes;
        double acc = 0.0;
        for (int b = 0; b < n_in / 32; ++b) {
            __half h;
            std::memcpy(&h, src + b * 34, 2);
            const double sc = (double) __half2float(h);
            double s = 0.0;
            for (int i = 0; i < 32; ++i) s += (double) (int8_t) src[b * 34 + 2 + i] * (double) x[(size_t) b * 32 + i];
            acc += sc * s;
        }
        ref[(size_t) r] = acc;
    }
    const double err = rel_err(y, ref);
    const bool prefix = same_bits(y.data(), yh.data(), (size_t) n_out / 2);
    const bool ok = err <= 1.5e-2 && prefix;
    std::fprintf(stderr, "  native_mmvq Q8_0 n_in=%d n_out=%d: err vs CPU %.3g (x quantized to Q8_1), first %d rows bit-equal to the %d-row launch: %s -> %s\n",
                 n_in, n_out, err, n_out / 2, n_out / 2, prefix ? "yes" : "NO", ok ? "OK" : "FAIL");
    for (void* p : {(void*) dw, (void*) dx, (void*) dq, (void*) dy, (void*) dy_half}) cudaFree(p);
    return ok ? 0 : 1;
}

// ------------------------------------------------------------------------------------------ verification

// The conv4 state after token t of a run: the last 3 inputs, the earlier ones from the state before the run.
int test_conv_snapshots(std::mt19937& rng, int channels, int rows, unsigned mask, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) rows * channels), w((size_t) channels * 4), s0((size_t) channels * 3);
    for (float& v : x) v = nd(rng);
    for (float& v : w) v = nd(rng);
    for (float& v : s0) v = nd(rng);
    const int n_snap = std::popcount(mask);
    const size_t stride = (size_t) channels * 3 + 17;   // a recurrent state's size: snapshots sit a stride apart
    float* dx = up(x);
    float* dw = up(w);
    float* ds = up(s0);
    float* dout = dev<float>((size_t) rows * channels);
    float* dsnap = dev<float>((size_t) n_snap * stride);
    k::conv4_silu(dx, ds, dw, dout, channels, rows, nullptr, dsnap, stride, mask);
    sync();
    const std::vector<float> snap = down(dsnap, (size_t) n_snap * stride);
    int bad = 0, idx = 0;
    for (int t = 0; t < rows; ++t) {
        if (!(mask >> t & 1u)) continue;
        for (int c = 0; c < channels; ++c)
            for (int j = 0; j < 3; ++j) {
                const int src = t - 2 + j;   // the input 2-j... steps back: state[j] = input (t - 2 + j)
                const float want = src >= 0 ? x[(size_t) src * channels + c] : s0[(size_t) c * 3 + (3 + src)];
                if (snap[(size_t) idx * stride + (size_t) c * 3 + j] != want) ++bad;
            }
        ++idx;
    }
    std::fprintf(stderr, "  conv4_silu snapshots %-18s rows=%d mask=0x%02x: %d wrong values %s\n", tag, rows, mask, bad,
                 bad ? "FAIL" : "OK");
    for (void* p : {(void*) dx, (void*) dw, (void*) ds, (void*) dout, (void*) dsnap}) cudaFree(p);
    return bad ? 1 : 0;
}

// The Householder oracle (the reference math, double): the state after `rows` tokens from s0.
struct HhIn {
    int d, v, h, r, rows;
    std::vector<float> qm, km, vm, alpha, beta, dt, a, gate, o_norm, s0;
};

std::vector<double> hh_state_oracle(const HhIn& in, int rows) {
    const int d = in.d, v = in.v, h = in.h, r = in.r;
    const size_t hd = (size_t) h * d, hv = (size_t) h * v;
    std::vector<double> state(in.s0.begin(), in.s0.end());
    for (int pos = 0; pos < rows; ++pos)
        for (int step = 0; step < r; ++step)
            for (int hidx = 0; hidx < h; ++hidx) {
                std::vector<double> q(d, 0.0), kk(d), vv(d, 0.0);
                double ks = 0.0;
                for (int i = 0; i < d; ++i) {
                    kk[i] = in.km[((size_t) pos * r + step) * hd + (size_t) hidx * d + i];
                    if (i < v) vv[i] = in.vm[((size_t) pos * r + step) * hv + (size_t) hidx * v + i];
                    ks += kk[i] * kk[i];
                }
                const double kscale = 1.0 / std::sqrt(ks + L2_EPS);
                for (int i = 0; i < d; ++i) kk[i] *= kscale;
                double g = in.alpha[(size_t) pos * h + hidx] + in.dt[hidx];
                g = (g > 20.0 ? g : std::log(1.0 + std::exp(g))) * in.a[hidx];
                const double decay = step == 0 ? std::exp(g) : 1.0;
                const double x = in.beta[((size_t) pos * r + step) * h + hidx];
                const double share = 1.0 / (1.0 + std::exp(-x));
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
            }
    return state;
}

struct HhDev {
    float *qm, *km, *vm, *alpha, *beta, *dt, *a, *gate, *o_norm, *qkv, *decay, *share, *out, *gated;
};

HhDev hh_upload(const HhIn& in, int rows) {
    const size_t hd = (size_t) in.h * in.d, hv = (size_t) in.h * in.v;
    HhDev d{};
    d.qm = up(in.qm); d.km = up(in.km); d.vm = up(in.vm); d.alpha = up(in.alpha); d.beta = up(in.beta);
    d.dt = up(in.dt); d.a = up(in.a); d.gate = up(in.gate); d.o_norm = up(in.o_norm);
    d.qkv = dev<float>((size_t) rows * in.r * 3 * hd);
    d.decay = dev<float>((size_t) rows * in.r * in.h);
    d.share = dev<float>((size_t) rows * in.r * in.h);
    d.out = dev<float>((size_t) rows * in.r * hd);
    d.gated = dev<float>((size_t) rows * hv);
    return d;
}

void hh_free(HhDev& d) {
    for (void* p : {(void*) d.qm, (void*) d.km, (void*) d.vm, (void*) d.alpha, (void*) d.beta, (void*) d.dt,
                    (void*) d.a, (void*) d.gate, (void*) d.o_norm, (void*) d.qkv, (void*) d.decay, (void*) d.share,
                    (void*) d.out, (void*) d.gated})
        cudaFree(p);
}

// The window of `rows` tokens with snapshots after the tokens of `mask`: every snapshot against the oracle's
// state after that many tokens, then keep()'s replay: from the snapshot after token t, tokens t+1.. again must
// give the window's own outputs for them and its final state, bit for bit.
int test_hh_snapshots(std::mt19937& rng, int d, int v, int h, int r, int rows, unsigned mask, const char* tag) {
    std::normal_distribution<float> nd(0.f, 1.f);
    HhIn in{d, v, h, r, rows, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    const size_t hd = (size_t) h * d, hv = (size_t) h * v, sn = (size_t) h * d * d;
    in.qm.resize((size_t) rows * hd); in.km.resize((size_t) rows * r * hd); in.vm.resize((size_t) rows * r * hv);
    in.alpha.resize((size_t) rows * h); in.beta.resize((size_t) rows * r * h); in.dt.resize(h); in.a.resize(h);
    in.gate.resize((size_t) rows * hv); in.o_norm.resize(hv); in.s0.resize(sn);
    for (auto* vec : {&in.qm, &in.km, &in.vm, &in.alpha, &in.beta, &in.gate, &in.o_norm})
        for (float& x : *vec) x = nd(rng);
    for (float& x : in.dt) x = 0.1f * nd(rng);
    for (float& x : in.a) x = -1.0f - 0.5f * std::fabs(nd(rng));
    for (float& x : in.s0) x = 0.02f * nd(rng);

    // the op-row mask nemochonk.cpp builds: token t's last sub-step
    unsigned op_mask = 0;
    for (int t = 0; t < rows; ++t)
        if (mask >> t & 1u) op_mask |= 1u << (t * r + r - 1);
    const int n_snap = std::popcount(mask);
    const size_t stride = sn + 5;   // a block's state sits inside a larger recurrent state

    // the window
    HhDev g = hh_upload(in, rows);
    float* ds = up(in.s0);
    float* dsnap = dev<float>((size_t) n_snap * stride);
    k::nc_hh_step(g.qm, g.km, g.vm, g.alpha, g.beta, g.dt, g.a, g.gate, g.o_norm, g.qkv, g.decay, g.share, ds, g.out,
                  g.gated, d, v, h, r, rows, L2_EPS, RMS_EPS, 0.0f, nullptr, dsnap, stride, op_mask);
    sync();
    const std::vector<float> snaps = down(dsnap, (size_t) n_snap * stride);
    const std::vector<float> final_state = down(ds, sn);
    const std::vector<float> gated_all = down(g.gated, (size_t) rows * hv);

    int fails = 0;
    double worst = 0.0;
    int idx = 0;
    for (int t = 0; t < rows; ++t) {
        if (!(mask >> t & 1u)) continue;
        const std::vector<double> want = hh_state_oracle(in, t + 1);
        const std::vector<float> got(snaps.begin() + (size_t) idx * stride, snaps.begin() + (size_t) idx * stride + sn);
        worst = std::max(worst, rel_err(got, want));
        ++idx;
    }
    if (worst > 1e-5) ++fails;

    // keep()'s replay from the snapshot after token t (the window's tokens t+1.. run again from that state)
    int replays = 0, replay_bad = 0;
    idx = 0;
    for (int t = 0; t + 1 < rows; ++t) {
        if (!(mask >> t & 1u)) continue;
        const int m = rows - (t + 1);
        // the same inputs from token t+1 on (row-major per token, so the slices start at that token)
        float* rs = dev<float>(sn);
        ck(cudaMemcpy(rs, dsnap + (size_t) idx * stride, sn * sizeof(float), cudaMemcpyDeviceToDevice), "restore");
        k::nc_hh_step(g.qm + (size_t) (t + 1) * hd, g.km + (size_t) (t + 1) * r * hd, g.vm + (size_t) (t + 1) * r * hv,
                      g.alpha + (size_t) (t + 1) * h, g.beta + (size_t) (t + 1) * r * h, g.dt, g.a,
                      g.gate + (size_t) (t + 1) * hv, g.o_norm, g.qkv, g.decay, g.share, rs, g.out,
                      g.gated + (size_t) (t + 1) * hv, d, v, h, r, m, L2_EPS, RMS_EPS, 0.0f, nullptr);
        sync();
        // the replay overwrote the window's gated rows t+1.. in place: they must still be the same bits
        const std::vector<float> st2 = down(rs, sn);
        const std::vector<float> gated_now = down(g.gated, (size_t) rows * hv);
        const bool ok = same_bits(st2.data(), final_state.data(), sn) &&
                        same_bits(gated_now.data(), gated_all.data(), (size_t) rows * hv);
        ++replays;
        replay_bad += ok ? 0 : 1;
        cudaFree(rs);
        ++idx;
    }
    fails += replay_bad;
    std::fprintf(stderr, "  hh snapshots %-16s rows=%d mask=0x%02x: worst state err %.3g, replay from each snapshot bit-equal %d/%d -> %s\n",
                 tag, rows, mask, worst, replays - replay_bad, replays, fails ? "FAIL" : "OK");
    hh_free(g);
    cudaFree(ds);
    cudaFree(dsnap);
    return fails ? 1 : 0;
}

}  // namespace

int run_all();

int main() {
    try {
        return run_all();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poly_nemochonk_draft_test: exception: %s\n", e.what());
        return 3;
    }
}

int run_all() {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (dev_count == 0) {
        std::fprintf(stderr, "poly_nemochonk_draft_test: no GPU device, skip\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::fprintf(stderr, "poly_nemochonk_draft_test: device 0 = %s\n", prop.name);

    std::mt19937 rng(2026);
    int fails = 0;
    std::fprintf(stderr, "proposal:\n");
    fails += test_likeliest(rng, 262144, 200000, "full vocab, max past 131072");
    fails += test_likeliest(rng, 262144, 5, "full vocab, max early");
    fails += test_likeliest(rng, 131072, 77777, "half vocab");
    fails += test_output_product(rng, 3072, 262144);
    std::fprintf(stderr, "verification (the window's state snapshots and keep()'s replay):\n");
    // the real conv: three slices of q 3072, k 9216, v 4608 channels... a slice at the real width and a small one
    for (unsigned mask : {0x1fu, 0x15u, 0x01u, 0x10u}) fails += test_conv_snapshots(rng, 3072, 6, mask, "real width");
    fails += test_conv_snapshots(rng, 40, 5, 0x0fu, "small");
    // the real Householder geometry, window of 5 and 8 tokens: all but the last leave a state (the core's
    // snap_tokens() for a window within its snapshot places), and a spread of places
    fails += test_hh_snapshots(rng, 128, 64, 24, 3, 5, 0x0fu, "real, all-but-last");
    fails += test_hh_snapshots(rng, 128, 64, 24, 3, 8, 0x7fu, "real, all-but-last");
    fails += test_hh_snapshots(rng, 128, 64, 24, 3, 8, 0x49u, "real, spread");
    fails += test_hh_snapshots(rng, 64, 32, 2, 3, 6, 0x1fu, "small, all-but-last");

    if (fails) {
        std::fprintf(stderr, "poly_nemochonk_draft_test: %d FAILURES\n", fails);
        return 1;
    }
    std::printf("poly_nemochonk_draft_test: all OK (likeliest 262144, native_mmvq Q8_0 n_out 262144, conv + Householder window snapshots and keep() replay)\n");
    return 0;
}
