// src/kernels/cvec_parity.cpp - the control vector kernel (strata/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.

#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    // ---- 5. GLP v4 concat + oblique + relu + preserve_norm + decode_only
    std::printf("glp v4 preserve_norm & decode_only\n");
    {
        k::CvecV5Payload p;
        p.n_layers      = L;
        p.n_embd        = N;
        p.hc            = HC;
        p.mode          = 0;
        p.clamp         = k::kCvecClampRelu;
        p.stream_conv   = k::kCvecStreamConcat;
        p.rank          = 1;
        p.preserve_norm = 1;
        p.apply_scope   = k::kCvecScopeDecodeOnly;
        p.first         = 4;
        p.last          = 44;
        p.dir.assign((size_t) (L * D), 0.0f);
        p.probe.assign((size_t) (L * D), 0.0f);
        p.scale.assign((size_t) L, 0.0f);
        p.bias.assign((size_t) L, 0.0f);
        p.tau.assign((size_t) L, 0.0f);

        // Unit direction v and oblique biorthogonal probe w = v + 0.5 u (u perp v => w.v = 1)
        std::vector<double> v(D), u(D);
        double vn2 = 0.0;
        for (int64_t j = 0; j < D; ++j) { v[j] = nd(rng); vn2 += v[j] * v[j]; }
        const double vn = std::sqrt(vn2);
        for (int64_t j = 0; j < D; ++j) v[j] /= vn;
        double uv = 0.0;
        for (int64_t j = 0; j < D; ++j) { u[j] = nd(rng); uv += u[j] * v[j]; }
        double un2 = 0.0;
        for (int64_t j = 0; j < D; ++j) { u[j] -= uv * v[j]; un2 += u[j] * u[j]; }
        const double un = std::sqrt(un2);
        for (int64_t j = 0; j < D; ++j) {
            p.dir[(size_t) (kLayer * D + j)]   = (float) v[j];
            p.probe[(size_t) (kLayer * D + j)] = (float) (v[j] + 0.5 * u[j] / un);
        }
        p.scale[(size_t) kLayer] = 1.25f;
        p.bias[(size_t) kLayer]  = -2.0f; // ensure w.h - b > 0 on tokens so ReLU fires

        if (!k::cvec_upload_v5(p, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }

        // decode_only + is_prefill=true must leave R bitwise unchanged
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr, /*is_prefill*/ true);
        ck(cudaDeviceSynchronize(), "decode_only prefill skip");
        check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0,
              "decode_only skips prefill tokens (bitwise unchanged)");

        // decode_only + is_prefill=false applies oblique ReLU + restores exact L2 norm per token
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr, /*is_prefill*/ false);
        ck(cudaDeviceSynchronize(), "decode_only decode apply + preserve_norm");
        const auto got = down(dR, R.size());
        double worst_err = 0.0, worst_norm_err = 0.0;
        int fired = 0;
        for (int64_t t = 0; t < T; ++t) {
            const float* h = R.data() + t * D;
            const float* g = got.data() + t * D;
            const float* vd = p.dir.data() + kLayer * D;
            const float* wd = p.probe.data() + kLayer * D;
            double nb2 = 0.0, na2 = 0.0, dot = 0.0;
            for (int64_t j = 0; j < D; ++j) {
                nb2 += (double) h[j] * h[j];
                na2 += (double) g[j] * g[j];
                dot += (double) h[j] * wd[j];
            }
            const double c = std::fmax(0.0, dot - (double) p.bias[(size_t) kLayer]) * (double) p.scale[(size_t) kLayer];
            if (c > 0.0) ++fired;
            std::vector<double> ref(D);
            double r2 = 0.0;
            for (int64_t j = 0; j < D; ++j) {
                ref[j] = (double) h[j] - c * (double) vd[j];
                r2 += ref[j] * ref[j];
            }
            const double sc = std::sqrt(nb2 / r2);
            for (int64_t j = 0; j < D; ++j) {
                worst_err = std::fmax(worst_err, std::fabs((double) g[j] - ref[j] * sc));
            }
            worst_norm_err = std::fmax(worst_norm_err, std::fabs(std::sqrt(na2) - std::sqrt(nb2)) / std::sqrt(nb2));
        }
        std::printf("    fired=%d/%lld, max |err| %.3g, max rel norm err %.3g\n",
                    fired, (long long) T, worst_err, worst_norm_err);
        check(fired > 0, "oblique ReLU fired on test tokens");
        check(worst_err < 1e-3, "concat oblique ReLU + preserve_norm matches host reference");
        check(worst_norm_err < 1e-5, "preserve_norm restores pre-projection L2 norm");
    }

    // ---- 6. GLP v5 T-1 decode_only boundary + GLP v6 gate, response_knee & per-token mod
    std::printf("glp v5/v6 decode_only T-1 + gate + response_knee + mod\n");
    {
        k::CvecV5Payload p;
        p.n_layers      = L;
        p.n_embd        = N;
        p.hc            = HC;
        p.mode          = 0;
        p.clamp         = k::kCvecClampRelu;
        p.stream_conv   = k::kCvecStreamConcat;
        p.rank          = 1;
        p.preserve_norm = 1;
        p.apply_scope   = k::kCvecScopeDecodeOnly;
        p.first         = 4;
        p.last          = 44;
        p.dir.assign((size_t) (L * D), 0.0f);
        p.probe.assign((size_t) (L * D), 0.0f);
        p.scale.assign((size_t) L, 0.0f);
        p.bias.assign((size_t) L, 0.0f);
        p.tau.assign((size_t) L, 0.0f);
        p.knee.assign((size_t) L, 0.0f);
        p.has_gate   = 1;
        p.gate_layer = (int) kLayer;
        p.gate_vec.assign((size_t) D, 0.0f);
        p.gate_beta  = 3.0f;
        p.gate_floor = 0.05f;
        p.gate_ceil  = 0.95f;
        p.mod_vec.assign((size_t) (L * D), 0.0f);
        p.mod_bias.assign((size_t) L, 0.0f);
        p.has_mod_layer.assign((size_t) L, 0);
        p.mod_beta = 2.0f;

        std::vector<double> v(D), u(D), gv(D), mv(D);
        double vn2 = 0.0, gn2 = 0.0, mn2 = 0.0;
        for (int64_t j = 0; j < D; ++j) {
            v[j] = nd(rng); vn2 += v[j] * v[j];
            gv[j] = nd(rng); gn2 += gv[j] * gv[j];
            mv[j] = nd(rng); mn2 += mv[j] * mv[j];
        }
        for (int64_t j = 0; j < D; ++j) {
            v[j] /= std::sqrt(vn2);
            gv[j] /= std::sqrt(gn2);
            mv[j] /= std::sqrt(mn2);
        }
        double uv = 0.0;
        for (int64_t j = 0; j < D; ++j) { u[j] = nd(rng); uv += u[j] * v[j]; }
        double un2 = 0.0;
        for (int64_t j = 0; j < D; ++j) { u[j] -= uv * v[j]; un2 += u[j] * u[j]; }
        for (int64_t j = 0; j < D; ++j) {
            p.dir[(size_t) (kLayer * D + j)]     = (float) v[j];
            p.probe[(size_t) (kLayer * D + j)]   = (float) (v[j] + 0.5 * u[j] / std::sqrt(un2));
            p.gate_vec[(size_t) j]               = (float) gv[j];
            p.mod_vec[(size_t) (kLayer * D + j)] = (float) mv[j];
        }
        p.scale[(size_t) kLayer]         = 1.4f;
        p.bias[(size_t) kLayer]          = -3.0f;
        p.knee[(size_t) kLayer]          = 0.75f;
        p.mod_bias[(size_t) kLayer]      = -0.1f;
        p.has_mod_layer[(size_t) kLayer] = 1;

        // Set gate_bias so token T-1 produces a partial sigmoid g in (0.05, 0.95)
        double gdot_last = 0.0;
        for (int64_t j = 0; j < D; ++j) gdot_last += (double) R[(size_t) ((T - 1) * D + j)] * (double) p.gate_vec[(size_t) j];
        p.gate_bias = (float) (gdot_last - 0.15);

        if (!k::cvec_upload_v5(p, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }

        // Test A: Prefill chunk pos0=0..T-1 with decode_only boundary at T-1 and gate_eval_pos at T-1
        k::cvec_begin_request(/*steer_from_pos*/ (int) (T - 1), /*gate_eval_pos*/ (int) (T - 1));
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr, /*is_prefill*/ true, /*pos0*/ 0);
        ck(cudaDeviceSynchronize(), "v6 prefill gate+knee+mod+decode_only");
        const auto got = down(dR, R.size());

        // Tokens 0..T-2 MUST be bitwise unchanged!
        const bool prefill_untouched = (std::memcmp(got.data(), R.data(), (size_t) ((T - 1) * D) * 4) == 0);
        check(prefill_untouched, "v5 decode_only leaves 0..T-2 bitwise stock in prefill");

        // Token T-1 MUST match exact double-precision host reference (gate-before-steer + knee + mod + PN)
        const double g_ref = 1.0 / (1.0 + std::exp(-3.0 * (gdot_last - (double) p.gate_bias)));
        const float* h = R.data() + (T - 1) * D;
        const float* g_out = got.data() + (T - 1) * D;
        double mdot = 0.0, wdot = 0.0, nb2 = 0.0;
        for (int64_t j = 0; j < D; ++j) {
            mdot += (double) h[j] * (double) p.mod_vec[(size_t) (kLayer * D + j)];
            wdot += (double) h[j] * (double) p.probe[(size_t) (kLayer * D + j)];
            nb2  += (double) h[j] * (double) h[j];
        }
        const double m_ref = 1.0 / (1.0 + std::exp(-2.0 * (mdot - (double) p.mod_bias[(size_t) kLayer])));
        double c_ref = std::fmax(0.0, wdot - (double) p.bias[(size_t) kLayer]);
        if (c_ref > 0.0) c_ref = c_ref * (c_ref / (c_ref + (double) p.knee[(size_t) kLayer]));
        const double eff = c_ref * (double) p.scale[(size_t) kLayer] * g_ref * m_ref;
        std::vector<double> ref(D);
        double r2 = 0.0;
        for (int64_t j = 0; j < D; ++j) {
            ref[j] = (double) h[j] - eff * (double) p.dir[(size_t) (kLayer * D + j)];
            r2 += ref[j] * ref[j];
        }
        const double sc = std::sqrt(nb2 / r2);
        double worst = 0.0;
        for (int64_t j = 0; j < D; ++j) worst = std::fmax(worst, std::fabs((double) g_out[j] - ref[j] * sc));
        std::printf("    v6 g=%.4f, m=%.4f, max |err| %.3g\n", g_ref, m_ref, worst);
        check(g_ref > 0.05 && g_ref < 0.95 && eff > 0.0, "v6 partial gate + knee + mod active on T-1");
        check(worst < 1e-3, "v6 gate+knee+mod+oblique+PN matches host reference");

        // Test B: Gate < gate_floor snaps to 0.0 -> bitwise stock output on ALL tokens!
        p.gate_bias = (float) (gdot_last + 20.0);
        if (!k::cvec_upload_v5(p, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        k::cvec_begin_request(0, (int) (T - 1));
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr, /*is_prefill*/ true, /*pos0*/ 0);
        ck(cudaDeviceSynchronize(), "v6 gate floor bypass");
        check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0,
              "v6 gate < gate_floor snaps to 0.0 (bitwise stock)");
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
