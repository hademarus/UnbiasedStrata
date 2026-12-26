// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;

Cvec g_cvec;
bool g_on_host = false;
CvecConfig g_cfg_host{};

constexpr int kDevices = 64;
struct DevTables {
    float* dir      = nullptr;
    float* probe    = nullptr;
    float* s        = nullptr;
    float* bias     = nullptr;
    float* tau      = nullptr;
    float* knee     = nullptr; // [n_layers]
    float* gate_vec = nullptr; // [width_stride]
    float* mod_vec  = nullptr; // [n_layers * width_stride]
    float* mod_bias = nullptr; // [n_layers]
    int*   has_mod  = nullptr; // [n_layers]
    CvecConfig* cfg = nullptr;
    size_t vec_elems    = 0; // n_layers * max_rank * width_stride
    size_t scalar_elems = 0; // n_layers * max_rank
    size_t layer_elems  = 0; // n_layers
    size_t width_elems  = 0; // width_stride
};
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_probe_host, g_s_host, g_bias_host, g_tau_host;
std::vector<float> g_knee_host, g_gate_vec_host, g_mod_vec_host, g_mod_bias_host;
std::vector<int>   g_has_mod_host;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_all_devices() {
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].probe);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].bias);
        cudaFree(g_dev[d].tau);
        cudaFree(g_dev[d].knee);
        cudaFree(g_dev[d].gate_vec);
        cudaFree(g_dev[d].mod_vec);
        cudaFree(g_dev[d].mod_bias);
        cudaFree(g_dev[d].has_mod);
        cudaFree(g_dev[d].cfg);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
}

bool upload_to_device(int dev, std::string& err) {
    DevTables& t = g_dev[dev];
    const size_t vec_elems    = g_dir_host.size();
    const size_t scalar_elems = g_s_host.size();
    const size_t layer_elems  = g_knee_host.size();
    const size_t width_elems  = g_gate_vec_host.size();
    if (t.dir == nullptr) {
        if (cudaMalloc(&t.dir, vec_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.probe, vec_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.s, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.bias, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.tau, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.knee, layer_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.gate_vec, width_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.mod_vec, layer_elems * width_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.mod_bias, layer_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.has_mod, layer_elems * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&t.cfg, sizeof(CvecConfig)) != cudaSuccess) {
            err = "control vector: device allocation failed";
            if (t.dir) cudaFree(t.dir);
            if (t.probe) cudaFree(t.probe);
            if (t.s) cudaFree(t.s);
            if (t.bias) cudaFree(t.bias);
            if (t.tau) cudaFree(t.tau);
            if (t.knee) cudaFree(t.knee);
            if (t.gate_vec) cudaFree(t.gate_vec);
            if (t.mod_vec) cudaFree(t.mod_vec);
            if (t.mod_bias) cudaFree(t.mod_bias);
            if (t.has_mod) cudaFree(t.has_mod);
            if (t.cfg) cudaFree(t.cfg);
            t = DevTables{};
            return false;
        }
        t.vec_elems    = vec_elems;
        t.scalar_elems = scalar_elems;
        t.layer_elems  = layer_elems;
        t.width_elems  = width_elems;
    } else if (t.vec_elems != vec_elems || t.scalar_elems != scalar_elems ||
               t.layer_elems != layer_elems || t.width_elems != width_elems) {
        err = "control vector: reserved buffer size mismatch";
        return false;
    }
    if (cudaMemcpy(t.dir, g_dir_host.data(), vec_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.probe, g_probe_host.data(), vec_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.bias, g_bias_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.tau, g_tau_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.knee, g_knee_host.data(), layer_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.gate_vec, g_gate_vec_host.data(), width_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.mod_vec, g_mod_vec_host.data(), layer_elems * width_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.mod_bias, g_mod_bias_host.data(), layer_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.has_mod, g_has_mod_host.data(), layer_elems * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.cfg, &g_cfg_host, sizeof(CvecConfig), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: host-to-device copy failed";
        return false;
    }
    return true;
}

bool sync_all_allocated_devices(std::string& err) {
    int prev = 0;
    cudaGetDevice(&prev);
    bool any = false;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        any = true;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        if (!upload_to_device(d, err)) {
            cudaSetDevice(prev);
            return false;
        }
    }
    if (!any) {
        cudaSetDevice(prev);
        if (!upload_to_device(cur_device(), err)) return false;
    } else {
        cudaSetDevice(prev);
    }
    return true;
}

// Match fused_gr.cu's exact sigmoid so pending FFN writes are bit-identical when off.
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < (THREADS / 32) ? smem[threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) smem[0] = p;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* smem) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_xor_sync(0xffffffffu, val, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        double p = threadIdx.x < (THREADS / 32) ? smem[threadIdx.x] : 0.0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) smem[0] = p;
    }
    __syncthreads();
    const double out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float apply_clamp_knee(float c, float tau_v, float knee_v, int clamp_mode) {
    if (clamp_mode != kCvecClampRelu) return c;
    float out = fmaxf(0.0f, c - tau_v);
    if (knee_v > 0.0f && out > 0.0f) {
        out = out * (out / (out + knee_v));
    }
    return out;
}

__device__ __forceinline__ float eval_mod_scale(float mdot, float mod_bias, float mod_beta) {
    const float s = mdot - mod_bias;
    if (mod_beta == 0.0f) return s > 0.0f ? 1.0f : 0.0f;
    const float z = fminf(60.0f, fmaxf(-60.0f, mod_beta * s));
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float eval_gate_scalar(const float* r,
                                                  const float* gate_vec,
                                                  const CvecConfig* cfg,
                                                  int n,
                                                  int hc,
                                                  float* smem) {
    const int sconv = cfg->stream_conv;
    const int D = hc * n;
    float partial = 0.0f;
    if (sconv == kCvecStreamConcat) {
        for (int idx = threadIdx.x; idx < D; idx += THREADS) {
            partial = fmaf(r[idx], gate_vec[idx], partial);
        }
    } else if (sconv == kCvecStreamSingle || hc <= 1) {
        for (int d = threadIdx.x; d < n; d += THREADS) {
            partial = fmaf(r[d], gate_vec[d], partial);
        }
    } else {
        const float inv_hc = 1.0f / (float) hc;
        for (int d = threadIdx.x; d < n; d += THREADS) {
            float mv = 0.0f;
            for (int c = 0; c < hc; ++c) mv += r[(int64_t) c * n + d];
            partial = fmaf(mv * inv_hc, gate_vec[d], partial);
        }
    }
    const float dot = block_reduce_sum(partial, smem);
    const float score = dot - cfg->gate_bias;
    float g = 0.0f;
    if (cfg->gate_beta == 0.0f) {
        g = score > 0.0f ? 1.0f : 0.0f;
    } else {
        const float z = fminf(60.0f, fmaxf(-60.0f, cfg->gate_beta * score));
        g = 1.0f / (1.0f + expf(-z));
    }
    if (g < cfg->gate_floor) return 0.0f;
    if (g > cfg->gate_ceil) return 1.0f;
    return g;
}

// Single-block prefill gate evaluator launched strictly BEFORE cvec_v5_kernel on gate_layer.
__global__ void cvec_eval_gate_kernel(const float* __restrict__ R,
                                      const float* __restrict__ gate_vec,
                                      CvecConfig* __restrict__ cfg,
                                      int n,
                                      int hc,
                                      int64_t r_ld,
                                      int64_t local_row) {
    if (cfg->on == 0 || cfg->has_gate == 0 || cfg->gate_latched != 0) return;
    __shared__ float smem[THREADS / 32];
    const float* r = R + local_row * r_ld;
    const float g = eval_gate_scalar(r, gate_vec, cfg, n, hc, smem);
    if (threadIdx.x == 0) {
        cfg->gate_scale   = g;
        cfg->gate_latched = 1;
    }
}

// One block of 256 threads per token t = blockIdx.y.
// Fixed grid(1, T) keeps CUDA graph geometry constant across runtime hot-swaps of
// stream_convention (single/mean/per_stream/concat), clamp (none/relu), oblique probes,
// GLP v5 decode_only/preserve_norm, and GLP v6 response_knee/gate/mod.
__global__ void cvec_v5_kernel(float* __restrict__ R,
                               const float* __restrict__ dir,
                               const float* __restrict__ probe,
                               const float* __restrict__ s_tbl,
                               const float* __restrict__ bias_tbl,
                               const float* __restrict__ tau_tbl,
                               const float* __restrict__ knee_tbl,
                               const float* __restrict__ gate_vec,
                               const float* __restrict__ mod_vec_tbl,
                               const float* __restrict__ mod_bias_tbl,
                               const int*   __restrict__ has_mod_tbl,
                               CvecConfig*  __restrict__ cfg,
                               int64_t layer,
                               int max_rank,
                               int width_stride,
                               int n,
                               int hc,
                               int64_t r_ld,
                               const float* __restrict__ bo,
                               int64_t bo_ld,
                               const float* __restrict__ inj,
                               int64_t inj_ld,
                               int write,
                               int is_prefill,
                               int64_t pos0,
                               int target_site) {
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld;

    // Step 1: apply folded FFN write in-place (exact fused_gr arithmetic).
    if (write) {
        const float* b = bo + t * bo_ld;
        const float* ij = inj + t * inj_ld;
        const float inv_hc = 1.0f / (float) hc;
        for (int c = 0; c < hc; ++c) {
            const float w = 2.0f * sigmoidf_(ij[c] * inv_hc);
            float* rc = r + (int64_t) c * n;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                rc[d] = fmaf(b[d], w, rc[d]);
            }
        }
    }

    // Step 2: uniform bypass, decode-time gate latch, hook-site check, and apply_scope check.
    const int on = cfg->on;
    const int rank = cfg->rank;
    if (on == 0 || rank <= 0) return;

    __shared__ float smem[THREADS / 32];
    __shared__ double smem_d[THREADS / 32];

    // Single-token decode (CUDA-graph-safe): evaluate prompt-latched gate on residual stream BEFORE steering gate_layer.
    if (target_site == kCvecSiteResidual && gridDim.y == 1 && cfg->has_gate != 0 &&
        cfg->gate_latched == 0 && (int) layer == cfg->gate_layer) {
        if (write) __syncthreads();
        const float g_eval = eval_gate_scalar(r, gate_vec, cfg, n, hc, smem);
        if (threadIdx.x == 0) {
            cfg->gate_scale   = g_eval;
            cfg->gate_latched = 1;
        }
        __syncthreads();
    }

    if (cfg->hook_site != target_site) return;

    const float gate_scale = cfg->has_gate != 0 ? cfg->gate_scale : 1.0f;
    if (gate_scale == 0.0f) return;

    if (cfg->apply_scope == kCvecScopeDecodeOnly && is_prefill != 0) {
        if (pos0 < 0 || (pos0 + t) < (int64_t) cfg->steer_from_pos) return;
    }

    const int64_t row_base = layer * max_rank;
    const float* s_row = s_tbl + row_base;
    bool any_active = false;
    for (int j = 0; j < rank; ++j) {
        if (s_row[j] != 0.0f) {
            any_active = true;
            break;
        }
    }
    if (!any_active) return;

    if (write) __syncthreads();

    const int mode = cfg->mode;
    const int clamp_mode = cfg->clamp;
    const int sconv = cfg->stream_conv;
    const int preserve_norm = cfg->preserve_norm;
    const float* b_row = bias_tbl + row_base;
    const float* tau_row = tau_tbl + row_base;
    const float knee_v = knee_tbl[layer];
    const bool layer_has_mod = has_mod_tbl[layer] != 0;
    const float* mod_vec = layer_has_mod ? (mod_vec_tbl + layer * (int64_t) width_stride) : nullptr;
    const float mod_bias = layer_has_mod ? mod_bias_tbl[layer] : 0.0f;
    const float mod_beta = cfg->mod_beta;
    const int D = hc * n;

    if (mode == 1) {
        // Additive control vector: h <- h + gate_scale * sum_j s_j * dir_j
        if (sconv == kCvecStreamConcat) {
            for (int idx = threadIdx.x; idx < D; idx += THREADS) {
                float acc = r[idx];
                for (int j = 0; j < rank; ++j) {
                    const float sj = s_row[j] * gate_scale;
                    if (sj != 0.0f) {
                        acc = fmaf(sj, dir[(row_base + j) * (int64_t) width_stride + idx], acc);
                    }
                }
                r[idx] = acc;
            }
        } else {
            const int c_end = (sconv == kCvecStreamSingle) ? 1 : hc;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                float delta = 0.0f;
                for (int j = 0; j < rank; ++j) {
                    const float sj = s_row[j] * gate_scale;
                    if (sj != 0.0f) {
                        delta = fmaf(sj, dir[(row_base + j) * (int64_t) width_stride + d], delta);
                    }
                }
                for (int c = 0; c < c_end; ++c) {
                    r[(int64_t) c * n + d] += delta;
                }
            }
        }
        return;
    }

    // Projective mode (GLP v1-v6): h <- h - gate * m(h) * sum_j s_j * knee(phi(w_j . h - b_j)) * v_j
    float coef[kCvecMaxRank];

    if (sconv == kCvecStreamConcat) {
        float row_scale = gate_scale;
        if (mod_vec != nullptr) {
            float mp = 0.0f;
            for (int idx = threadIdx.x; idx < D; idx += THREADS) {
                mp = fmaf(r[idx], mod_vec[idx], mp);
            }
            const float mdot = block_reduce_sum(mp, smem);
            row_scale *= eval_mod_scale(mdot, mod_bias, mod_beta);
            if (row_scale == 0.0f) return;
        }
        bool any_fired = false;
        for (int j = 0; j < rank; ++j) {
            const float sj = s_row[j];
            if (sj == 0.0f) {
                coef[j] = 0.0f;
                continue;
            }
            const float* w_j = probe + (row_base + j) * (int64_t) width_stride;
            float dot = 0.0f;
            for (int idx = threadIdx.x; idx < D; idx += THREADS) {
                dot = fmaf(r[idx], w_j[idx], dot);
            }
            dot = block_reduce_sum(dot, smem);
            const float cj = apply_clamp_knee(dot - b_row[j], tau_row[j], knee_v, clamp_mode) * sj * row_scale;
            coef[j] = cj;
            if (cj != 0.0f) any_fired = true;
        }
        if (!any_fired) return;

        double norm_before_sq = 0.0;
        double norm_after_sq = 0.0;
        for (int idx = threadIdx.x; idx < D; idx += THREADS) {
            const float before = r[idx];
            if (preserve_norm) norm_before_sq += (double) before * (double) before;
            float acc = before;
            for (int j = 0; j < rank; ++j) {
                if (coef[j] != 0.0f) {
                    acc = fmaf(-coef[j], dir[(row_base + j) * (int64_t) width_stride + idx], acc);
                }
            }
            r[idx] = acc;
            if (preserve_norm) norm_after_sq += (double) acc * (double) acc;
        }
        if (preserve_norm) {
            norm_before_sq = block_reduce_sum_f64(norm_before_sq, smem_d);
            norm_after_sq = block_reduce_sum_f64(norm_after_sq, smem_d);
            if (norm_before_sq > 1e-12 && norm_after_sq > 1e-12) {
                const float scale = (float) sqrt(norm_before_sq / norm_after_sq);
                if (isfinite(scale) && scale > 0.0f) {
                    for (int idx = threadIdx.x; idx < D; idx += THREADS) {
                        r[idx] *= scale;
                    }
                }
            }
        }
        return;
    }

    if (sconv == kCvecStreamMean) {
        const float inv_hc = 1.0f / (float) hc;
        float row_scale = gate_scale;
        if (mod_vec != nullptr) {
            float mp = 0.0f;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                float mean_v = 0.0f;
                for (int c = 0; c < hc; ++c) mean_v += r[(int64_t) c * n + d];
                mp = fmaf(mean_v * inv_hc, mod_vec[d], mp);
            }
            const float mdot = block_reduce_sum(mp, smem);
            row_scale *= eval_mod_scale(mdot, mod_bias, mod_beta);
            if (row_scale == 0.0f) return;
        }
        bool any_fired = false;
        for (int j = 0; j < rank; ++j) {
            const float sj = s_row[j];
            if (sj == 0.0f) {
                coef[j] = 0.0f;
                continue;
            }
            const float* w_j = probe + (row_base + j) * (int64_t) width_stride;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                float mean_v = 0.0f;
                for (int c = 0; c < hc; ++c) {
                    mean_v += r[(int64_t) c * n + d];
                }
                dot = fmaf(mean_v * inv_hc, w_j[d], dot);
            }
            dot = block_reduce_sum(dot, smem);
            const float cj = apply_clamp_knee(dot - b_row[j], tau_row[j], knee_v, clamp_mode) * sj * row_scale;
            coef[j] = cj;
            if (cj != 0.0f) any_fired = true;
        }
        if (!any_fired) return;

        if (!preserve_norm) {
            for (int d = threadIdx.x; d < n; d += THREADS) {
                float delta = 0.0f;
                for (int j = 0; j < rank; ++j) {
                    if (coef[j] != 0.0f) {
                        delta = fmaf(coef[j], dir[(row_base + j) * (int64_t) width_stride + d], delta);
                    }
                }
                if (delta != 0.0f) {
                    for (int c = 0; c < hc; ++c) {
                        r[(int64_t) c * n + d] -= delta;
                    }
                }
            }
        } else {
            for (int c = 0; c < hc; ++c) {
                float* rc = r + (int64_t) c * n;
                double nb = 0.0;
                double na = 0.0;
                for (int d = threadIdx.x; d < n; d += THREADS) {
                    const float before = rc[d];
                    nb += (double) before * (double) before;
                    float delta = 0.0f;
                    for (int j = 0; j < rank; ++j) {
                        if (coef[j] != 0.0f) {
                            delta = fmaf(coef[j], dir[(row_base + j) * (int64_t) width_stride + d], delta);
                        }
                    }
                    const float after = before - delta;
                    rc[d] = after;
                    na += (double) after * (double) after;
                }
                const double nb_sq = block_reduce_sum_f64(nb, smem_d);
                const double na_sq = block_reduce_sum_f64(na, smem_d);
                if (nb_sq > 1e-12 && na_sq > 1e-12) {
                    const float scale = (float) sqrt(nb_sq / na_sq);
                    if (isfinite(scale) && scale > 0.0f) {
                        for (int d = threadIdx.x; d < n; d += THREADS) {
                            rc[d] *= scale;
                        }
                    }
                }
            }
        }
        return;
    }

    // kCvecStreamPerStream (all streams independently) or kCvecStreamSingle (stream 0 only).
    const int c_end = (sconv == kCvecStreamSingle) ? 1 : hc;
    for (int c = 0; c < c_end; ++c) {
        float* rc = r + (int64_t) c * n;
        float row_scale = gate_scale;
        if (mod_vec != nullptr) {
            float mp = 0.0f;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                mp = fmaf(rc[d], mod_vec[d], mp);
            }
            const float mdot = block_reduce_sum(mp, smem);
            row_scale *= eval_mod_scale(mdot, mod_bias, mod_beta);
            if (row_scale == 0.0f) continue;
        }
        bool any_fired = false;
        for (int j = 0; j < rank; ++j) {
            const float sj = s_row[j];
            if (sj == 0.0f) {
                coef[j] = 0.0f;
                continue;
            }
            const float* w_j = probe + (row_base + j) * (int64_t) width_stride;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                dot = fmaf(rc[d], w_j[d], dot);
            }
            dot = block_reduce_sum(dot, smem);
            const float cj = apply_clamp_knee(dot - b_row[j], tau_row[j], knee_v, clamp_mode) * sj * row_scale;
            coef[j] = cj;
            if (cj != 0.0f) any_fired = true;
        }
        if (!any_fired) continue;

        double norm_before_sq = 0.0;
        double norm_after_sq = 0.0;
        for (int d = threadIdx.x; d < n; d += THREADS) {
            const float before = rc[d];
            if (preserve_norm) norm_before_sq += (double) before * (double) before;
            float acc = before;
            for (int j = 0; j < rank; ++j) {
                if (coef[j] != 0.0f) {
                    acc = fmaf(-coef[j], dir[(row_base + j) * (int64_t) width_stride + d], acc);
                }
            }
            rc[d] = acc;
            if (preserve_norm) norm_after_sq += (double) acc * (double) acc;
        }
        if (preserve_norm) {
            norm_before_sq = block_reduce_sum_f64(norm_before_sq, smem_d);
            norm_after_sq = block_reduce_sum_f64(norm_after_sq, smem_d);
            if (norm_before_sq > 1e-12 && norm_after_sq > 1e-12) {
                const float scale = (float) sqrt(norm_before_sq / norm_after_sq);
                if (isfinite(scale) && scale > 0.0f) {
                    for (int d = threadIdx.x; d < n; d += THREADS) {
                        rc[d] *= scale;
                    }
                }
            }
        }
    }
}

void refresh_public_view() {
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir   = t.dir;
    g_cvec.probe = t.probe;
    g_cvec.s     = t.s;
    g_cvec.bias  = t.bias;
    g_cvec.tau   = t.tau;
    g_cvec.on    = t.cfg ? &t.cfg->on : nullptr;
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_reserve_serve(int64_t n_layers, int64_t n_embd, int64_t hc, int max_rank, std::string& err) {
    if (n_layers < 2 || n_embd < 1 || hc < 1 || max_rank < 1 || max_rank > kCvecMaxRank) {
        err = "control vector reserve: invalid geometry or max_rank";
        return false;
    }
    free_all_devices();
    const int64_t width_stride = hc * n_embd;
    const size_t scalar_elems = (size_t) n_layers * (size_t) max_rank;
    const size_t vec_elems = scalar_elems * (size_t) width_stride;
    g_dir_host.assign(vec_elems, 0.0f);
    g_probe_host.assign(vec_elems, 0.0f);
    g_s_host.assign(scalar_elems, 0.0f);
    g_bias_host.assign(scalar_elems, 0.0f);
    g_tau_host.assign(scalar_elems, 0.0f);
    g_knee_host.assign((size_t) n_layers, 0.0f);
    g_gate_vec_host.assign((size_t) width_stride, 0.0f);
    g_mod_vec_host.assign((size_t) n_layers * (size_t) width_stride, 0.0f);
    g_mod_bias_host.assign((size_t) n_layers, 0.0f);
    g_has_mod_host.assign((size_t) n_layers, 0);
    g_on_host = false;
    g_cfg_host = CvecConfig{};

    if (!upload_to_device(cur_device(), err)) return false;

    g_cvec = Cvec{};
    refresh_public_view();
    g_cvec.mode           = 0;
    g_cvec.clamp          = kCvecClampNone;
    g_cvec.stream_conv    = kCvecStreamPerStream;
    g_cvec.hook_site      = kCvecSiteResidual;
    g_cvec.rank           = 0;
    g_cvec.max_rank       = max_rank;
    g_cvec.first          = 1;
    g_cvec.last           = (int) n_layers - 1;
    g_cvec.n_layers       = n_layers;
    g_cvec.n_embd         = n_embd;
    g_cvec.hc             = hc;
    g_cvec.width_stride   = width_stride;
    g_cvec.serve_reserved = true;
    g_cvec.has_probe      = false;
    g_cvec.has_bias       = false;
    g_cvec.has_knee       = false;
    g_cvec.has_gate       = false;
    g_cvec.gate_layer     = -1;
    g_cvec.has_mod        = false;
    g_cvec.steered.assign((size_t) n_layers, true);
    g_cvec.steered[0] = false;
    return true;
}

bool cvec_upload_v5(const CvecV5Payload& p, std::string& err) {
    if (p.n_layers < 1 || p.n_embd < 1 || p.hc < 1 || p.rank < 1 || p.rank > kCvecMaxRank) {
        err = "control vector: invalid geometry or rank (max " + std::to_string(kCvecMaxRank) + ")";
        return false;
    }
    const int64_t width = (p.stream_conv == kCvecStreamConcat) ? (p.hc * p.n_embd) : p.n_embd;
    const size_t expected_scalars = (size_t) p.n_layers * (size_t) p.rank;
    const size_t expected_vecs = expected_scalars * (size_t) width;
    if (p.dir.size() != expected_vecs || p.scale.size() != expected_scalars) {
        err = "control vector: bad dir/scale buffer sizes";
        return false;
    }
    if (!p.probe.empty() && p.probe.size() != expected_vecs) {
        err = "control vector: bad probe buffer size";
        return false;
    }
    if (!p.bias.empty() && p.bias.size() != expected_scalars) {
        err = "control vector: bad bias buffer size";
        return false;
    }
    if (!p.tau.empty() && p.tau.size() != expected_scalars) {
        err = "control vector: bad tau buffer size";
        return false;
    }

    const bool in_place = g_cvec.serve_reserved;
    int max_rank = p.rank;
    int64_t width_stride = width;
    if (in_place) {
        if (p.n_layers != g_cvec.n_layers || p.n_embd != g_cvec.n_embd || p.hc != g_cvec.hc) {
            err = "control vector: model geometry mismatch with reserved serve buffers";
            return false;
        }
        if (p.rank > g_cvec.max_rank) {
            err = "control vector: rank " + std::to_string(p.rank) + " exceeds serve max_rank " +
                  std::to_string(g_cvec.max_rank);
            return false;
        }
        max_rank = g_cvec.max_rank;
        width_stride = g_cvec.width_stride;
    } else {
        free_all_devices();
    }

    const size_t scalar_elems = (size_t) p.n_layers * (size_t) max_rank;
    const size_t vec_elems = scalar_elems * (size_t) width_stride;
    g_dir_host.assign(vec_elems, 0.0f);
    g_probe_host.assign(vec_elems, 0.0f);
    g_s_host.assign(scalar_elems, 0.0f);
    g_bias_host.assign(scalar_elems, 0.0f);
    g_tau_host.assign(scalar_elems, 0.0f);
    g_knee_host.assign((size_t) p.n_layers, 0.0f);
    g_gate_vec_host.assign((size_t) width_stride, 0.0f);
    g_mod_vec_host.assign((size_t) p.n_layers * (size_t) width_stride, 0.0f);
    g_mod_bias_host.assign((size_t) p.n_layers, 0.0f);
    g_has_mod_host.assign((size_t) p.n_layers, 0);

    const bool has_probe = !p.probe.empty();
    const bool has_bias  = !p.bias.empty();
    const bool has_tau   = !p.tau.empty();
    const bool has_knee  = !p.knee.empty();
    const bool has_gate  = (p.has_gate != 0 && p.gate_layer >= 0 && p.gate_vec.size() == (size_t) width);
    const bool has_mod   = (!p.mod_vec.empty() && p.mod_vec.size() == (size_t) p.n_layers * (size_t) width);

    for (int64_t l = 0; l < p.n_layers; ++l) {
        if (has_knee && (size_t) l < p.knee.size()) g_knee_host[(size_t) l] = p.knee[(size_t) l];
        if (has_mod && (size_t) l < p.has_mod_layer.size() && p.has_mod_layer[(size_t) l] != 0) {
            g_has_mod_host[(size_t) l] = 1;
            if ((size_t) l < p.mod_bias.size()) g_mod_bias_host[(size_t) l] = p.mod_bias[(size_t) l];
            std::memcpy(g_mod_vec_host.data() + (size_t) l * (size_t) width_stride,
                        p.mod_vec.data() + (size_t) l * (size_t) width,
                        (size_t) width * sizeof(float));
        }
        for (int j = 0; j < p.rank; ++j) {
            const size_t src_s = (size_t) (l * p.rank + j);
            const size_t dst_s = (size_t) (l * max_rank + j);
            g_s_host[dst_s] = p.scale[src_s];
            if (has_bias) g_bias_host[dst_s] = p.bias[src_s];
            if (has_tau)  g_tau_host[dst_s]  = p.tau[src_s];
            const float* d_src = p.dir.data() + src_s * (size_t) width;
            const float* p_src = has_probe ? (p.probe.data() + src_s * (size_t) width) : d_src;
            float* d_dst = g_dir_host.data() + dst_s * (size_t) width_stride;
            float* p_dst = g_probe_host.data() + dst_s * (size_t) width_stride;
            std::memcpy(d_dst, d_src, (size_t) width * sizeof(float));
            std::memcpy(p_dst, p_src, (size_t) width * sizeof(float));
        }
    }
    if (has_gate) {
        std::memcpy(g_gate_vec_host.data(), p.gate_vec.data(), (size_t) width * sizeof(float));
    }

    g_on_host = true;
    g_cfg_host.on             = 1;
    g_cfg_host.mode           = p.mode;
    g_cfg_host.clamp          = p.clamp;
    g_cfg_host.stream_conv    = p.stream_conv;
    g_cfg_host.hook_site      = p.hook_site;
    g_cfg_host.rank           = p.rank;
    g_cfg_host.preserve_norm  = p.preserve_norm;
    g_cfg_host.apply_scope    = p.apply_scope;
    g_cfg_host.steer_from_pos = 0;
    g_cfg_host.has_gate       = has_gate ? 1 : 0;
    g_cfg_host.gate_layer     = has_gate ? p.gate_layer : -1;
    g_cfg_host.gate_bias      = p.gate_bias;
    g_cfg_host.gate_beta      = p.gate_beta;
    g_cfg_host.gate_floor     = p.gate_floor;
    g_cfg_host.gate_ceil      = p.gate_ceil;
    g_cfg_host.gate_eval_pos  = -1;
    g_cfg_host.gate_scale     = has_gate ? 0.0f : 1.0f;
    g_cfg_host.gate_latched   = has_gate ? 0 : 1;
    g_cfg_host.mod_beta       = p.mod_beta;

    if (!sync_all_allocated_devices(err)) return false;

    refresh_public_view();
    g_cvec.mode          = p.mode;
    g_cvec.clamp         = p.clamp;
    g_cvec.stream_conv   = p.stream_conv;
    g_cvec.hook_site     = p.hook_site;
    g_cvec.rank          = p.rank;
    g_cvec.max_rank      = max_rank;
    g_cvec.preserve_norm = p.preserve_norm;
    g_cvec.apply_scope   = p.apply_scope;
    g_cvec.n_layers     = p.n_layers;
    g_cvec.n_embd       = p.n_embd;
    g_cvec.hc           = p.hc;
    g_cvec.width_stride = width_stride;
    g_cvec.has_probe    = has_probe;
    g_cvec.has_bias     = has_bias;
    g_cvec.has_knee     = has_knee;
    g_cvec.has_gate     = has_gate;
    g_cvec.gate_layer   = has_gate ? p.gate_layer : -1;
    g_cvec.has_mod      = has_mod;
    if (!in_place) {
        g_cvec.first = p.first;
        g_cvec.last  = p.last;
        g_cvec.steered.assign((size_t) p.n_layers, false);
        for (int64_t l = 0; l < p.n_layers; ++l) {
            bool any = false;
            for (int j = 0; j < p.rank; ++j) {
                if (p.scale[(size_t) (l * p.rank + j)] != 0.0f) any = true;
            }
            if (has_gate && l == p.gate_layer) any = true;
            g_cvec.steered[(size_t) l] = any;
        }
    }
    return true;
}

void cvec_clear() {
    if (!g_cvec.loaded()) return;
    std::fill(g_s_host.begin(), g_s_host.end(), 0.0f);
    std::fill(g_bias_host.begin(), g_bias_host.end(), 0.0f);
    std::fill(g_tau_host.begin(), g_tau_host.end(), 0.0f);
    std::fill(g_knee_host.begin(), g_knee_host.end(), 0.0f);
    std::fill(g_gate_vec_host.begin(), g_gate_vec_host.end(), 0.0f);
    std::fill(g_mod_vec_host.begin(), g_mod_vec_host.end(), 0.0f);
    std::fill(g_mod_bias_host.begin(), g_mod_bias_host.end(), 0.0f);
    std::fill(g_has_mod_host.begin(), g_has_mod_host.end(), 0);
    g_on_host = false;
    g_cfg_host = CvecConfig{};
    g_cvec.rank              = 0;
    g_cvec.hook_site         = kCvecSiteResidual;
    g_cvec.preserve_norm     = 0;
    g_cvec.apply_scope       = kCvecScopeAll;
    g_cvec.has_probe         = false;
    g_cvec.has_bias          = false;
    g_cvec.has_knee          = false;
    g_cvec.has_gate          = false;
    g_cvec.gate_layer        = -1;
    g_cvec.has_mod           = false;
    std::string ignored;
    sync_all_allocated_devices(ignored);
}

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || hc < 1) {
        err = "control vector: unsupported n_embd/hc";
        return false;
    }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) {
        err = "control vector: bad table sizes";
        return false;
    }
    CvecV5Payload p;
    p.n_layers    = (int64_t) s.size();
    p.n_embd      = n_embd;
    p.hc          = hc;
    p.mode        = mode;
    p.clamp       = kCvecClampNone;
    p.stream_conv = kCvecStreamPerStream;
    p.rank        = 1;
    p.first       = first;
    p.last        = last;
    p.dir         = dir;
    p.scale       = s;
    return cvec_upload_v5(p, err);
}

bool cvec_replicate(std::string& err) {
    if (!g_cvec.loaded()) return true;
    const int d = cur_device();
    if (g_dev[d].dir != nullptr) return true;
    return upload_to_device(d, err);
}

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    g_on_host = on;
    g_cfg_host.on = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].cfg == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaMemcpy(g_dev[d].cfg, &g_cfg_host, sizeof(CvecConfig), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host && g_cvec.rank > 0; }

void cvec_begin_request(int steer_from_pos, int gate_eval_pos) {
    if (!g_cvec.loaded()) return;
    g_cfg_host.steer_from_pos = steer_from_pos;
    g_cfg_host.gate_eval_pos  = gate_eval_pos;
    g_cfg_host.gate_scale     = g_cvec.has_gate ? 0.0f : 1.0f;
    g_cfg_host.gate_latched   = g_cvec.has_gate ? 0 : 1;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].cfg == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaMemcpy(g_dev[d].cfg, &g_cfg_host, sizeof(CvecConfig), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
}

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.is_simple_fuseable()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr || t.cfg == nullptr) return false;
    *dir = t.dir;
    *s   = t.s;
    *on  = &t.cfg->on;
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, bool is_prefill, int64_t pos0) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr || t.cfg == nullptr) {
        throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    }
    // Prefill multi-token gate evaluation: evaluate gate.<L_g> on local_row BEFORE cvec_v5_kernel steers any token.
    if (T > 1 && g_cvec.has_gate && (int) layer == g_cvec.gate_layer && !write &&
        pos0 >= 0 && g_cfg_host.gate_eval_pos >= pos0 && g_cfg_host.gate_eval_pos < pos0 + T) {
        const int64_t local_row = (int64_t) g_cfg_host.gate_eval_pos - pos0;
        cvec_eval_gate_kernel<<<1, THREADS, 0, (cudaStream_t) stream>>>(
            R, t.gate_vec, t.cfg, (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, local_row);
        if (cudaPeekAtLastError() != cudaSuccess) {
            throw std::runtime_error("cvec_apply: gate launch failed");
        }
    }
    const dim3 grid(1u, (unsigned) T);
    cvec_v5_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        R, t.dir, t.probe, t.s, t.bias, t.tau, t.knee, t.gate_vec, t.mod_vec, t.mod_bias, t.has_mod,
        t.cfg, layer, g_cvec.max_rank, (int) g_cvec.width_stride, (int) g_cvec.n_embd, (int) g_cvec.hc,
        r_ld, bo, bo_ld, inj, inj_ld, write ? 1 : 0, is_prefill ? 1 : 0, pos0, kCvecSiteResidual);
    if (cudaPeekAtLastError() != cudaSuccess) {
        throw std::runtime_error("cvec_apply: launch failed");
    }
}

void cvec_apply_site(float* bo, int64_t layer, int target_site, int64_t T, int64_t bo_ld, void* stream,
                     bool is_prefill, int64_t pos0) {
    if (!g_cvec.loaded() || T < 1) return;
    if (target_site != kCvecSiteAttnOut && target_site != kCvecSiteFfnOut) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr || t.cfg == nullptr) {
        throw std::runtime_error("cvec_apply_site: the control vector is not on this device (cvec_replicate)");
    }
    const dim3 grid(1u, (unsigned) T);
    cvec_v5_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        bo, t.dir, t.probe, t.s, t.bias, t.tau, t.knee, t.gate_vec, t.mod_vec, t.mod_bias, t.has_mod,
        t.cfg, layer, g_cvec.max_rank, (int) g_cvec.width_stride, (int) g_cvec.n_embd, 1,
        bo_ld, nullptr, 0, nullptr, 0, 0, is_prefill ? 1 : 0, pos0, target_site);
    if (cudaPeekAtLastError() != cudaSuccess) {
        throw std::runtime_error("cvec_apply_site: launch failed");
    }
}

}  // namespace strata::kernels
