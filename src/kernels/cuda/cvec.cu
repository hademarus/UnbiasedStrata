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
    float* dir   = nullptr;
    float* probe = nullptr;
    float* s     = nullptr;
    float* bias  = nullptr;
    float* tau   = nullptr;
    CvecConfig* cfg = nullptr;
    size_t vec_elems   = 0; // n_layers * max_rank * width_stride
    size_t scalar_elems = 0; // n_layers * max_rank
};
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_probe_host, g_s_host, g_bias_host, g_tau_host;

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
        cudaFree(g_dev[d].cfg);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
}

bool upload_to_device(int dev, std::string& err) {
    DevTables& t = g_dev[dev];
    const size_t vec_elems = g_dir_host.size();
    const size_t scalar_elems = g_s_host.size();
    if (t.dir == nullptr) {
        if (cudaMalloc(&t.dir, vec_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.probe, vec_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.s, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.bias, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.tau, scalar_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.cfg, sizeof(CvecConfig)) != cudaSuccess) {
            err = "control vector: device allocation failed";
            if (t.dir) cudaFree(t.dir);
            if (t.probe) cudaFree(t.probe);
            if (t.s) cudaFree(t.s);
            if (t.bias) cudaFree(t.bias);
            if (t.tau) cudaFree(t.tau);
            if (t.cfg) cudaFree(t.cfg);
            t = DevTables{};
            return false;
        }
        t.vec_elems = vec_elems;
        t.scalar_elems = scalar_elems;
    } else if (t.vec_elems != vec_elems || t.scalar_elems != scalar_elems) {
        err = "control vector: reserved buffer size mismatch";
        return false;
    }
    if (cudaMemcpy(t.dir, g_dir_host.data(), vec_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.probe, g_probe_host.data(), vec_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.bias, g_bias_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.tau, g_tau_host.data(), scalar_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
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

__device__ __forceinline__ float apply_clamp(float c, float tau_v, int clamp_mode) {
    return clamp_mode == kCvecClampRelu ? fmaxf(0.0f, c - tau_v) : c;
}

// One block of 256 threads per token t = blockIdx.y.
// Fixed grid(1, T) keeps CUDA graph geometry constant across runtime hot-swaps of
// stream_convention (single/mean/per_stream/concat), clamp (none/relu), oblique probes, and rank.
__global__ void cvec_v5_kernel(float* __restrict__ R,
                               const float* __restrict__ dir,
                               const float* __restrict__ probe,
                               const float* __restrict__ s_tbl,
                               const float* __restrict__ bias_tbl,
                               const float* __restrict__ tau_tbl,
                               const CvecConfig* __restrict__ cfg,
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
                               int is_prefill) {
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

    // Step 2: uniform bypass & apply_scope check.
    const int on = cfg->on;
    const int rank = cfg->rank;
    if (on == 0 || rank <= 0) return;
    if (cfg->apply_scope == kCvecScopeDecodeOnly && is_prefill != 0) return;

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

    __shared__ float smem[THREADS / 32];
    __shared__ double smem_d[THREADS / 32];
    const int mode = cfg->mode;
    const int clamp_mode = cfg->clamp;
    const int sconv = cfg->stream_conv;
    const int preserve_norm = cfg->preserve_norm;
    const float* b_row = bias_tbl + row_base;
    const float* tau_row = tau_tbl + row_base;
    const int D = hc * n;

    if (mode == 1) {
        // Additive control vector: h <- h + sum_j s_j * dir_j
        if (sconv == kCvecStreamConcat) {
            for (int idx = threadIdx.x; idx < D; idx += THREADS) {
                float acc = r[idx];
                for (int j = 0; j < rank; ++j) {
                    const float sj = s_row[j];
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
                    const float sj = s_row[j];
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

    // Projective mode (GLP v1-v5): h <- h - sum_j s_j * phi(w_j . h - b_j) * v_j
    float coef[kCvecMaxRank];

    if (sconv == kCvecStreamConcat) {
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
            const float cj = apply_clamp(dot - b_row[j], tau_row[j], clamp_mode) * sj;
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
            const float cj = apply_clamp(dot - b_row[j], tau_row[j], clamp_mode) * sj;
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
            const float cj = apply_clamp(dot - b_row[j], tau_row[j], clamp_mode) * sj;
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
    g_on_host = false;
    g_cfg_host = CvecConfig{};

    if (!upload_to_device(cur_device(), err)) return false;

    g_cvec = Cvec{};
    refresh_public_view();
    g_cvec.mode           = 0;
    g_cvec.clamp          = kCvecClampNone;
    g_cvec.stream_conv    = kCvecStreamPerStream;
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

    const bool has_probe = !p.probe.empty();
    const bool has_bias  = !p.bias.empty();
    const bool has_tau   = !p.tau.empty();

    for (int64_t l = 0; l < p.n_layers; ++l) {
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

    g_on_host = true;
    g_cfg_host.on            = 1;
    g_cfg_host.mode          = p.mode;
    g_cfg_host.clamp         = p.clamp;
    g_cfg_host.stream_conv   = p.stream_conv;
    g_cfg_host.rank          = p.rank;
    g_cfg_host.preserve_norm = p.preserve_norm;
    g_cfg_host.apply_scope   = p.apply_scope;

    if (!sync_all_allocated_devices(err)) return false;

    refresh_public_view();
    g_cvec.mode          = p.mode;
    g_cvec.clamp         = p.clamp;
    g_cvec.stream_conv   = p.stream_conv;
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
    if (!in_place) {
        g_cvec.first = p.first;
        g_cvec.last  = p.last;
        g_cvec.steered.assign((size_t) p.n_layers, false);
        for (int64_t l = 0; l < p.n_layers; ++l) {
            bool any = false;
            for (int j = 0; j < p.rank; ++j) {
                if (p.scale[(size_t) (l * p.rank + j)] != 0.0f) any = true;
            }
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
    g_on_host = false;
    g_cfg_host.on            = 0;
    g_cfg_host.rank          = 0;
    g_cfg_host.preserve_norm = 0;
    g_cfg_host.apply_scope   = kCvecScopeAll;
    g_cvec.rank              = 0;
    g_cvec.preserve_norm     = 0;
    g_cvec.apply_scope       = kCvecScopeAll;
    g_cvec.has_probe         = false;
    g_cvec.has_bias          = false;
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
                int64_t inj_ld, bool write, void* stream, bool is_prefill) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr || t.cfg == nullptr) {
        throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    }
    const dim3 grid(1u, (unsigned) T);
    cvec_v5_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        R, t.dir, t.probe, t.s, t.bias, t.tau, t.cfg, layer, g_cvec.max_rank, (int) g_cvec.width_stride,
        (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld, inj, inj_ld, write ? 1 : 0, is_prefill ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) {
        throw std::runtime_error("cvec_apply: launch failed");
    }
}

}  // namespace strata::kernels
