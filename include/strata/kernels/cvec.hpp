// include/strata/kernels/cvec.hpp - residual-stream control vectors (llama.cpp + GLP v1-v6).
//
// Applied after layer l's FFN write on the multi-stream residual stack R [T, hc * n_embd]:
//
//   project:  h <- h - g * sum_{j=0}^{rank-1} s_{l,j} * m_l(h) * knee(phi(w_{l,j} . h - b_{l,j})) * v_{l,j}
//   add:      h <- h + g * sum_{j=0}^{rank-1} s_{l,j} * v_{l,j}
//
// where phi(c) = c when clamp == 0 (none), or max(0, c - tau_{l,j}) when clamp == 1 (relu);
// knee(c) = c * (c / (c + k_l)) when k_l > 0; m_l(h) = sigmoid(mod_beta * (mod_l . h - mod_bias_l));
// g in [0, 1] is the optional GLP v6 prompt-latched gate evaluated at gate_layer BEFORE steering;
// w_{l,j} = v_{l,j} when orthogonal (no probe.* tensors), or the biorthogonal read probe w_{l,j}
// when oblique (GLP v4+). Supports all four GLP stream conventions (single, mean, per_stream, concat).
//
// In serve mode (`cvec_reserve_serve`), fixed-capacity device tables are allocated once before CUDA
// graph capture so hot-swapping GLP files (`cvec_upload_v5` / `cvec_clear`) updates device memory in
// place without ever recapturing graphs. When disabled (`on == 0`), the kernel only applies the
// pending residual write using the fused read's exact arithmetic (bit-identical to stock).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

constexpr int kCvecMaxRank = 8;

enum CvecClamp : int {
    kCvecClampNone = 0,
    kCvecClampRelu = 1,
};

enum CvecStreamConv : int {
    kCvecStreamSingle    = 0,
    kCvecStreamMean      = 1,
    kCvecStreamPerStream = 2,
    kCvecStreamConcat    = 3,
};

enum CvecApplyScope : int {
    kCvecScopeAll        = 0,
    kCvecScopeDecodeOnly = 1,
};

enum CvecHookSite : int {
    kCvecSiteResidual = 0, ///< residual_stream_post_layer
    kCvecSiteAttnOut  = 1, ///< attn_out_pre_residual
    kCvecSiteFfnOut   = 2, ///< ffn_out_pre_residual
};

struct CvecConfig {
    int on             = 0;                   ///< 0 = bypass (stock), 1 = active
    int mode           = 0;                   ///< 0 = project, 1 = add
    int clamp          = kCvecClampNone;      ///< 0 = none, 1 = relu
    int stream_conv    = kCvecStreamPerStream;///< 0 = single, 1 = mean, 2 = per_stream, 3 = concat
    int hook_site      = kCvecSiteResidual;   ///< 0 = residual, 1 = attn_out_pre_residual, 2 = ffn_out_pre_residual
    int rank           = 0;                   ///< active rank (1..max_rank)
    int preserve_norm  = 0;                   ///< 0 = off, 1 = restore pre-projection L2 norm
    int apply_scope    = kCvecScopeAll;       ///< 0 = all tokens, 1 = decode_only (pos >= steer_from_pos)
    int steer_from_pos = 0;                   ///< GLP v5: token position boundary for decode_only (T - 1)
    int has_gate       = 0;                   ///< GLP v6: 1 if gate.<gate_layer> is active
    int gate_layer     = -1;                  ///< GLP v6: early layer index for prompt-latched gate
    float gate_bias    = 0.0f;                ///< GLP v6: scalar bias subtracted from gate dot
    float gate_beta    = 4.0f;                ///< GLP v6: sigmoid sharpness (0 = hard step)
    float gate_floor   = 0.05f;               ///< GLP v6: < floor snaps to 0.0 (bitwise stock)
    float gate_ceil    = 0.95f;               ///< GLP v6: > ceil snaps to 1.0
    int gate_eval_pos  = -1;                  ///< GLP v6: prompt position at which to evaluate gate (T - 1)
    float gate_scale   = 1.0f;                ///< GLP v6: latched per-request gate multiplier in [0, 1]
    int gate_latched   = 1;                   ///< GLP v6: 0 until evaluated for the current request
    float mod_beta     = 1.0f;                ///< GLP v6: sigmoid sharpness for per-token mod.<L>
};

struct CvecV5Payload {
    int64_t n_layers  = 0;
    int64_t n_embd    = 0;
    int64_t hc        = 0;
    int mode          = 0;
    int clamp         = kCvecClampNone;
    int stream_conv   = kCvecStreamPerStream;
    int hook_site     = kCvecSiteResidual;
    int rank          = 1;
    int preserve_norm = 0;
    int apply_scope   = kCvecScopeAll;
    int first         = 1;
    int last          = -1;
    // Strided layout:
    //   dir, probe: [n_layers, rank, width] where width = (stream_conv == concat ? hc * n_embd : n_embd)
    //   scale, bias, tau: [n_layers, rank]
    std::vector<float> dir;
    std::vector<float> probe;
    std::vector<float> scale;
    std::vector<float> bias;
    std::vector<float> tau;
    // GLP v6 fields:
    std::vector<float> knee;          ///< [n_layers] smooth rational knee (>= 0)
    int has_gate      = 0;
    int gate_layer    = -1;
    std::vector<float> gate_vec;      ///< [width]
    float gate_bias   = 0.0f;
    float gate_beta   = 4.0f;
    float gate_floor  = 0.05f;
    float gate_ceil   = 0.95f;
    std::vector<float> mod_vec;       ///< [n_layers, width] when any mod.<L> present
    std::vector<float> mod_bias;      ///< [n_layers]
    std::vector<int> has_mod_layer;   ///< [n_layers] 0 or 1
    float mod_beta    = 1.0f;
};

struct Cvec {
    const float* dir   = nullptr; ///< device, n_layers * max_rank * width_stride
    const float* probe = nullptr; ///< device, n_layers * max_rank * width_stride
    const float* s     = nullptr; ///< device, n_layers * max_rank
    const float* bias  = nullptr; ///< device, n_layers * max_rank
    const float* tau   = nullptr; ///< device, n_layers * max_rank
    const int* on      = nullptr; ///< device int (points to CvecConfig::on on current device)
    int mode           = 0;       ///< 0 = project, 1 = add
    int clamp          = kCvecClampNone;
    int stream_conv    = kCvecStreamPerStream;
    int hook_site      = kCvecSiteResidual;
    int rank           = 0;
    int max_rank       = 1;
    int preserve_norm  = 0;
    int apply_scope    = kCvecScopeAll;
    int first          = 0;
    int last           = -1;
    int64_t n_layers   = 0;
    int64_t n_embd     = 0;
    int64_t hc         = 0;
    int64_t width_stride = 0;     ///< stride per (layer, row) in dir/probe (= hc * n_embd in serve mode)
    bool serve_reserved  = false; ///< true when fixed device buffers are reserved for runtime hot-swap
    bool has_probe       = false;
    bool has_bias        = false;
    bool has_knee        = false;
    bool has_gate        = false;
    int gate_layer       = -1;
    bool has_mod         = false;
    bool loaded() const { return dir != nullptr; }
    bool active() const { return loaded() && rank > 0; }
    /// Layer l's hook site is followed by the vector kernel. Decided before graph capture and never
    /// changed afterward (in serve mode, covers all layers 0..n_layers-1 so graphs stay valid across swaps).
    bool covers_site(int64_t l, int site) const {
        if (!loaded() || l < 0 || l >= n_layers) return false;
        if (serve_reserved) return true;
        if (site == kCvecSiteResidual && has_gate && l == gate_layer) return true;
        if (hook_site != site) return false;
        return l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l];
    }
    bool covers(int64_t l) const { return covers_site(l, kCvecSiteResidual); }
    /// True only for simple legacy rank-1 per-stream symmetric/additive vectors that can use gr_write_cvec_norm_rs.
    bool is_simple_fuseable() const {
        return loaded() && !serve_reserved && hook_site == kCvecSiteResidual && rank == 1 &&
               clamp == kCvecClampNone && stream_conv == kCvecStreamPerStream && !has_probe && !has_bias &&
               !has_knee && !has_gate && !has_mod &&
               preserve_norm == 0 && apply_scope == kCvecScopeAll && width_stride == n_embd;
    }
    std::vector<bool> steered;    ///< host copy of layers hooked in graphs
};

/// The loaded vector (empty until `cvec_upload`, `cvec_upload_v5`, or `cvec_reserve_serve`).
const Cvec& cvec();

/// Reserve fixed-capacity device buffers for runtime hot-swapping across layers 1..n_layers-1.
/// Must be called before CUDA graph capture. Starts disabled (on = 0, bit-identical to stock).
bool cvec_reserve_serve(int64_t n_layers, int64_t n_embd, int64_t hc, int max_rank, std::string& err);

/// Upload a GLP v1-v5 vector payload. When `cvec_reserve_serve` was called, updates device buffers in place
/// without reallocating (preserving captured CUDA graphs). Starts ON.
bool cvec_upload_v5(const CvecV5Payload& p, std::string& err);

/// Clear the active control vector (sets on = 0 and zeros scales in place). Safe during serve mode.
void cvec_clear();

/// Legacy rank-1 per-stream symmetric/additive upload (used by --control-vector-scaled and cvec_parity).
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);

/// A layer split: put the loaded vector's tables on the CURRENT device too.
bool cvec_replicate(std::string& err);

/// Per-request switch on every device that holds the vector. Synchronizes them when it changes.
void cvec_set_enabled(bool on);
bool cvec_enabled();

/// Configure per-request GLP v5 `decode_only` position boundary (`steer_from_pos`) and GLP v6
/// prompt-latched gate evaluation position (`gate_eval_pos`). Resets `gate_scale` / `gate_latched`
/// cleanly on every device without reallocating buffers or breaking captured CUDA graphs.
void cvec_begin_request(int steer_from_pos, int gate_eval_pos = -1);

/// Current device's simple legacy tables for prefill's STRATA_CVEC_FUSE fast path (false if not simple_fuseable).
bool cvec_tables(const float** dir, const float** s, const int** on);

/// Apply layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd).
/// With `write`, applies the pending FFN write `R += bo * 2 sigmoid(inj / hc)` first.
/// Set `is_prefill = true` and `pos0 = chunk_start` when called from prompt prefill so GLP v5
/// `decode_only` skips `pos < steer_from_pos` (leaving 0..T-2 bitwise stock while steering T-1)
/// and GLP v6 evaluates `gate.<L_g>` before steering when `pos0 <= gate_eval_pos < pos0 + T`.
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, bool is_prefill = false, int64_t pos0 = -1);

/// Apply layer `layer`'s control vector on single-stream pre-residual sublayer output `bo` [T, n_embd]
/// when `cfg->hook_site == target_site` (`kCvecSiteAttnOut` or `kCvecSiteFfnOut`).
void cvec_apply_site(float* bo, int64_t layer, int target_site, int64_t T, int64_t bo_ld, void* stream,
                     bool is_prefill = false, int64_t pos0 = -1);

}  // namespace strata::kernels
