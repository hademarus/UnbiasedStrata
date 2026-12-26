// include/strata/core/glp_loader.hpp - GLP v1-v6 (GGUF v3) control vector loader for strata.
//
// Fail-closed loader supporting legacy llama.cpp control vectors and GLP spec versions 1-6:
//   - glp.mode: project | add
//   - glp.clamp (v4): none | relu
//   - glp.stream_convention (v4): single | mean | per_stream | concat
//   - glp.rank, glp.dir_scales, glp.layer_scales, glp.alpha_default, glp.orthonormal
//   - probe.<L>[.<j>] + glp.layer_biases (v4 oblique/affine projection; biorthogonality <= 1e-3)
//   - glp.apply_scope (v5): all | decode_only; glp.preserve_norm (v5)
//   - glp.response_knee / glp.layer_knees, gate.<L> / glp.gate_*, mod.<L> / glp.mod_* (v6)
//   - glp.content_sha256 / glp.probe_sha256 integrity checks
//   - glp.orientation_margin (> 0 check) and experimental glp.clamp_tau / glp.layer_taus (>= 0)
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cvec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

struct GlpLoadOptions {
    float alpha_override = -1.0f; ///< >= 0 overrides glp.alpha_default; < 0 uses file default (1.0)
    int clamp_override   = -1;    ///< -1 = use file glp.clamp; 0 = none; 1 = relu
    int first_layer      = -1;    ///< optional layer clamp (<= 0 = all layers in file)
    int last_layer       = -1;
};

namespace glp_detail {

// Self-contained FIPS 180-4 SHA-256 for glp.content_sha256 and glp.probe_sha256 verification.
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[4 * i] << 24) | ((uint32_t) block[4 * i + 1] << 16) |
                   ((uint32_t) block[4 * i + 2] << 8) | (uint32_t) block[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
        total_bits += (uint64_t) len * 8ull;
        while (len > 0) {
            const size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    std::string hex() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t) (total_bits >> (56 - 8 * i));
        compress(buf);
        static const char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[(size_t) (i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }
};

inline std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

inline bool parse_single_layer_tensor_name(const std::string& name, const char* prefix, int& layer_out) {
    const size_t plen = std::strlen(prefix);
    if (name.rfind(prefix, 0) != 0) return false;
    const std::string rest = name.substr(plen);
    if (rest.empty() || rest.find('.') != std::string::npos) return false;
    char* end = nullptr;
    const long l = std::strtol(rest.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || l < 0) return false;
    layer_out = (int) l;
    return true;
}

inline bool parse_indexed_tensor_name(const std::string& name, const char* prefix, int& layer_out, int& dir_out) {
    const size_t plen = std::strlen(prefix);
    if (name.rfind(prefix, 0) != 0) return false;
    const std::string rest = name.substr(plen);
    if (rest.empty()) return false;
    const size_t dot = rest.find('.');
    char* e1 = nullptr;
    const long l = std::strtol(dot == std::string::npos ? rest.c_str() : rest.substr(0, dot).c_str(), &e1, 10);
    if (e1 == nullptr || *e1 != '\0' || l < 0) return false;
    long j = 0;
    if (dot != std::string::npos) {
        const std::string jstr = rest.substr(dot + 1);
        if (jstr.empty()) return false;
        char* e2 = nullptr;
        j = std::strtol(jstr.c_str(), &e2, 10);
        if (e2 == nullptr || *e2 != '\0' || j < 0) return false;
    }
    layer_out = (int) l;
    dir_out   = (int) j;
    return true;
}

inline bool parse_float_strict(const std::string& s, float& out) {
    const std::string t = trim(s);
    if (t.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = (float) v;
    return true;
}

inline bool parse_layer_scalar_map(const std::string& raw, const char* key, std::map<int, float>& out, std::string& err) {
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            err = std::string(key) + ": malformed entry '" + item + "'";
            return false;
        }
        char* e1 = nullptr;
        const std::string ls = trim(item.substr(0, colon));
        const long l = std::strtol(ls.c_str(), &e1, 10);
        if (ls.empty() || *e1 != '\0' || l < 0) {
            err = std::string(key) + ": invalid layer index '" + ls + "'";
            return false;
        }
        float v = 0.0f;
        if (!parse_float_strict(item.substr(colon + 1), v)) {
            err = std::string(key) + ": non-finite value at layer " + ls;
            return false;
        }
        out[(int) l] = v;
    }
    return true;
}

inline bool parse_layer_row_map(const std::string& raw, const char* key, int rank, bool require_positive,
                                std::map<int, std::vector<float>>& out, std::string& err) {
    std::map<int, std::map<int, float>> grouped;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) continue;
        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            err = std::string(key) + ": malformed entry '" + item + "'";
            return false;
        }
        const std::string ks = trim(item.substr(0, colon));
        const size_t dot = ks.find('.');
        char* e1 = nullptr;
        const std::string ls = dot == std::string::npos ? ks : trim(ks.substr(0, dot));
        const long l = std::strtol(ls.c_str(), &e1, 10);
        if (ls.empty() || *e1 != '\0' || l < 0) {
            err = std::string(key) + ": invalid layer key '" + ks + "'";
            return false;
        }
        long j = 0;
        if (dot != std::string::npos) {
            char* e2 = nullptr;
            const std::string js = trim(ks.substr(dot + 1));
            j = std::strtol(js.c_str(), &e2, 10);
            if (js.empty() || *e2 != '\0' || j < 0 || j >= rank) {
                err = std::string(key) + ": row index out of range in '" + ks + "'";
                return false;
            }
        }
        float v = 0.0f;
        if (!parse_float_strict(item.substr(colon + 1), v)) {
            err = std::string(key) + ": non-finite value at '" + ks + "'";
            return false;
        }
        if (require_positive && v <= 0.0f) {
            err = std::string(key) + ": value must be strictly positive at '" + ks + "'";
            return false;
        }
        grouped[(int) l][(int) j] = v;
    }
    for (const auto& [layer, rows] : grouped) {
        if ((int) rows.size() != rank) {
            err = std::string(key) + ": layer " + std::to_string(layer) + " missing rank indices (expected 0.." +
                  std::to_string(rank - 1) + ")";
            return false;
        }
        std::vector<float> vec((size_t) rank, 0.0f);
        for (int j = 0; j < rank; ++j) {
            auto it = rows.find(j);
            if (it == rows.end()) {
                err = std::string(key) + ": layer " + std::to_string(layer) + " missing index " + std::to_string(j);
                return false;
            }
            vec[(size_t) j] = it->second;
        }
        out[layer] = std::move(vec);
    }
    return true;
}

}  // namespace glp_detail

inline bool load_glp_file(const std::string& path,
                          const GlpLoadOptions& opt,
                          const ModelGeometry& g,
                          strata::kernels::CvecV5Payload& out,
                          std::string& summary,
                          uint64_t& digest,
                          std::string& err) {
    try {
        strata::GgufFile f(path);
        const strata::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = path + ": general.architecture must be 'controlvector'";
            return false;
        }

        bool has_glp = false;
        for (const auto& [k, _] : f.metadata()) {
            if (k.rfind("glp.", 0) == 0) {
                has_glp = true;
                break;
            }
        }

        const strata::MetaValue* mv_mode  = f.get("glp.mode");
        const strata::MetaValue* mv_ver   = f.get("glp.spec_version");
        const strata::MetaValue* mv_clamp = f.get("glp.clamp");
        const strata::MetaValue* mv_sc    = f.get("glp.stream_convention");
        const strata::MetaValue* mv_rank  = f.get("glp.rank");
        const strata::MetaValue* mv_alpha = f.get("glp.alpha_default");
        const strata::MetaValue* mv_dsc   = f.get("glp.dir_scales");
        const strata::MetaValue* mv_lsc   = f.get("glp.layer_scales");
        const strata::MetaValue* mv_bias  = f.get("glp.layer_biases");
        const strata::MetaValue* mv_marg  = f.get("glp.orientation_margin");
        const strata::MetaValue* mv_tau   = f.get("glp.clamp_tau");
        const strata::MetaValue* mv_ltaus = f.get("glp.layer_taus");
        const strata::MetaValue* mv_hp    = f.get("glp.hook_point");
        const strata::MetaValue* mv_ortho = f.get("glp.orthonormal");
        const strata::MetaValue* mv_csha  = f.get("glp.content_sha256");
        const strata::MetaValue* mv_psha  = f.get("glp.probe_sha256");
        const strata::MetaValue* mv_pnorm_nat = f.get("glp.preserve_norm");
        const strata::MetaValue* mv_pnorm_leg = f.get("controlvector.preserve_norm");
        const strata::MetaValue* mv_scope_nat = f.get("glp.apply_scope");
        const strata::MetaValue* mv_scope_leg = f.get("controlvector.apply_scope");
        const strata::MetaValue* mv_rknee     = f.get("glp.response_knee");
        const strata::MetaValue* mv_lknees    = f.get("glp.layer_knees");
        const strata::MetaValue* mv_glayer    = f.get("glp.gate_layer");
        const strata::MetaValue* mv_gbias     = f.get("glp.gate_bias");
        const strata::MetaValue* mv_gbeta     = f.get("glp.gate_beta");
        const strata::MetaValue* mv_gfloor    = f.get("glp.gate_floor");
        const strata::MetaValue* mv_gceil     = f.get("glp.gate_ceil");
        const strata::MetaValue* mv_mbeta     = f.get("glp.mod_beta");
        const strata::MetaValue* mv_mbiases   = f.get("glp.mod_biases");

        const int spec_ver = mv_ver ? (int) mv_ver->u : 1;
        if (spec_ver < 1 || spec_ver > 6) {
            err = path + ": unsupported glp.spec_version " + std::to_string(spec_ver) + " (supported: 1..6)";
            return false;
        }

        int mode = 0; // project
        if (mv_mode == nullptr) {
            if (has_glp) {
                err = path + ": missing required glp.mode when glp.* metadata is present";
                return false;
            }
            mode = 1; // legacy llama.cpp additive when no glp.* keys present
        } else if (mv_mode->s == "project") {
            mode = 0;
        } else if (mv_mode->s == "add") {
            mode = 1;
        } else {
            err = path + ": unrecognized glp.mode '" + mv_mode->s + "'";
            return false;
        }

        const std::string hook_point = mv_hp ? mv_hp->s : std::string("residual_stream_post_layer");
        int hook_site = strata::kernels::kCvecSiteResidual;
        if (hook_point == "residual_stream_post_layer") {
            hook_site = strata::kernels::kCvecSiteResidual;
        } else if (hook_point == "attn_out_pre_residual") {
            hook_site = strata::kernels::kCvecSiteAttnOut;
        } else if (hook_point == "ffn_out_pre_residual") {
            hook_site = strata::kernels::kCvecSiteFfnOut;
        } else {
            err = path + ": unsupported glp.hook_point '" + hook_point + "'";
            return false;
        }

        int clamp = strata::kernels::kCvecClampNone;
        if (mv_clamp != nullptr) {
            if (spec_ver < 4) {
                err = path + ": glp.clamp requires glp.spec_version >= 4";
                return false;
            }
            if (mv_clamp->s == "none") clamp = strata::kernels::kCvecClampNone;
            else if (mv_clamp->s == "relu") clamp = strata::kernels::kCvecClampRelu;
            else {
                err = path + ": unrecognized glp.clamp '" + mv_clamp->s + "'";
                return false;
            }
            if (clamp != strata::kernels::kCvecClampNone && mode != 0) {
                err = path + ": glp.clamp='" + mv_clamp->s + "' is only valid with glp.mode='project'";
                return false;
            }
        }
        if (opt.clamp_override >= 0) {
            if (opt.clamp_override > 1) {
                err = "invalid clamp override";
                return false;
            }
            clamp = opt.clamp_override;
        }

        // Collect direction.*, probe.*, gate.<L>, and mod.<L> tensors
        std::map<std::pair<int, int>, const strata::TensorInfo*> dirs;
        std::map<std::pair<int, int>, const strata::TensorInfo*> probes;
        std::map<int, const strata::TensorInfo*> gates;
        std::map<int, const strata::TensorInfo*> mods;
        uint64_t tensor_width = 0;
        int max_dir_idx = 0;

        for (const strata::TensorInfo& t : f.tensors()) {
            int l = 0, j = 0;
            if (glp_detail::parse_single_layer_tensor_name(t.name, "gate.", l)) {
                if (spec_ver < 6) {
                    err = path + ": " + t.name + " requires glp.spec_version >= 6";
                    return false;
                }
                if (t.type != 0) {
                    err = path + ": " + t.name + " must be F32";
                    return false;
                }
                if (l < 0 || l >= g.n_layers) {
                    err = path + ": " + t.name + " exceeds model n_layers";
                    return false;
                }
                gates[l] = &t;
                continue;
            }
            if (t.name.rfind("gate.", 0) == 0) {
                err = path + ": malformed gate tensor name '" + t.name + "'";
                return false;
            }
            if (glp_detail::parse_single_layer_tensor_name(t.name, "mod.", l)) {
                if (spec_ver < 6) {
                    err = path + ": " + t.name + " requires glp.spec_version >= 6";
                    return false;
                }
                if (mode != 0) {
                    err = path + ": " + t.name + " requires glp.mode='project'";
                    return false;
                }
                if (t.type != 0) {
                    err = path + ": " + t.name + " must be F32";
                    return false;
                }
                mods[l] = &t;
                continue;
            }
            if (t.name.rfind("mod.", 0) == 0) {
                err = path + ": malformed mod tensor name '" + t.name + "'";
                return false;
            }
            bool is_dir = glp_detail::parse_indexed_tensor_name(t.name, "direction.", l, j);
            bool is_prb = !is_dir && glp_detail::parse_indexed_tensor_name(t.name, "probe.", l, j);
            if (!is_dir && !is_prb) continue;
            if (t.type != 0) {
                err = path + ": " + t.name + " must be F32";
                return false;
            }
            const uint64_t w = t.elements();
            if (tensor_width == 0) tensor_width = w;
            else if (w != tensor_width) {
                err = path + ": inconsistent tensor width on " + t.name;
                return false;
            }
            if (is_dir) {
                dirs[{l, j}] = &t;
                max_dir_idx = std::max(max_dir_idx, j);
            } else {
                probes[{l, j}] = &t;
            }
        }

        if (dirs.empty()) {
            err = path + ": no direction.<L> tensors found";
            return false;
        }

        // Stream convention validation (omitted on S > 1 width == H defaults to 'mean' per GLP v4 / protocol.md)
        int stream_conv = (g.hc > 1) ? strata::kernels::kCvecStreamMean : strata::kernels::kCvecStreamSingle;
        if (mv_sc != nullptr) {
            if (spec_ver < 4) {
                err = path + ": glp.stream_convention requires glp.spec_version >= 4";
                return false;
            }
            if (mv_sc->s == "single")          stream_conv = strata::kernels::kCvecStreamSingle;
            else if (mv_sc->s == "mean")       stream_conv = strata::kernels::kCvecStreamMean;
            else if (mv_sc->s == "per_stream") stream_conv = strata::kernels::kCvecStreamPerStream;
            else if (mv_sc->s == "concat")     stream_conv = strata::kernels::kCvecStreamConcat;
            else {
                err = path + ": unrecognized glp.stream_convention '" + mv_sc->s + "'";
                return false;
            }
        } else {
            if (tensor_width != (uint64_t) g.n_embd) {
                err = path + ": tensor width " + std::to_string((unsigned long long) tensor_width) +
                      " != n_embd (" + std::to_string((long long) g.n_embd) +
                      ") requires explicit glp.stream_convention";
                return false;
            }
        }

        if (hook_site != strata::kernels::kCvecSiteResidual && stream_conv == strata::kernels::kCvecStreamConcat) {
            err = path + ": glp.stream_convention='concat' is invalid for single-stream hook_point '" + hook_point + "'";
            return false;
        }

        const uint64_t expected_width = (stream_conv == strata::kernels::kCvecStreamConcat)
                                            ? (uint64_t) (g.hc * g.n_embd)
                                            : (uint64_t) g.n_embd;
        if (tensor_width != expected_width) {
            err = path + ": tensor width " + std::to_string((unsigned long long) tensor_width) +
                  " does not match expected width " + std::to_string((unsigned long long) expected_width) +
                  " for stream_convention";
            return false;
        }

        const int rank = mv_rank ? (int) mv_rank->u : (max_dir_idx + 1);
        if (rank < 1 || rank > strata::kernels::kCvecMaxRank) {
            err = path + ": unsupported glp.rank " + std::to_string(rank) + " (max " +
                  std::to_string(strata::kernels::kCvecMaxRank) + ")";
            return false;
        }

        // Verify contiguous 0..rank-1 per layer and collect unique layers
        std::set<int> layers;
        for (const auto& [key, _] : dirs) {
            if (key.first < 0 || key.first >= g.n_layers) {
                err = path + ": direction." + std::to_string(key.first) + " exceeds model n_layers (" +
                      std::to_string((long long) g.n_layers) + ")";
                return false;
            }
            layers.insert(key.first);
        }
        if (layers.empty()) {
            err = path + ": no directions fall inside model layer range 0.." + std::to_string((long long) g.n_layers - 1);
            return false;
        }
        for (int l : layers) {
            for (int j = 0; j < rank; ++j) {
                if (dirs.find({l, j}) == dirs.end()) {
                    err = path + ": layer " + std::to_string(l) + " missing direction row " + std::to_string(j);
                    return false;
                }
            }
        }
        if (mode == 0 && rank > 1) {
            if (mv_ortho == nullptr || mv_ortho->type != strata::MetaType::BOOL || mv_ortho->u == 0) {
                err = path + ": glp.rank=" + std::to_string(rank) + " requires glp.orthonormal=true";
                return false;
            }
        }

        const bool has_probes = !probes.empty();
        if (has_probes) {
            if (spec_ver < 4) {
                err = path + ": probe.* tensors require glp.spec_version >= 4";
                return false;
            }
            if (mode != 0) {
                err = path + ": probe.* tensors are only valid with glp.mode='project'";
                return false;
            }
            if (probes.size() != dirs.size()) {
                err = path + ": probe.* count must match direction.* count exactly";
                return false;
            }
            for (const auto& [key, _] : dirs) {
                if (probes.find(key) == probes.end()) {
                    err = path + ": missing probe tensor for layer " + std::to_string(key.first) + "." + std::to_string(key.second);
                    return false;
                }
            }
        } else if (mv_psha != nullptr) {
            err = path + ": glp.probe_sha256 declared without any probe.* tensors";
            return false;
        }

        // Verify glp.content_sha256 (v4 unified direction.*+probe.* or legacy direction.* only)
        if (mv_csha != nullptr && !mv_csha->s.empty()) {
            glp_detail::Sha256 sha_dirs;
            for (const auto& [_, ti] : dirs) {
                sha_dirs.update(f.tensor_data(*ti), (size_t) ti->elements() * sizeof(float));
            }
            const std::string got_dirs = sha_dirs.hex();
            std::string got_unified = got_dirs;
            if (has_probes) {
                glp_detail::Sha256 sha_u;
                for (const auto& [_, ti] : dirs) {
                    sha_u.update(f.tensor_data(*ti), (size_t) ti->elements() * sizeof(float));
                }
                for (const auto& [_, ti] : probes) {
                    sha_u.update(f.tensor_data(*ti), (size_t) ti->elements() * sizeof(float));
                }
                got_unified = sha_u.hex();
            }
            const bool sha_ok = (got_unified == mv_csha->s) ||
                                (spec_ver < 4 && got_dirs == mv_csha->s) ||
                                (!has_probes && got_dirs == mv_csha->s) ||
                                (has_probes && mv_psha != nullptr && got_dirs == mv_csha->s);
            if (!sha_ok) {
                err = path + ": glp.content_sha256 mismatch (declared " + mv_csha->s.substr(0, 16) +
                      " != computed " + got_unified.substr(0, 16) + ")";
                return false;
            }
        }
        if (has_probes && mv_psha != nullptr && !mv_psha->s.empty()) {
            glp_detail::Sha256 psha;
            for (const auto& [_, ti] : probes) {
                psha.update(f.tensor_data(*ti), (size_t) ti->elements() * sizeof(float));
            }
            const std::string got = psha.hex();
            if (got != mv_psha->s) {
                err = path + ": glp.probe_sha256 mismatch (declared " + mv_psha->s.substr(0, 16) +
                      " != computed " + got.substr(0, 16) + ")";
                return false;
            }
        }

        // Parse scales, biases, orientation margins, taus
        float alpha = (opt.alpha_override >= 0.0f)
                          ? opt.alpha_override
                          : (mv_alpha ? (float) mv_alpha->num() : 1.0f);
        if (!std::isfinite(alpha)) {
            err = path + ": non-finite alpha";
            return false;
        }

        std::vector<float> dir_scales((size_t) rank, 1.0f);
        if (mv_dsc != nullptr && !mv_dsc->s.empty()) {
            std::stringstream ss(mv_dsc->s);
            std::string item;
            std::vector<float> parsed;
            while (std::getline(ss, item, ',')) {
                item = glp_detail::trim(item);
                if (item.empty()) continue;
                float v = 0.0f;
                if (!glp_detail::parse_float_strict(item, v)) {
                    err = path + ": non-finite value in glp.dir_scales";
                    return false;
                }
                parsed.push_back(v);
            }
            if ((int) parsed.size() != rank) {
                err = path + ": glp.dir_scales length mismatch with rank";
                return false;
            }
            dir_scales = std::move(parsed);
        }

        std::map<int, float> layer_scales;
        if (mv_lsc != nullptr && !mv_lsc->s.empty()) {
            if (!glp_detail::parse_layer_scalar_map(mv_lsc->s, "glp.layer_scales", layer_scales, err)) return false;
        }

        std::map<int, std::vector<float>> layer_biases;
        if (mv_bias != nullptr && !mv_bias->s.empty()) {
            if (spec_ver < 4 || mode != 0) {
                err = path + ": glp.layer_biases requires spec_version >= 4 and glp.mode='project'";
                return false;
            }
            if (!glp_detail::parse_layer_row_map(mv_bias->s, "glp.layer_biases", rank, false, layer_biases, err)) return false;
            for (const auto& [l, _] : layer_biases) {
                if (layers.find(l) == layers.end()) {
                    err = path + ": glp.layer_biases references missing layer " + std::to_string(l);
                    return false;
                }
            }
        }

        if (mv_marg != nullptr && !mv_marg->s.empty()) {
            std::map<int, std::vector<float>> margins;
            if (!glp_detail::parse_layer_row_map(mv_marg->s, "glp.orientation_margin", rank, true, margins, err)) return false;
        }

        float global_tau = 0.0f;
        if (mv_tau != nullptr) {
            global_tau = (float) mv_tau->num();
            if (!std::isfinite(global_tau) || global_tau < 0.0f) {
                err = path + ": glp.clamp_tau must be finite and >= 0";
                return false;
            }
        }
        std::map<int, float> layer_taus;
        if (mv_ltaus != nullptr && !mv_ltaus->s.empty()) {
            if (!glp_detail::parse_layer_scalar_map(mv_ltaus->s, "glp.layer_taus", layer_taus, err)) return false;
            for (const auto& [l, tv] : layer_taus) {
                if (tv < 0.0f) {
                    err = path + ": glp.layer_taus must be >= 0 at layer " + std::to_string(l);
                    return false;
                }
            }
        }

        // GLP v5: glp.preserve_norm & glp.apply_scope (with legacy controlvector.* conflict check)
        int preserve_norm = 0;
        int pn_nat = -1, pn_leg = -1;
        if (mv_pnorm_nat != nullptr) {
            if (spec_ver < 5) {
                err = path + ": glp.preserve_norm requires glp.spec_version >= 5";
                return false;
            }
            if (mv_pnorm_nat->type != strata::MetaType::BOOL) {
                err = path + ": glp.preserve_norm must be bool";
                return false;
            }
            pn_nat = mv_pnorm_nat->u != 0 ? 1 : 0;
        }
        if (mv_pnorm_leg != nullptr) {
            pn_leg = (mv_pnorm_leg->type == strata::MetaType::BOOL)
                         ? (mv_pnorm_leg->u != 0 ? 1 : 0)
                         : (mv_pnorm_leg->num() != 0.0 ? 1 : 0);
        }
        if (pn_nat >= 0 && pn_leg >= 0 && pn_nat != pn_leg) {
            err = path + ": conflicting glp.preserve_norm and controlvector.preserve_norm";
            return false;
        }
        preserve_norm = (pn_nat >= 0) ? pn_nat : ((pn_leg >= 0) ? pn_leg : 0);
        if (preserve_norm && mode != 0) {
            err = path + ": glp.preserve_norm=true requires glp.mode='project'";
            return false;
        }

        int apply_scope = strata::kernels::kCvecScopeAll;
        int sc_nat = -1, sc_leg = -1;
        auto parse_scope = [&](const strata::MetaValue* mv, const char* key, int& dst) -> bool {
            if (mv->s == "all") { dst = strata::kernels::kCvecScopeAll; return true; }
            if (mv->s == "decode_only") { dst = strata::kernels::kCvecScopeDecodeOnly; return true; }
            err = path + ": unrecognized " + std::string(key) + " '" + mv->s + "'";
            return false;
        };
        if (mv_scope_nat != nullptr) {
            if (spec_ver < 5) {
                err = path + ": glp.apply_scope requires glp.spec_version >= 5";
                return false;
            }
            if (!parse_scope(mv_scope_nat, "glp.apply_scope", sc_nat)) return false;
        }
        if (mv_scope_leg != nullptr && !mv_scope_leg->s.empty()) {
            if (!parse_scope(mv_scope_leg, "controlvector.apply_scope", sc_leg)) return false;
        }
        if (sc_nat >= 0 && sc_leg >= 0 && sc_nat != sc_leg) {
            err = path + ": conflicting glp.apply_scope and controlvector.apply_scope";
            return false;
        }
        apply_scope = (sc_nat >= 0) ? sc_nat : ((sc_leg >= 0) ? sc_leg : strata::kernels::kCvecScopeAll);

        // GLP v6: response_knee, layer_knees, gate.*, mod.*
        float response_knee = 0.0f;
        if (mv_rknee != nullptr) {
            if (spec_ver < 6 || mode != 0) {
                err = path + ": glp.response_knee requires spec_version >= 6 and glp.mode='project'";
                return false;
            }
            response_knee = (float) mv_rknee->num();
            if (!std::isfinite(response_knee) || response_knee < 0.0f) {
                err = path + ": glp.response_knee must be finite and >= 0";
                return false;
            }
        }
        std::map<int, float> layer_knees;
        if (mv_lknees != nullptr && !mv_lknees->s.empty()) {
            if (spec_ver < 6 || mode != 0) {
                err = path + ": glp.layer_knees requires spec_version >= 6 and glp.mode='project'";
                return false;
            }
            if (!glp_detail::parse_layer_scalar_map(mv_lknees->s, "glp.layer_knees", layer_knees, err)) return false;
            for (const auto& [l, kv] : layer_knees) {
                if (layers.find(l) == layers.end()) {
                    err = path + ": glp.layer_knees references missing layer " + std::to_string(l);
                    return false;
                }
                if (kv < 0.0f) {
                    err = path + ": glp.layer_knees must be >= 0 at layer " + std::to_string(l);
                    return false;
                }
            }
        }

        int declared_gate_layer = -1;
        if (mv_glayer != nullptr) {
            if (spec_ver < 6) {
                err = path + ": glp.gate_layer requires glp.spec_version >= 6";
                return false;
            }
            declared_gate_layer = (int) mv_glayer->u;
        }
        float gate_bias = 0.0f, gate_beta = 4.0f, gate_floor = 0.05f, gate_ceil = 0.95f;
        if (mv_gbias != nullptr) {
            if (spec_ver < 6) { err = path + ": glp.gate_bias requires spec_version >= 6"; return false; }
            gate_bias = (float) mv_gbias->num();
            if (!std::isfinite(gate_bias)) { err = path + ": non-finite glp.gate_bias"; return false; }
        }
        if (mv_gbeta != nullptr) {
            if (spec_ver < 6) { err = path + ": glp.gate_beta requires spec_version >= 6"; return false; }
            gate_beta = (float) mv_gbeta->num();
            if (!std::isfinite(gate_beta)) { err = path + ": non-finite glp.gate_beta"; return false; }
        }
        if (mv_gfloor != nullptr) {
            if (spec_ver < 6) { err = path + ": glp.gate_floor requires spec_version >= 6"; return false; }
            gate_floor = (float) mv_gfloor->num();
            if (!std::isfinite(gate_floor) || gate_floor < 0.0f || gate_floor > 1.0f) {
                err = path + ": glp.gate_floor must be in [0, 1]"; return false;
            }
        }
        if (mv_gceil != nullptr) {
            if (spec_ver < 6) { err = path + ": glp.gate_ceil requires spec_version >= 6"; return false; }
            gate_ceil = (float) mv_gceil->num();
            if (!std::isfinite(gate_ceil) || gate_ceil < 0.0f || gate_ceil > 1.0f) {
                err = path + ": glp.gate_ceil must be in [0, 1]"; return false;
            }
        }
        if (gate_ceil < gate_floor) {
            err = path + ": glp.gate_ceil < glp.gate_floor";
            return false;
        }
        if (gates.size() > 1) {
            err = path + ": at most one gate.<L> tensor is supported";
            return false;
        }
        if (declared_gate_layer >= 0 && gates.empty()) {
            err = path + ": glp.gate_layer declared without matching gate.<L> tensor";
            return false;
        }
        int gate_layer = -1;
        if (gates.size() == 1) {
            gate_layer = gates.begin()->first;
            const strata::TensorInfo* gti = gates.begin()->second;
            if (declared_gate_layer >= 0 && gate_layer != declared_gate_layer) {
                err = path + ": gate.<L> layer does not match glp.gate_layer";
                return false;
            }
            if (gti->elements() != expected_width) {
                err = path + ": gate." + std::to_string(gate_layer) + " width mismatch";
                return false;
            }
        }

        float mod_beta = 1.0f;
        if (mv_mbeta != nullptr) {
            if (spec_ver < 6 || mode != 0) {
                err = path + ": glp.mod_beta requires spec_version >= 6 and glp.mode='project'";
                return false;
            }
            mod_beta = (float) mv_mbeta->num();
            if (!std::isfinite(mod_beta)) { err = path + ": non-finite glp.mod_beta"; return false; }
        }
        std::map<int, float> mod_biases;
        if (mv_mbiases != nullptr && !mv_mbiases->s.empty()) {
            if (spec_ver < 6 || mode != 0) {
                err = path + ": glp.mod_biases requires spec_version >= 6 and glp.mode='project'";
                return false;
            }
            if (!glp_detail::parse_layer_scalar_map(mv_mbiases->s, "glp.mod_biases", mod_biases, err)) return false;
            for (const auto& [l, _] : mod_biases) {
                if (layers.find(l) == layers.end()) {
                    err = path + ": glp.mod_biases references missing layer " + std::to_string(l);
                    return false;
                }
            }
        }
        for (const auto& [ml, mti] : mods) {
            if (layers.find(ml) == layers.end()) {
                err = path + ": mod." + std::to_string(ml) + " references layer not in direction.*";
                return false;
            }
            if (mti->elements() != expected_width) {
                err = path + ": mod." + std::to_string(ml) + " width mismatch";
                return false;
            }
        }

        // Build CvecV5Payload (GLP v1-v6)
        const int64_t L = g.n_layers;
        const size_t W = (size_t) expected_width;
        out = strata::kernels::CvecV5Payload{};
        out.n_layers      = L;
        out.n_embd        = g.n_embd;
        out.hc            = g.hc;
        out.mode          = mode;
        out.clamp         = clamp;
        out.stream_conv   = stream_conv;
        out.hook_site     = hook_site;
        out.rank          = rank;
        out.preserve_norm = preserve_norm;
        out.apply_scope   = apply_scope;
        out.first       = (opt.first_layer > 0) ? opt.first_layer : *layers.begin();
        out.last        = (opt.last_layer > 0 && opt.last_layer < L) ? opt.last_layer : *layers.rbegin();
        out.dir.assign((size_t) L * (size_t) rank * W, 0.0f);
        if (has_probes) out.probe.assign((size_t) L * (size_t) rank * W, 0.0f);
        out.scale.assign((size_t) L * (size_t) rank, 0.0f);
        if (!layer_biases.empty()) out.bias.assign((size_t) L * (size_t) rank, 0.0f);
        if (global_tau > 0.0f || !layer_taus.empty()) out.tau.assign((size_t) L * (size_t) rank, 0.0f);
        if (response_knee > 0.0f || !layer_knees.empty()) {
            out.knee.assign((size_t) L, response_knee);
            for (const auto& [kl, kv] : layer_knees) {
                if (kl >= 0 && kl < L) out.knee[(size_t) kl] = kv;
            }
        }
        if (gate_layer >= 0) {
            const float* g_src = reinterpret_cast<const float*>(f.tensor_data(*gates[gate_layer]));
            double gn2 = 0.0;
            for (size_t i = 0; i < W; ++i) {
                if (!std::isfinite(g_src[i])) {
                    err = path + ": non-finite value in gate." + std::to_string(gate_layer);
                    return false;
                }
                gn2 += (double) g_src[i] * (double) g_src[i];
            }
            if (gn2 <= 0.0) {
                err = path + ": zero gate vector at layer " + std::to_string(gate_layer);
                return false;
            }
            out.has_gate   = 1;
            out.gate_layer = gate_layer;
            out.gate_vec.assign(g_src, g_src + W);
            out.gate_bias  = gate_bias;
            out.gate_beta  = gate_beta;
            out.gate_floor = gate_floor;
            out.gate_ceil  = gate_ceil;
        }
        if (!mods.empty()) {
            out.mod_vec.assign((size_t) L * W, 0.0f);
            out.mod_bias.assign((size_t) L, 0.0f);
            out.has_mod_layer.assign((size_t) L, 0);
            out.mod_beta = mod_beta;
            for (const auto& [ml, mti] : mods) {
                if (ml < out.first || ml > out.last || ml < 0 || ml >= L) continue;
                const float* m_src = reinterpret_cast<const float*>(f.tensor_data(*mti));
                double mn2 = 0.0;
                for (size_t i = 0; i < W; ++i) {
                    if (!std::isfinite(m_src[i])) {
                        err = path + ": non-finite value in mod." + std::to_string(ml);
                        return false;
                    }
                    mn2 += (double) m_src[i] * (double) m_src[i];
                }
                if (mn2 <= 0.0) {
                    err = path + ": zero mod vector at layer " + std::to_string(ml);
                    return false;
                }
                std::memcpy(out.mod_vec.data() + (size_t) ml * W, m_src, W * sizeof(float));
                out.mod_bias[(size_t) ml] = mod_biases.count(ml) ? mod_biases[ml] : 0.0f;
                out.has_mod_layer[(size_t) ml] = 1;
            }
        }

        int active_layers = 0;
        double max_biorth_err = 0.0;
        double max_probe_norm = 0.0;

        for (int l : layers) {
            if (l < out.first || l > out.last || l < 0 || l >= L) continue;
            const float lscale = layer_scales.count(l) ? layer_scales[l] : 1.0f;
            const float ltau   = layer_taus.count(l) ? layer_taus[l] : global_tau;
            std::vector<const float*> v_ptrs((size_t) rank, nullptr);
            std::vector<const float*> w_ptrs((size_t) rank, nullptr);

            for (int j = 0; j < rank; ++j) {
                const float* d_src = reinterpret_cast<const float*>(f.tensor_data(*dirs[{l, j}]));
                double nrm2 = 0.0;
                for (size_t i = 0; i < W; ++i) {
                    if (!std::isfinite(d_src[i])) {
                        err = path + ": non-finite value in direction." + std::to_string(l);
                        return false;
                    }
                    nrm2 += (double) d_src[i] * (double) d_src[i];
                }
                if (nrm2 <= 0.0) {
                    err = path + ": zero direction vector at layer " + std::to_string(l);
                    return false;
                }
                const size_t s_idx = (size_t) (l * rank + j);
                float* d_dst = out.dir.data() + s_idx * W;
                if (mode == 0) {
                    const double inv_nrm = 1.0 / std::sqrt(nrm2);
                    for (size_t i = 0; i < W; ++i) d_dst[i] = (float) ((double) d_src[i] * inv_nrm);
                } else {
                    std::memcpy(d_dst, d_src, W * sizeof(float));
                }
                v_ptrs[(size_t) j] = d_dst;

                if (has_probes) {
                    const float* p_src = reinterpret_cast<const float*>(f.tensor_data(*probes[{l, j}]));
                    double pn2 = 0.0;
                    for (size_t i = 0; i < W; ++i) {
                        if (!std::isfinite(p_src[i])) {
                            err = path + ": non-finite value in probe." + std::to_string(l);
                            return false;
                        }
                        pn2 += (double) p_src[i] * (double) p_src[i];
                    }
                    if (pn2 <= 0.0) {
                        err = path + ": zero probe vector at layer " + std::to_string(l);
                        return false;
                    }
                    max_probe_norm = std::max(max_probe_norm, std::sqrt(pn2));
                    float* p_dst = out.probe.data() + s_idx * W;
                    std::memcpy(p_dst, p_src, W * sizeof(float));
                    w_ptrs[(size_t) j] = p_dst;
                }

                out.scale[s_idx] = alpha * lscale * dir_scales[(size_t) j];
                if (!out.bias.empty() && layer_biases.count(l)) {
                    out.bias[s_idx] = layer_biases[l][(size_t) j];
                }
                if (!out.tau.empty()) {
                    out.tau[s_idx] = ltau;
                }
            }

            // Rank > 1 orthonormality check in project mode (|cos| <= 1e-3)
            if (mode == 0 && rank > 1) {
                for (int i = 0; i < rank; ++i) {
                    for (int j = i + 1; j < rank; ++j) {
                        double dot = 0.0;
                        for (size_t k = 0; k < W; ++k) {
                            dot += (double) v_ptrs[(size_t) i][k] * (double) v_ptrs[(size_t) j][k];
                        }
                        if (std::abs(dot) > 1e-3) {
                            err = path + ": layer " + std::to_string(l) + " basis not orthonormal (|cos|=" +
                                  std::to_string(std::abs(dot)) + " > 1e-3)";
                            return false;
                        }
                    }
                }
            }

            // Hard biorthogonality gate (GLP v4 Conformance Item 14): max|W V^T - I| <= 1e-3
            if (has_probes) {
                for (int i = 0; i < rank; ++i) {
                    for (int j = 0; j < rank; ++j) {
                        double dot = 0.0;
                        for (size_t k = 0; k < W; ++k) {
                            dot += (double) w_ptrs[(size_t) i][k] * (double) v_ptrs[(size_t) j][k];
                        }
                        const double target = (i == j) ? 1.0 : 0.0;
                        max_biorth_err = std::max(max_biorth_err, std::abs(dot - target));
                    }
                }
                if (max_biorth_err > 1e-3) {
                    err = path + ": probe/direction biorthogonality violation at layer " + std::to_string(l) +
                          " (max|W V^T - I| = " + std::to_string(max_biorth_err) + " > 1e-3)";
                    return false;
                }
            }
            ++active_layers;
        }

        if (active_layers == 0) {
            err = path + ": no active layers after applying layer range";
            return false;
        }
        if (has_probes && max_probe_norm > 4.0) {
            std::fprintf(stderr, "strata control vector: WARNING: max ||probe|| = %.3f (> 4.0) in %s\n",
                         max_probe_norm, path.c_str());
        }

        // Full runtime operator digest (GLP Conformance Item 16, v1-v6)
        SessionIdentityBuilder b(0x474C5036ull); // "GLP6"
        b.i64("spec_version", spec_ver);
        b.i64("mode", mode);
        b.i64("clamp", clamp);
        b.i64("stream_conv", stream_conv);
        b.i64("hook_site", hook_site);
        b.i64("rank", rank);
        b.i64("preserve_norm", preserve_norm);
        b.i64("apply_scope", apply_scope);
        b.bytes("dir", out.dir.data(), out.dir.size() * sizeof(float));
        if (!out.probe.empty()) b.bytes("probe", out.probe.data(), out.probe.size() * sizeof(float));
        b.bytes("scale", out.scale.data(), out.scale.size() * sizeof(float));
        if (!out.bias.empty()) b.bytes("bias", out.bias.data(), out.bias.size() * sizeof(float));
        if (!out.tau.empty()) b.bytes("tau", out.tau.data(), out.tau.size() * sizeof(float));
        if (!out.knee.empty()) b.bytes("knee", out.knee.data(), out.knee.size() * sizeof(float));
        if (out.has_gate) {
            b.i64("gate_layer", out.gate_layer);
            b.bytes("gate_vec", out.gate_vec.data(), out.gate_vec.size() * sizeof(float));
            const float gparams[4] = {out.gate_bias, out.gate_beta, out.gate_floor, out.gate_ceil};
            b.bytes("gate_params", gparams, sizeof(gparams));
        }
        if (!out.mod_vec.empty()) {
            b.bytes("mod_vec", out.mod_vec.data(), out.mod_vec.size() * sizeof(float));
            b.bytes("mod_bias", out.mod_bias.data(), out.mod_bias.size() * sizeof(float));
            b.bytes("has_mod", out.has_mod_layer.data(), out.has_mod_layer.size() * sizeof(int));
            b.bytes("mod_beta", &out.mod_beta, sizeof(float));
        }
        digest = b.digest();
        if (digest == 0) digest = 1;

        static const char* kScNames[] = {"single", "mean", "per_stream", "concat"};
        summary = std::string(mode == 0 ? "project" : "add") +
                  ":" + (clamp == strata::kernels::kCvecClampRelu ? "relu" : "none") +
                  ":" + kScNames[stream_conv] +
                  (hook_site == strata::kernels::kCvecSiteAttnOut ? ":attn_out" :
                   (hook_site == strata::kernels::kCvecSiteFfnOut ? ":ffn_out" : "")) +
                  (has_probes ? ":oblique" : "") +
                  (preserve_norm ? ":pn" : "") +
                  (apply_scope == strata::kernels::kCvecScopeDecodeOnly ? ":decode_only" : "") +
                  (!out.knee.empty() ? ":knee" : "") +
                  (out.has_gate ? (":gate" + std::to_string(out.gate_layer)) : "") +
                  (!out.mod_vec.empty() ? ":mod" : "") +
                  ":r" + std::to_string(rank) +
                  ":" + std::to_string(out.first) + "-" + std::to_string(out.last);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::core
