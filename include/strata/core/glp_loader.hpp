// include/strata/core/glp_loader.hpp - GLP v1-v5 (GGUF v3) control vector loader for strata.
//
// Fail-closed loader supporting legacy llama.cpp control vectors and GLP spec versions 1-5:
//   - glp.mode: project | add
//   - glp.clamp (v4+): none | relu
//   - glp.stream_convention (v4+): single | mean | per_stream | concat
//   - glp.rank, glp.dir_scales, glp.layer_scales, glp.alpha_default
//   - probe.<L>[.<j>] + glp.layer_biases (v5 oblique/affine projection; biorthogonality <= 1e-3)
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

inline std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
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

        const int spec_ver = mv_ver ? (int) mv_ver->u : 1;
        if (spec_ver < 1 || spec_ver > 4) {
            err = path + ": unsupported glp.spec_version " + std::to_string(spec_ver) + " (supported: 1..4)";
            return false;
        }

        int mode = 0; // project
        if (mv_mode == nullptr) {
            mode = 1; // legacy llama.cpp additive when glp.mode absent
        } else if (mv_mode->s == "project") {
            mode = 0;
        } else if (mv_mode->s == "add") {
            mode = 1;
        } else {
            err = path + ": unrecognized glp.mode '" + mv_mode->s + "'";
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

        // Collect direction.* and probe.* tensors
        std::map<std::pair<int, int>, const strata::TensorInfo*> dirs;
        std::map<std::pair<int, int>, const strata::TensorInfo*> probes;
        uint64_t tensor_width = 0;
        int max_dir_idx = 0;

        for (const strata::TensorInfo& t : f.tensors()) {
            int l = 0, j = 0;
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

        // Stream convention validation
        int stream_conv = strata::kernels::kCvecStreamPerStream;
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
            if (key.first == 0 && (mv_hp == nullptr || mv_hp->s != "residual_stream_post_layer")) {
                err = path + ": direction.0 is invalid outside residual_stream_post_layer";
                return false;
            }
            if (key.first >= g.n_layers) continue;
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

        const bool has_probes = !probes.empty();
        if (has_probes) {
            if (spec_ver < 4) {
                err = path + ": probe.* tensors require glp.spec_version >= 4 (v5 canonical)";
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

        // Build CvecV5Payload
        const int64_t L = g.n_layers;
        const size_t W = (size_t) expected_width;
        out = strata::kernels::CvecV5Payload{};
        out.n_layers    = L;
        out.n_embd      = g.n_embd;
        out.hc          = g.hc;
        out.mode        = mode;
        out.clamp       = clamp;
        out.stream_conv = stream_conv;
        out.rank        = rank;
        out.first       = (opt.first_layer > 0) ? opt.first_layer : *layers.begin();
        out.last        = (opt.last_layer > 0 && opt.last_layer < L) ? opt.last_layer : *layers.rbegin();
        out.dir.assign((size_t) L * (size_t) rank * W, 0.0f);
        if (has_probes) out.probe.assign((size_t) L * (size_t) rank * W, 0.0f);
        out.scale.assign((size_t) L * (size_t) rank, 0.0f);
        if (!layer_biases.empty()) out.bias.assign((size_t) L * (size_t) rank, 0.0f);
        if (global_tau > 0.0f || !layer_taus.empty()) out.tau.assign((size_t) L * (size_t) rank, 0.0f);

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

            // Hard biorthogonality gate (GLP v5 Conformance Item 14): max|W V^T - I| <= 1e-3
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

        // Full runtime operator digest (GLP v5 Conformance Item 16)
        SessionIdentityBuilder b(0x474C5035ull); // "GLP5"
        b.i64("spec_version", spec_ver);
        b.i64("mode", mode);
        b.i64("clamp", clamp);
        b.i64("stream_conv", stream_conv);
        b.i64("rank", rank);
        b.bytes("dir", out.dir.data(), out.dir.size() * sizeof(float));
        if (!out.probe.empty()) b.bytes("probe", out.probe.data(), out.probe.size() * sizeof(float));
        b.bytes("scale", out.scale.data(), out.scale.size() * sizeof(float));
        if (!out.bias.empty()) b.bytes("bias", out.bias.data(), out.bias.size() * sizeof(float));
        if (!out.tau.empty()) b.bytes("tau", out.tau.data(), out.tau.size() * sizeof(float));
        digest = b.digest();
        if (digest == 0) digest = 1;

        static const char* kScNames[] = {"single", "mean", "per_stream", "concat"};
        summary = std::string(mode == 0 ? "project" : "add") +
                  ":" + (clamp == strata::kernels::kCvecClampRelu ? "relu" : "none") +
                  ":" + kScNames[stream_conv] +
                  (has_probes ? ":oblique" : "") +
                  ":r" + std::to_string(rank) +
                  ":" + std::to_string(out.first) + "-" + std::to_string(out.last);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::core
