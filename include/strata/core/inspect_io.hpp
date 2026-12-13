// include/strata/core/inspect_io.hpp - compact binary writers & line-protocol parsers for
// strata --serve diagnostic commands (INSPECT_ACTS, INSPECT_LOGPROBS).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline bool parse_int_csv(const std::string& raw, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (raw.empty() || raw == "none") return true;
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* end = nullptr;
        const long long v = std::strtoll(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0') {
            err = "bad integer token '" + tok + "'";
            return false;
        }
        out.push_back((int64_t) v);
    }
    return true;
}

inline bool resolve_positions(const std::string& spec, int64_t seq_len, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (seq_len <= 0) {
        err = "empty prompt";
        return false;
    }
    if (spec == "all") {
        out.resize((size_t) seq_len);
        for (int64_t i = 0; i < seq_len; ++i) out[(size_t) i] = (int32_t) i;
        return true;
    }
    if (spec == "all_tf") {
        // Teacher-forced positions 0 .. seq_len-2 (predicting tokens 1 .. seq_len-1).
        const int64_t m = std::max<int64_t>(0, seq_len - 1);
        out.resize((size_t) m);
        for (int64_t i = 0; i < m; ++i) out[(size_t) i] = (int32_t) i;
        return true;
    }
    std::vector<int64_t> raw;
    if (!parse_int_csv(spec, raw, err)) return false;
    for (int64_t p : raw) {
        int64_t rp = p < 0 ? (seq_len + p) : p;
        if (rp < 0 || rp >= seq_len) {
            err = "position " + std::to_string((long long) p) + " out of range for prompt length " +
                  std::to_string((long long) seq_len);
            return false;
        }
        out.push_back((int32_t) rp);
    }
    if (out.empty()) {
        err = "no positions specified";
        return false;
    }
    return true;
}

inline bool resolve_layers(const std::string& spec, int64_t n_layers, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (spec == "all") {
        out.resize((size_t) n_layers);
        for (int64_t l = 0; l < n_layers; ++l) out[(size_t) l] = (int32_t) l;
        return true;
    }
    std::vector<int64_t> raw;
    if (!parse_int_csv(spec, raw, err)) return false;
    for (int64_t l : raw) {
        if (l < 0 || l >= n_layers) {
            err = "layer " + std::to_string((long long) l) + " out of range 0.." + std::to_string((long long) n_layers - 1);
            return false;
        }
        out.push_back((int32_t) l);
    }
    if (out.empty()) {
        err = "no layers specified";
        return false;
    }
    return true;
}

// Binary SACT v1 format:
//   char     magic[4] = "SACT"
//   uint32_t version  = 1
//   uint32_t n_layers, n_positions, hc, n_embd
//   int32_t  layers[n_layers]
//   int32_t  positions[n_positions]
//   float    data[n_layers * n_positions * hc * n_embd]  (row-major: [layer, pos, stream, embd])
inline bool write_sact_file(const std::string& path,
                            const std::vector<int32_t>& layers,
                            const std::vector<int32_t>& positions,
                            uint32_t hc,
                            uint32_t n_embd,
                            const std::vector<float>& data,
                            std::string& err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open activation output file: " + path;
        return false;
    }
    const char magic[4] = {'S', 'A', 'C', 'T'};
    const uint32_t hdr[5] = {1u, (uint32_t) layers.size(), (uint32_t) positions.size(), hc, n_embd};
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    if (!layers.empty()) f.write(reinterpret_cast<const char*>(layers.data()), (std::streamsize) (layers.size() * 4));
    if (!positions.empty()) f.write(reinterpret_cast<const char*>(positions.data()), (std::streamsize) (positions.size() * 4));
    if (!data.empty()) f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) (data.size() * sizeof(float)));
    if (!f.good()) {
        err = "failed writing activation output file: " + path;
        return false;
    }
    return true;
}

struct InspectLogprobPos {
    int32_t pos = 0;
    int32_t next_tok = -1;
    float next_logp = 0.0f;
    float logZ = 0.0f;
    std::vector<int32_t> top_ids;
    std::vector<float> top_logps;
    std::vector<float> target_logps;
};

inline void compute_logprobs_row(const float* logits,
                                 int64_t n_vocab,
                                 int32_t pos,
                                 int32_t next_tok,
                                 int top_k,
                                 const std::vector<int32_t>& target_ids,
                                 InspectLogprobPos& out) {
    out.pos = pos;
    out.next_tok = next_tok;
    double max_l = -1e300;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const double v = (double) logits[i];
        if (std::isfinite(v) && v > max_l) max_l = v;
    }
    double sum_exp = 0.0;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const double v = (double) logits[i];
        if (std::isfinite(v)) sum_exp += std::exp(v - max_l);
    }
    const double logZ = max_l + std::log(std::max(sum_exp, 1e-300));
    out.logZ = (float) logZ;
    out.next_logp = (next_tok >= 0 && next_tok < n_vocab) ? (float) ((double) logits[next_tok] - logZ) : 0.0f;

    const int k = std::max(0, std::min<int>(top_k, (int) n_vocab));
    out.top_ids.resize((size_t) k);
    out.top_logps.resize((size_t) k);
    if (k > 0) {
        std::vector<int32_t> idx((size_t) n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (int i = 0; i < k; ++i) {
            out.top_ids[(size_t) i] = idx[(size_t) i];
            out.top_logps[(size_t) i] = (float) ((double) logits[idx[(size_t) i]] - logZ);
        }
    }

    out.target_logps.resize(target_ids.size());
    for (size_t i = 0; i < target_ids.size(); ++i) {
        const int32_t tid = target_ids[i];
        out.target_logps[i] = (tid >= 0 && tid < n_vocab) ? (float) ((double) logits[tid] - logZ) : -1e30f;
    }
}

// Binary SLGP v1 format:
//   char     magic[4] = "SLGP"
//   uint32_t version  = 1
//   uint32_t n_positions, top_k, n_targets, n_vocab
//   int32_t  target_ids[n_targets]
//   for each position:
//     int32_t pos, int32_t next_tok, float next_logp, float logZ
//     int32_t top_ids[top_k], float top_logps[top_k], float target_logps[n_targets]
inline bool write_slgp_file(const std::string& path,
                            uint32_t top_k,
                            uint32_t n_vocab,
                            const std::vector<int32_t>& target_ids,
                            const std::vector<InspectLogprobPos>& rows,
                            std::string& err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open logprobs output file: " + path;
        return false;
    }
    const char magic[4] = {'S', 'L', 'G', 'P'};
    const uint32_t hdr[5] = {1u, (uint32_t) rows.size(), top_k, (uint32_t) target_ids.size(), n_vocab};
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    if (!target_ids.empty()) {
        f.write(reinterpret_cast<const char*>(target_ids.data()), (std::streamsize) (target_ids.size() * 4));
    }
    for (const InspectLogprobPos& r : rows) {
        f.write(reinterpret_cast<const char*>(&r.pos), 4);
        f.write(reinterpret_cast<const char*>(&r.next_tok), 4);
        f.write(reinterpret_cast<const char*>(&r.next_logp), 4);
        f.write(reinterpret_cast<const char*>(&r.logZ), 4);
        if (top_k > 0) {
            f.write(reinterpret_cast<const char*>(r.top_ids.data()), (std::streamsize) (top_k * 4));
            f.write(reinterpret_cast<const char*>(r.top_logps.data()), (std::streamsize) (top_k * 4));
        }
        if (!target_ids.empty()) {
            f.write(reinterpret_cast<const char*>(r.target_logps.data()), (std::streamsize) (target_ids.size() * 4));
        }
    }
    if (!f.good()) {
        err = "failed writing logprobs output file: " + path;
        return false;
    }
    return true;
}

}  // namespace strata::core
