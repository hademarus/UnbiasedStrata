// UnbiasedStrata: the server context with a Strata engine behind it. See strata_context.hpp.
//
// Where a function here mirrors one in llama.cpp's tools/server/server-context.cpp it says so; those are the places
// to look when the submodule pin moves.

#include "strata_context.hpp"
#include "engine.hpp"
#include "hy4_vocab.hpp"
#include "inkling.hpp"
#ifdef STRATA_INKLING_PACK
#include "inkling_vocab.hpp"
#endif
#include "literals.hpp"
#include "picture_cache.hpp"

#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <sstream>
#include <set>
#include <chrono>
#include <thread>
#include <unordered_map>
#include <atomic>
#include <deque>
#include <map>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

using strata_frontend::Engine;
using strata_frontend::EngineLine;

namespace {

static void remove_file_quiet(const std::string & path) {
    if (!path.empty()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

static std::string base64_encode_bytes(const uint8_t * data, size_t len) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t a = data[i];
        const uint32_t b = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t c = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t triple = (a << 16) | (b << 8) | c;
        out.push_back(kTbl[(triple >> 18) & 0x3F]);
        out.push_back(kTbl[(triple >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTbl[(triple >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTbl[triple & 0x3F] : '=');
    }
    return out;
}

static bool base64_decode_bytes(const std::string & in, std::vector<uint8_t> & out) {
    out.clear();
    out.reserve((in.size() / 4) * 3);
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        int d = -1;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
        else if (c >= '0' && c <= '9') d = c - '0' + 52;
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;
        else return false;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t) ((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

// Self-contained FIPS 180-4 SHA-256 (for chat_template_sha256, quant_sha256, and fallback content_sha256).
static std::string sha256_hex(const void * data, size_t len) {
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
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) blk[4 * i] << 24) | ((uint32_t) blk[4 * i + 1] << 16) |
                   ((uint32_t) blk[4 * i + 2] << 8) | (uint32_t) blk[4 * i + 3];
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
    };
    const uint8_t * ptr = reinterpret_cast<const uint8_t *>(data);
    uint8_t buf[64] = {};
    size_t blen = 0;
    const uint64_t total_bits = (uint64_t) len * 8ull;
    size_t rem = len;
    while (rem > 0) {
        const size_t take = std::min(rem, 64 - blen);
        std::memcpy(buf + blen, ptr, take);
        blen += take;
        ptr += take;
        rem -= take;
        if (blen == 64) {
            compress(buf);
            blen = 0;
        }
    }
    buf[blen++] = 0x80u;
    if (blen > 56) {
        std::memset(buf + blen, 0, 64 - blen);
        compress(buf);
        blen = 0;
    }
    std::memset(buf + blen, 0, 56 - blen);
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

struct RegisteredCvec {
    std::string name;
    std::string file_path;
    bool owned_file = false;
    std::string layout = "glp";
    std::string mode = "project";
    int spec_version = 4;
    int rank = 1;
    std::string hook_point = "residual_stream_post_layer";
    double alpha_default = 1.0;
    std::vector<int> layers;
    std::string content_sha256;
    std::string runtime_digest;
    std::vector<std::string> provenance_warnings;
};

struct CvecRequestRef {
    std::string name;
    std::string file_path;
    bool has_alpha = false;
    double alpha = -1.0;
    std::string cache_key; // canonical key ("name@digest" or "name:alpha@digest")
};

static bool parse_model_alias(const std::string & model, std::string & base_out,
                              std::string & alias_out, bool & has_alias, std::string & err) {
    has_alias = false;
    base_out = model;
    alias_out.clear();
    const size_t at = model.find('@');
    if (at == std::string::npos) return true;
    if (at == 0 || at + 1 >= model.size() || model.find('@', at + 1) != std::string::npos) {
        err = "invalid model alias syntax '" + model + "'; expected <model_id>@<preset>";
        return false;
    }
    base_out = model.substr(0, at);
    alias_out = model.substr(at + 1);
    has_alias = true;
    return true;
}

static bool split_cvec_spec(const std::string & spec, std::string & name_out,
                            double & alpha_out, bool & has_alpha, std::string & err) {
    has_alpha = false;
    alpha_out = -1.0;
    const size_t col = spec.find(':');
    if (col == std::string::npos) {
        name_out = spec;
        return !name_out.empty();
    }
    if (col == 0 || col + 1 >= spec.size() || spec.find(':', col + 1) != std::string::npos) {
        err = "invalid control_vector syntax '" + spec + "'; expected NAME or NAME:ALPHA";
        return false;
    }
    name_out = spec.substr(0, col);
    const std::string astr = spec.substr(col + 1);
    char * end = nullptr;
    const double val = std::strtod(astr.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(val)) {
        err = "invalid alpha override in control_vector '" + spec + "'";
        return false;
    }
    has_alpha = true;
    alpha_out = val;
    return true;
}

static void inspect_gguf_cvec_metadata(const std::string & path, RegisteredCvec & out) {
    gguf_context_ptr ctx(gguf_init_from_file(path.c_str(), {true, nullptr}));
    if (!ctx) return;
    auto get_str = [&](const char * key, const std::string & def) -> std::string {
        const int64_t id = gguf_find_key(ctx.get(), key);
        if (id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_STRING) {
            const char * s = gguf_get_val_str(ctx.get(), id);
            return s ? std::string(s) : def;
        }
        return def;
    };
    auto get_int = [&](const char * key, int def) -> int {
        const int64_t id = gguf_find_key(ctx.get(), key);
        if (id < 0) return def;
        switch (gguf_get_kv_type(ctx.get(), id)) {
            case GGUF_TYPE_UINT32: return (int) gguf_get_val_u32(ctx.get(), id);
            case GGUF_TYPE_INT32:  return (int) gguf_get_val_i32(ctx.get(), id);
            case GGUF_TYPE_UINT64: return (int) gguf_get_val_u64(ctx.get(), id);
            case GGUF_TYPE_INT64:  return (int) gguf_get_val_i64(ctx.get(), id);
            default: return def;
        }
    };
    auto get_num = [&](const char * key, double def) -> double {
        const int64_t id = gguf_find_key(ctx.get(), key);
        if (id < 0) return def;
        switch (gguf_get_kv_type(ctx.get(), id)) {
            case GGUF_TYPE_FLOAT32: return (double) gguf_get_val_f32(ctx.get(), id);
            case GGUF_TYPE_FLOAT64: return gguf_get_val_f64(ctx.get(), id);
            case GGUF_TYPE_INT32:   return (double) gguf_get_val_i32(ctx.get(), id);
            case GGUF_TYPE_UINT32:  return (double) gguf_get_val_u32(ctx.get(), id);
            default: return def;
        }
    };

    bool has_glp = false;
    const int64_t n_kv = gguf_get_n_kv(ctx.get());
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * k = gguf_get_key(ctx.get(), i);
        if (k && std::strncmp(k, "glp.", 4) == 0) {
            has_glp = true;
            break;
        }
    }
    if (has_glp) {
        out.layout         = "glp";
        out.mode           = get_str("glp.mode", "project");
        out.spec_version   = get_int("glp.spec_version", 1);
        out.rank           = get_int("glp.rank", 1);
        out.hook_point     = get_str("glp.hook_point", "residual_stream_post_layer");
        out.alpha_default  = get_num("glp.alpha_default", 1.0);
        out.content_sha256 = get_str("glp.content_sha256", "");
    } else {
        out.layout        = "llama_cpp";
        out.mode          = "add";
        out.spec_version  = 0;
        out.rank          = 1;
        out.hook_point    = "residual_stream_post_layer";
        out.alpha_default = 1.0;
    }

    std::set<int> layer_set;
    const int64_t n_tensors = gguf_get_n_tensors(ctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tn = gguf_get_tensor_name(ctx.get(), i);
        if (!tn || std::strncmp(tn, "direction.", 10) != 0) continue;
        const std::string rest(tn + 10);
        const size_t dot = rest.find('.');
        const std::string ls = dot == std::string::npos ? rest : rest.substr(0, dot);
        char * e = nullptr;
        const long l = std::strtol(ls.c_str(), &e, 10);
        if (e && *e == '\0' && l >= 0) {
            layer_set.insert((int) l);
        }
    }
    out.layers.assign(layer_set.begin(), layer_set.end());
}

struct SafetensorsEntry {
    std::string name;
    std::vector<size_t> shape;
    std::vector<float> data;
};

static std::string encode_safetensors_binary(const std::vector<SafetensorsEntry> & entries,
                                             const json & metadata) {
    json header = json::object();
    if (!metadata.empty()) {
        header["__metadata__"] = metadata;
    }
    size_t offset = 0;
    for (const auto & e : entries) {
        const size_t nbytes = e.data.size() * sizeof(float);
        json shp = json::array();
        for (size_t d : e.shape) shp.push_back(d);
        header[e.name] = {
            {"dtype", "F32"},
            {"shape", shp},
            {"data_offsets", json::array({offset, offset + nbytes})},
        };
        offset += nbytes;
    }
    std::string hdr_str = header.dump();
    while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');

    const uint64_t hdr_len = (uint64_t) hdr_str.size();
    std::string out;
    out.resize(8 + hdr_str.size() + offset);
    for (int i = 0; i < 8; ++i) {
        out[(size_t) i] = (char) ((hdr_len >> (8 * i)) & 0xFFu);
    }
    std::memcpy(out.data() + 8, hdr_str.data(), hdr_str.size());
    size_t cur = 8 + hdr_str.size();
    for (const auto & e : entries) {
        const size_t nbytes = e.data.size() * sizeof(float);
        if (nbytes > 0) {
            std::memcpy(out.data() + cur, e.data.data(), nbytes);
            cur += nbytes;
        }
    }
    return out;
}

static std::FILE * open_unique_temp_file(const char * prefix, std::string & out_path) {
#ifdef _WIN32
    static std::atomic<uint64_t> seq{0};
    const int pid = ::_getpid();
    const auto base = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
        const std::string cand =
            (base / (std::string(prefix) + std::to_string(pid) + "-" + std::to_string(id) + ".tmp")).string();
        const int fd = ::_open(cand.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd >= 0) {
            std::FILE * f = ::_fdopen(fd, "wb");
            if (f == nullptr) {
                ::_close(fd);
                remove_file_quiet(cand);
                return nullptr;
            }
            out_path = cand;
            return f;
        }
    }
    return nullptr;
#else
    std::string tmpl = std::string("/tmp/") + prefix + "XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    if (fd < 0) {
        return nullptr;
    }
    std::FILE * f = ::fdopen(fd, "wb");
    if (f == nullptr) {
        ::close(fd);
        remove_file_quiet(buf.data());
        return nullptr;
    }
    out_path = buf.data();
    return f;
#endif
}

// Hy4's template accepts three effort strings (Strata terminal/serve/hy4_dialect.py).
std::string hy4_effort(const std::string & effort) {
    if (effort == "none" || effort == "no_think" || effort == "off" || effort == "disabled" || effort == "false") return "no_think";
    if (effort == "max" || effort == "xhigh" || effort == "maximum") return "max";
    return "high";
}

// how long update_slots() waits for an engine line before returning to the queue (which then sees cancels)
constexpr int ENGINE_POLL_MS = 20;

// the engine keeps this many context slots back; a prompt plus max_new may not reach the context (UnbiasedStrata 1,
// REGINA-112: every request without max_tokens got a 500 until the front end counted it)
constexpr int ENGINE_CONTEXT_RESERVE = 8;

// mirrors server_slot in server-context.cpp, for the one slot the engine is
struct Slot {
    std::unique_ptr<server_task> task;

    bool started    = false; // GEN written
    bool cancelled  = false; // the client went away: STOP sent, output is drained, no final result
    bool stop_sent  = false; // STOP sent for our own reason (stop string, limit); the final result is still sent

    std::string  generated_text;
    llama_tokens generated_tokens;
    size_t       n_sent_text = 0;

    server_slot_stats stats;
    stop_type   stop = STOP_TYPE_NONE;
    std::string stopping_word;
    bool        has_new_line = false;
    bool        truncated    = false;
    bool        has_next_token = true;

    int32_t n_predict = -1;

    std::string images_path; // the request's picture rows for GENI (step 8); unlinked when the slot is released
    std::vector<uint64_t> image_keys; // one per picture, for img_keys= on the GENI line (0: none)

    bool active() const { return task != nullptr; }

    void release() {
        remove_file_quiet(images_path);
        *this = Slot{};
    }

    bool has_budget() const {
        return n_predict < 0 || (int32_t) stats.n_gen < n_predict;
    }

    // mirrors server_slot::find_stopping_strings
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) const {
        size_t stop_pos = std::string::npos;
        for (const std::string & word : task->params.antiprompt) {
            size_t pos;
            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
                pos = text.find(word, from_pos);
            } else {
                pos = string_find_partial_stop(text, word);
            }
            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    const_cast<Slot *>(this)->stop          = STOP_TYPE_WORD;
                    const_cast<Slot *>(this)->stopping_word = word;
                    const_cast<Slot *>(this)->has_next_token = false;
                }
                stop_pos = pos;
            }
        }
        return stop_pos;
    }
};

// mirrors server_res_generator in server-context.cpp
struct res_generator : server_res_spipe {
    server_response_reader rd;
    res_generator(server_queue & queue_tasks, server_response & queue_results)
            : rd(queue_tasks, queue_results, /* polling_interval_seconds */ 1) {}
    void ok(const json & response_data) {
        status = 200;
        data   = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data   = safe_json_to_str({{ "error", error_data }});
    }
};

// mirrors ex_wrapper in server.cpp: a handler never throws; an exception becomes an error response
server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            error   = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            error   = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error   = ERROR_TYPE_SERVER;
            message = "unknown error";
        }
        auto res    = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data   = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

std::string file_stem(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.rfind(".gguf");
    if (dot != std::string::npos) {
        name.erase(dot);
    }
    return name;
}

} // namespace

struct strata_context_impl {
    common_params params;

    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;

    // images (PLAN.md step 8): the model's vision encoder and projector (--mmproj) run in this process on the CPU
    // through llama.cpp's mtmd, as upstream's strata-vision did in a child; the rows go to the engine in a file named
    // by a GENI request. Without --mmproj mctx stays null and image_url parts are refused by
    // oaicompat_chat_params_parse with llama.cpp's own message.
    mtmd_context *        mctx = nullptr;
    mtmd_helper_init_opt  init_opt{};
    int32_t               vision_width = 0;  // the projector's output width, checked against the model's embedding
    int32_t               image_pad_id = -1; // the token whose runs in the ids the engine replaces with picture rows
    bool                  p_mmproj_gpu = false;
    strata_frontend::PictureCache pictures; // encoded rows per picture (--picture-cache N; 64 pictures, 1 GiB)

    // --mmproj-swap: the encoder on the GPU only while pictures arrive. The first picture that is not in the picture
    // cache makes the engine give back swap_mib of its expert cache (CACHE <MiB>) and starts the worker
    // (vision_worker.cpp, the encoder with CUDA in its own process) in that VRAM; swap_idle_s after the last encoded
    // picture the worker is stopped and the cache takes the VRAM back (CACHE 0). mctx, the CPU encoder, still
    // prepares every picture (its id, rows and grid) and encodes it when the worker cannot.
    std::string              swap_worker;           // the worker's executable; empty: no swap
    std::string              swap_vocab;            // a GGUF whose vocabulary the worker's llama.cpp reads
    std::string              swap_mmproj;
    int                      swap_mib = 1280;
    int                      swap_idle_s = 120;
    int                      swap_max_tokens = 0, swap_min_tokens = 0; // what mctx was given: the same rows from both
    std::unique_ptr<Engine>  worker;                // queue thread only
    bool                     swap_refused = false;  // the engine cannot resize its cache: the CPU from now on
    std::atomic<bool>        swap_is_up{false};
    std::atomic<int64_t>     swap_last_ms{0};
    std::thread              swap_timer;
    mutable std::mutex                        raw_m; // the pictures as sent, by mtmd's id, until their rows are cached
    mutable std::map<std::string, raw_buffer> raw;
    mutable std::deque<std::string>           raw_order;

    // the texts of the vocabulary's control tokens and marker-like added tokens: inside a message they are text
    // (literals.hpp, USTRAT-14)
    strata_frontend::Literals literals;

    bool                         inkling_chat = false;
    server_chat_params           chat_params;
    std::map<std::string, bool>  chat_caps;
    std::vector<llama_logit_bias> logit_bias_eog; // empty: the engine applies logit bias itself

    std::string model_name;
    std::string model_path;

    server_queue    queue_tasks;
    server_response queue_results;

    Engine                   engine;
    std::string              engine_exe;
    std::vector<std::string> engine_args;
    bool                     engine_is_poly = false;
    bool                     engine_is_hy4 = false;
    bool                     engine_is_ik2 = false;
    bool                     engine_is_inkling_metal = false;

    long long                n_ctx = 0;
    std::atomic<bool>        stopping{false};
    std::atomic<bool>        engine_dead{false};

    Slot slot;

    // Serialized engine control/inspect commands executed on the queue thread whenever the slot is idle.
    struct AdminCmd {
        std::string cmd;
        const char * reply_prefix = "";
        int timeout_ms = 60000;
        std::function<bool(std::string & err)> custom_fn;
        std::string reply;
        std::string err;
        bool ok = false;
        bool done = false;
        std::mutex mu;
        std::condition_variable cv;
    };
    std::mutex                             admin_mu;
    std::deque<std::shared_ptr<AdminCmd>>  admin_queue;

    // Native Hademarus Tier 1 / Tier 2 control-vector registry and geometry cache.
    std::mutex                                          cvec_reg_mu;
    std::map<std::string, RegisteredCvec>               cvec_registry;
    std::string                                         default_cvec_name;
    std::vector<std::pair<std::string, std::string>>    startup_cvecs;
    std::mutex                                          task_cvec_mu;
    std::unordered_map<int, std::optional<CvecRequestRef>> task_cvecs;
    // Queue-thread-only active GPU vector tracking (never accessed concurrently with engine commands).
    std::string                                         active_cvec_key;
    bool                                                active_cvec_synced = false;
    // Cached geometry populated lazily by GET /v1/diagnostics/info.
    std::mutex                                          diag_geom_mu;
    bool                                                diag_geom_ready = false;
    int                                                 diag_num_layers = 0;
    int                                                 diag_hidden_size = 0;
    int                                                 diag_num_streams = 1;

    void drain_admin_commands(bool abort_only = false) {
        while (true) {
            std::shared_ptr<AdminCmd> c;
            {
                std::lock_guard<std::mutex> lk(admin_mu);
                if (admin_queue.empty()) break;
                c = std::move(admin_queue.front());
                admin_queue.pop_front();
            }
            if (abort_only || stopping.load() || engine_dead.load() || !engine.alive()) {
                c->ok = false;
                c->err = "the engine is not running";
            } else if (c->custom_fn) {
                c->ok = c->custom_fn(c->err);
            } else {
                c->ok = engine.command(c->cmd, c->reply_prefix, c->reply, c->err, c->timeout_ms);
            }
            {
                std::lock_guard<std::mutex> clk(c->mu);
                c->done = true;
            }
            c->cv.notify_one();
        }
    }

    bool run_on_queue_thread(std::function<bool(std::string & err)> fn, std::string & err) {
        if (stopping.load() || engine_dead.load() || !engine.alive()) {
            err = "the engine is not running";
            return false;
        }
        auto req = std::make_shared<AdminCmd>();
        req->custom_fn = std::move(fn);
        {
            std::lock_guard<std::mutex> lk(admin_mu);
            if (stopping.load()) {
                err = "server shutting down";
                return false;
            }
            admin_queue.push_back(req);
        }
        {
            server_task wake(SERVER_TASK_TYPE_NEXT_RESPONSE);
            wake.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(wake));
        }
        std::unique_lock<std::mutex> lk(req->mu);
        req->cv.wait(lk, [&]() { return req->done || stopping.load(); });
        if (!req->done) {
            err = "server shutting down";
            return false;
        }
        err = std::move(req->err);
        return req->ok;
    }

    // Must be called ONLY on the queue thread (when slot is idle) or during load() before loop starts.
    bool ensure_engine_cvec_on_queue(const std::optional<CvecRequestRef> & want, std::string & err) {
        const bool cvec_supported = !engine_is_poly && !engine_is_hy4 && !engine_is_ik2 && !engine_is_inkling_metal;
        if (!want.has_value()) {
            if (!cvec_supported) {
                active_cvec_key.clear();
                active_cvec_synced = true;
                return true;
            }
            if (active_cvec_synced && active_cvec_key.empty()) {
                return true;
            }
            std::string reply;
            if (!engine.command("CVEC_CLEAR", "CVEC", reply, err, 60000)) {
                return false;
            }
            active_cvec_key.clear();
            active_cvec_synced = true;
            return true;
        }
        if (!cvec_supported) {
            err = "control vectors are not supported by this engine backend";
            return false;
        }
        if (active_cvec_synced && active_cvec_key == want->cache_key) {
            return true;
        }
        std::ostringstream cmd;
        cmd << "CVEC_LOAD ";
        if (want->has_alpha) {
            cmd << want->alpha;
        } else {
            cmd << "-1";
        }
        cmd << " -1 " << want->file_path;
        std::string reply;
        if (!engine.command(cmd.str(), "CVEC", reply, err, 60000)) {
            active_cvec_synced = false;
            return false;
        }
        active_cvec_key = want->cache_key;
        active_cvec_synced = true;
        return true;
    }

    bool resolve_cvec_spec(const std::string & spec, CvecRequestRef & out, std::string & err) {
        std::string base_name;
        double alpha_val = -1.0;
        bool has_alpha = false;
        if (!split_cvec_spec(spec, base_name, alpha_val, has_alpha, err)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(cvec_reg_mu);
        auto it = cvec_registry.find(base_name);
        if (it == cvec_registry.end()) {
            err = "unknown control_vector '" + base_name + "'";
            return false;
        }
        out.name = it->second.name;
        out.file_path = it->second.file_path;
        out.has_alpha = has_alpha;
        out.alpha = alpha_val;
        out.cache_key = has_alpha ? (it->second.name + ":" + std::to_string(alpha_val) + "@" + it->second.runtime_digest)
                                  : (it->second.name + "@" + it->second.runtime_digest);
        return true;
    }

    bool resolve_request_cvec(const json & body, std::optional<CvecRequestRef> & out,
                              std::string & stripped_model, bool & model_was_aliased, std::string & err) {
        out.reset();
        model_was_aliased = false;
        std::string alias_spec;
        bool has_alias = false;
        if (body.contains("model") && body.at("model").is_string()) {
            const std::string raw_model = body.at("model").get<std::string>();
            if (!parse_model_alias(raw_model, stripped_model, alias_spec, has_alias, err)) {
                return false;
            }
            model_was_aliased = has_alias;
        }

        if (body.contains("control_vector")) {
            const json & cv = body.at("control_vector");
            if (cv.is_null()) {
                return true; // explicit null always forces stock (Tier 1 §1.4)
            }
            if (!cv.is_string() || cv.get<std::string>().empty()) {
                err = "control_vector must be a non-empty string or null";
                return false;
            }
            const std::string explicit_spec = cv.get<std::string>();
            if (has_alias && alias_spec != explicit_spec) {
                err = "conflicting model alias '@" + alias_spec + "' and explicit control_vector '" + explicit_spec + "'";
                return false;
            }
            CvecRequestRef ref;
            if (!resolve_cvec_spec(explicit_spec, ref, err)) return false;
            out = std::move(ref);
            return true;
        }
        if (has_alias) {
            if (alias_spec == "stock") {
                return true;
            }
            CvecRequestRef ref;
            if (!resolve_cvec_spec(alias_spec, ref, err)) return false;
            out = std::move(ref);
            return true;
        }
        std::string def_name;
        {
            std::lock_guard<std::mutex> lk(cvec_reg_mu);
            def_name = default_cvec_name;
        }
        if (!def_name.empty()) {
            CvecRequestRef ref;
            if (!resolve_cvec_spec(def_name, ref, err)) return false;
            out = std::move(ref);
            return true;
        }
        return true;
    }

    bool register_cvec_on_queue(const std::string & name, const std::string & file_path, bool owned_file,
                                RegisteredCvec & out_meta, std::string & err) {
        if (name.empty() || name.find('@') != std::string::npos ||
            name.find(':') != std::string::npos || name == "stock") {
            err = "invalid control vector name '" + name + "': must not be empty, contain '@'/':', or equal 'stock'";
            if (owned_file) remove_file_quiet(file_path);
            return false;
        }
        if (file_path.find('\n') != std::string::npos || file_path.find('\r') != std::string::npos) {
            err = "control vector path must not contain newlines";
            if (owned_file) remove_file_quiet(file_path);
            return false;
        }
        std::string reply;
        if (!engine.command("CVEC_LOAD -1 -1 " + file_path, "CVEC", reply, err, 60000)) {
            active_cvec_synced = false;
            if (owned_file) remove_file_quiet(file_path);
            return false;
        }
        std::istringstream iss(reply);
        std::string tag, status, digest, summary;
        iss >> tag >> status >> digest >> summary;

        RegisteredCvec rec;
        rec.name = name;
        rec.file_path = file_path;
        rec.owned_file = owned_file;
        rec.runtime_digest = digest;
        inspect_gguf_cvec_metadata(file_path, rec);
        if (rec.content_sha256.empty()) {
            std::ifstream f(file_path, std::ios::binary);
            std::string raw_all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            rec.content_sha256 = sha256_hex(raw_all.data(), raw_all.size());
        }

        std::string old_owned;
        {
            std::lock_guard<std::mutex> lk(cvec_reg_mu);
            auto it = cvec_registry.find(name);
            if (it != cvec_registry.end() && it->second.owned_file && it->second.file_path != file_path) {
                old_owned = it->second.file_path;
            }
            cvec_registry[name] = rec;
        }
        if (!old_owned.empty()) remove_file_quiet(old_owned);

        active_cvec_key = rec.name + "@" + rec.runtime_digest;
        active_cvec_synced = true;
        out_meta = std::move(rec);
        return true;
    }

    bool run_admin_command(const std::string & cmd, const char * reply_prefix,
                           std::string & reply, std::string & err, int timeout_ms = 120000) {
        if (stopping.load() || engine_dead.load() || !engine.alive()) {
            err = "the engine is not running";
            return false;
        }
        auto req = std::make_shared<AdminCmd>();
        req->cmd = cmd;
        req->reply_prefix = reply_prefix;
        req->timeout_ms = timeout_ms;
        {
            std::lock_guard<std::mutex> lk(admin_mu);
            if (stopping.load()) {
                err = "server shutting down";
                return false;
            }
            admin_queue.push_back(req);
        }
        {
            server_task wake(SERVER_TASK_TYPE_NEXT_RESPONSE);
            wake.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(wake));
        }
        std::unique_lock<std::mutex> lk(req->mu);
        req->cv.wait(lk, [&]() { return req->done || stopping.load(); });
        if (!req->done) {
            err = "server shutting down";
            return false;
        }
        reply = std::move(req->reply);
        err   = std::move(req->err);
        return req->ok;
    }

    const char * engine_name() const {
        if (engine_is_hy4) return "strata-hy4";
        if (engine_is_inkling_metal) return "strata-inkling";
        if (engine_is_ik2) return "strata-ik2";
        return engine_is_poly ? "strata-poly" : "strata";
    }

    // ---- queue callbacks -------------------------------------------------------------------------------------------

    void send_error(int id_task, const std::string & error, enum error_type type, int32_t n_prompt_tokens = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());
        auto res = std::make_unique<server_task_result_error>();
        res->id       = id_task;
        res->err_type = type;
        res->err_msg  = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = (int32_t) n_ctx;
        queue_results.send(std::move(res));
    }

    void send_error(const server_task & task, const std::string & error, enum error_type type) {
        send_error(task.id, error, type, task.n_tokens());
    }

    // mirrors process_single_task in server-context.cpp, for the task types this front end has
    bool process_new_task(server_task && task, bool is_yielding) {
        (void) is_yielding; // never yields: the engine is not driven from this process
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
                if (slot.active()) {
                    queue_tasks.defer(std::move(task));
                    return true;
                }
                launch(std::move(task));
                return true;

            case SERVER_TASK_TYPE_CANCEL:
                if (slot.active() && slot.task->id == task.id_target) {
                    cancel_current();
                }
                return true;

            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                return true;

            case SERVER_TASK_TYPE_METRICS: {
                auto res = std::make_unique<server_task_result_metrics>();
                res->id = task.id;
                res->n_processing_slots = slot.active() ? 1 : 0;
                res->n_tasks_deferred   = (int) queue_tasks.queue_tasks_deferred_size();
                res->metrics            = metrics;
                queue_results.send(std::move(res));
                return true;
            }

            default:
                send_error(task, "this request type is not supported by this server", ERROR_TYPE_NOT_SUPPORTED);
                return true;
        }
    }

    // mirrors update_slots in server-context.cpp: called by the queue after each round of tasks
    void update_slots() {
        if (!slot.active()) {
            drain_admin_commands(false);
            if (worker && Engine::now_ms() - swap_last_ms.load() >= (int64_t) swap_idle_s * 1000) {
                swap_down("no picture for " + std::to_string(swap_idle_s) + " s");
            }
            return;
        }
        // keep the loop coming back while a request runs
        {
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // read what the engine has, for a bounded time, so a cancel posted meanwhile is seen within ENGINE_POLL_MS
        const int64_t until = Engine::now_ms() + ENGINE_POLL_MS;
        EngineLine line;
        while (slot.active()) {
            const int left = (int) (until - Engine::now_ms());
            if (!engine.next_line(line, std::max(left, 0))) {
                break; // nothing more right now
            }
            handle_line(line);
            if (left <= 0) {
                break;
            }
        }
    }

    // ---- one request --------------------------------------------------------------------------------------------

    // mirrors launch_slot_with_task
    void launch(server_task && task) {
        slot.release();
        slot.task = std::make_unique<server_task>(std::move(task));
        const server_task & t = *slot.task;

        if (!engine.alive()) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            slot.release();
            return;
        }

        const int32_t n_prompt = t.n_tokens();
        if (n_prompt == 0) {
            send_error(t, "the prompt is empty", ERROR_TYPE_INVALID_REQUEST);
            slot.release();
            return;
        }
        std::vector<int32_t> ids;
        if (t.tokens.has_mtmd) {
            std::string ierr;
            if (!encode_pictures(t, ids, ierr)) {
                send_error(t, ierr, ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
        } else {
            ids = t.tokens.get_text_tokens();
        }
        // Both Hy4 backends reserve one position in their native serve loop.
        const int reserve = engine_is_hy4 ? 1 : ENGINE_CONTEXT_RESERVE;
        const long long room = n_ctx - n_prompt - reserve;
        if (room <= 0) {
            send_error(t, string_format("the request exceeds the available context size: %d prompt tokens, context %lld (%d kept back)",
                                        n_prompt, n_ctx, reserve), ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return;
        }
        // n_predict: -1 and anything past the context become what is left, as llama-server does
        slot.n_predict = t.params.n_predict;
        if (slot.n_predict < 0 || slot.n_predict > room) {
            if (slot.n_predict > room) {
                SRV_WRN("n_predict %d exceeds the room left in the context, lowered to %lld\n", slot.n_predict, room);
            }
            slot.n_predict = (int32_t) room;
        }
        if (!t.params.sampling.grammar.grammar.empty()) {
            // the engine samples inside its own process and exposes no logits: a grammar (tools, json_schema,
            // tool_choice=required) cannot constrain it. Same as upstream PolyStrata. The parser still runs on the output.
            SRV_WRN("task %d: a grammar was requested (%zu chars); this engine does not constrain sampling, parsing only\n",
                    t.id, t.params.sampling.grammar.grammar.size());
        }

        {
            std::optional<CvecRequestRef> want_cvec;
            bool has_entry = false;
            {
                std::lock_guard<std::mutex> lk(task_cvec_mu);
                auto it = task_cvecs.find(t.id);
                if (it != task_cvecs.end()) {
                    want_cvec = std::move(it->second);
                    task_cvecs.erase(it);
                    has_entry = true;
                }
            }
            if (has_entry) {
                std::string cerr;
                if (!ensure_engine_cvec_on_queue(want_cvec, cerr)) {
                    send_error(t, cerr, ERROR_TYPE_INVALID_REQUEST);
                    slot.release();
                    return;
                }
            }
        }
        const std::string header = gen_header(t, slot.n_predict, slot.images_path, slot.image_keys);
        if (!engine.send_request(header, ids)) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            slot.release();
            return;
        }
        slot.started = true;
        slot.stats.update_prompt_start();
        SRV_INF("task %d: %s prompt=%d n_predict=%d\n", t.id, header.c_str(), n_prompt, slot.n_predict);

        if (t.params.stream) {
            // the HTTP side sends the 200 and the stream headers on this, before the first token
            send_partial_response(completion_token_output{}, /* is_progress */ false, /* is_begin */ true);
        }
    }

    // `GEN <max_new> key=value...` from the request's sampling parameters. Absent keys mean greedy to the engine
    // (generate.cpp: "Absent = greedy"), so temperature <= 0 sends none of them.
    std::string gen_header(const server_task & t, int32_t max_new, const std::string & images_path = std::string(),
                           const std::vector<uint64_t> & image_keys = {}) const {
        const auto & s = t.params.sampling;
        std::string h = (images_path.empty() ? "GEN " : "GENI ") + std::to_string(max_new);
        char b[128];
        if (s.temp > 0.0f) {
            std::snprintf(b, sizeof b, " temperature=%g", (double) s.temp); h += b;
            if (s.top_p > 0.0f && s.top_p < 1.0f) { std::snprintf(b, sizeof b, " top_p=%g", (double) s.top_p); h += b; }
            // Hy4 supports the whole vocabulary. Inkling bounds sampling to its candidate buffer.
            int32_t top_k = std::max<int32_t>(0, s.top_k);
            if (engine_is_inkling_metal && top_k == 0) top_k = 128;
            if (!engine_is_hy4 && !engine_is_ik2 && !engine_is_inkling_metal) top_k = top_k == 0 ? 64 : std::min<int32_t>(top_k, 64);
            std::snprintf(b, sizeof b, " top_k=%d", top_k); h += b;
            if (s.min_p > 0.0f) { std::snprintf(b, sizeof b, " min_p=%g", (double) s.min_p); h += b; }
            if (s.seed != LLAMA_DEFAULT_SEED) { std::snprintf(b, sizeof b, " seed=%u", s.seed); h += b; }
        }
        const bool penalties = s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f;
        if (penalties && s.penalty_last_n != 0) {
            std::snprintf(b, sizeof b, " penalty_last_n=%d penalty_repeat=%g penalty_freq=%g penalty_present=%g",
                          s.penalty_last_n < 0 ? (int) n_ctx : s.penalty_last_n,
                          (double) s.penalty_repeat, (double) s.penalty_freq, (double) s.penalty_present);
            h += b;
        }
        if (!s.logit_bias.empty() && !engine_is_poly && !engine_is_hy4) {
            std::string lb = " logit_bias=";
            for (size_t i = 0; i < s.logit_bias.size(); ++i) {
                if (i) lb += ',';
                std::snprintf(b, sizeof b, "%d:%g", s.logit_bias[i].token, (double) s.logit_bias[i].bias);
                lb += b;
            }
            h += lb;
        }
        if (!images_path.empty()) {
            // GENI <max_new> [key=value ...] image_pad=<id> <file> <ids>: the engine reads strata-vision records from the
            // file and places them at the runs of image_pad (src/poly/main.cpp take_pictures, generate.cpp for strata)
            // img_keys= (#2228): the conversation cache matches a picture by its key and grid, not its rows
            const std::string keys = strata_frontend::PictureCache::hex_list(image_keys);
            if (!keys.empty()) {
                h += " img_keys=" + keys;
            }
            h += " image_pad=" + std::to_string(image_pad_id) + " " + images_path;
        }
        return h;
    }

    // ---- pictures (step 8) ------------------------------------------------------------------------------------------

    // The projector file and the vision encoder, on the CPU: the GPU is the engine's. Fails when the projector's
    // output width is not the model's embedding width (the wrong mmproj for this model) or the vocabulary has no
    // <|image_pad|> token (a model family whose picture placeholders this front end does not know yet).
    bool init_vision(const common_params & p, std::string & err) {
        int32_t proj_width = 0;
        std::string projector_type;
        {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * gg = gguf_init_from_file(p.mmproj.path.c_str(), gp);
            if (gg == nullptr) {
                err = "cannot read the projector file " + p.mmproj.path;
                return false;
            }
            const int64_t k = gguf_find_key(gg, "clip.vision.projection_dim");
            if (k >= 0) {
                proj_width = (int32_t) gguf_get_val_u32(gg, k);
            }
            const int64_t type_key = gguf_find_key(gg, "clip.vision.projector_type");
            if (type_key >= 0 && gguf_get_kv_type(gg, type_key) == GGUF_TYPE_STRING) {
                projector_type = gguf_get_val_str(gg, type_key);
            }
            gguf_free(gg);
        }
        if (proj_width <= 0) {
            err = "the projector file has no clip.vision.projection_dim: " + p.mmproj.path;
            return false;
        }
        // the vocab-only model has no hparams; the embedding width comes from the GGUF's metadata
        char arch[64] = {0}, val[32] = {0};
        int32_t want = 0;
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0 &&
            llama_model_meta_val_str(model, (std::string(arch) + ".embedding_length").c_str(), val, sizeof val) > 0) {
            want = std::atoi(val);
        }
        if (want <= 0) {
            err = "cannot read the model's embedding width from " + p.model.path;
            return false;
        }
        if (proj_width != want) {
            err = string_format("the projector writes rows of %d values but the model's embedding width is %d: %s is not this model's mmproj",
                                proj_width, want, p.mmproj.path.c_str());
            return false;
        }
        const bool inkling = std::string_view(arch) == "inkling2" || std::string_view(arch) == "inkling2_loop";
        if (inkling != (projector_type == "inkling2v")) {
            err = "the vision projector type " + projector_type + " does not match the model architecture " + arch;
            return false;
        }
        const char * pad_text = inkling ? "<|unused_200054|>" : "<|image_pad|>";
        const llama_tokens pad = common_tokenize(vocab, pad_text, false, true);
        if (pad.size() != 1) {
            err = std::string("the model has no image placeholder token ") + pad_text;
            return false;
        }
        if (p.mmproj_use_gpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr) {
            // ggml in this build has no GPU backend (the engines bring their own CUDA; llama.cpp's ggml is built
            // without it), so mtmd would silently run on the CPU
            err = "--mmproj-gpu: this build's ggml has no GPU backend; the encoder can only run on the CPU";
            return false;
        }
        // mtmd's default logger writes every level to stderr, its debug line add_text() among them: the whole
        // rendered prompt, once per request, into the journal (USTRAT-14). Through the common log instead, where
        // debug lines need the server's verbosity raised.
        mtmd_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_DEBUG && common_log_get_verbosity_thold() < LOG_DEFAULT_DEBUG) return;
            common_log_add(common_log_main(), level, "%s", text);
        }, nullptr);
        mtmd_context_params cp = mtmd_context_params_default();
        // the request parser (server-common) replaces each image_url part by a marker that is random per process
        // (get_media_marker); mtmd must look for that same marker, as server-context.cpp sets it
        cp.media_marker  = get_media_marker();
        cp.use_gpu       = p.mmproj_use_gpu; // CPU unless --mmproj-gpu (main.cpp): the card is the engine's
        cp.print_timings = false;
        cp.warmup        = p.mmproj_use_gpu; // on the card, allocate the work buffers now, not at the first picture
        cp.n_threads     = p.cpuparams.n_threads > 0 ? p.cpuparams.n_threads
                                                     : std::max(1u, std::thread::hardware_concurrency() / 2);
        // the picture's row budget: upstream's installer gave the CPU encoder 300 tokens and the GPU one 1024
        // (setup.py VISION); the encoder's attention is quadratic in it (a 1920x1080 screenshot uncapped is 2040
        // rows: 146 s on a Ryzen 7 1700). --image-max-tokens overrides.
        cp.image_max_tokens = p.image_max_tokens > 0 ? p.image_max_tokens : (p.mmproj_use_gpu ? 1024 : 300);
        if (p.image_min_tokens > 0) {
            cp.image_min_tokens = p.image_min_tokens;
        }
        mctx = mtmd_init_from_file(p.mmproj.path.c_str(), model, cp);
        if (mctx == nullptr || !mtmd_support_vision(mctx)) {
            if (mctx) { mtmd_free(mctx); mctx = nullptr; }
            err = "cannot load the vision encoder " + p.mmproj.path;
            return false;
        }
        vision_width = proj_width;
        image_pad_id = pad[0];
        p_mmproj_gpu = p.mmproj_use_gpu;
        swap_mmproj     = p.mmproj.path;
        swap_max_tokens = cp.image_max_tokens;
        swap_min_tokens = p.image_min_tokens > 0 ? p.image_min_tokens : 0;
        if (!swap_worker.empty()) {
            LOG_INF("vision swap: pictures are encoded on the GPU by %s, in %d MiB the expert cache gives up while they arrive "
                    "(given back after %d s without one)\n", swap_worker.c_str(), swap_mib, swap_idle_s);
        }
        LOG_INF("vision: %s, rows of %d, encoder on the %s (%d CPU threads), at most %d rows a picture, image_pad=%d\n",
                p.mmproj.path.c_str(), vision_width, cp.use_gpu ? "GPU" : "CPU", cp.n_threads, cp.image_max_tokens, image_pad_id);
        LOG_INF("vision: the rows of the last %zu pictures (%zu MiB at most) are kept for the turns that resend them\n",
                pictures.max_entries(), pictures.max_bytes() >> 20);
        return true;
    }

    // Encodes the request's pictures (the media chunks of its tokens) into one file of strata-vision records and
    // writes the ids the engine reads: the text tokens as they are, a run of image_pad per picture, one per row.
    bool encode_pictures(const server_task & t, std::vector<int32_t> & ids, std::string & err) {
        if (mctx == nullptr) {
            err = "images need the server started with --mmproj";
            return false;
        }
        std::FILE * f = open_pictures_file(err);
        if (f == nullptr) {
            return false;
        }
        const bool filled = fill_pictures(t, f, ids, err);
        const bool closed = std::fclose(f) == 0;
        if (!filled) {
            return false;
        }
        if (!closed) {
            err = "cannot write the pictures file";
            return false;
        }
        if (!ids.empty() && ids.back() == image_pad_id) {
            err = "a prompt cannot end in a picture";
            return false;
        }
        return true;
    }

    // the request's pictures file (slot.images_path, unlinked when the slot is released)
    std::FILE * open_pictures_file(std::string & err) {
        std::string path;
        std::FILE * f = open_unique_temp_file("unbiased-strata-pictures-", path);
        if (f == nullptr) {
            err = "cannot create the pictures file";
            return nullptr;
        }
        slot.images_path = path;
        return f;
    }

    // the ids with every picture's rows written to `f` and image_pad in their place; slot.image_keys for the GENI line
    bool fill_pictures(const server_task & t, std::FILE * f, std::vector<int32_t> & ids, std::string & err) {
        const size_t n = t.tokens.size();
        ids.reserve(n);
        slot.image_keys.clear();
        for (size_t i = 0; i < n;) {
            if (t.tokens[i] != LLAMA_TOKEN_NULL) {
                ids.push_back(t.tokens[i]);
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = image_chunk(t, i);
            if (ch == nullptr) {
                err = "only pictures are supported, not audio or video";
                return false;
            }
            const auto rows = picture_rows(ch, t.id, (int) slot.image_keys.size() + 1, err);
            if (rows == nullptr) {
                return false;
            }
            if (!write_rows(f, *rows)) {
                err = "short write to the pictures file";
                return false;
            }
            ids.insert(ids.end(), (size_t) rows->n_tok, image_pad_id);
            slot.image_keys.push_back(strata_frontend::PictureCache::engine_key(chunk_id(ch)));
            i += (size_t) rows->n_tok;
        }
        return true;
    }

    // the image chunk at position i of the task's tokens, nullptr for anything else
    static const mtmd_input_chunk * image_chunk(const server_task & t, size_t i) {
        const mtmd_input_chunk * ch = nullptr;
        try {
            ch = t.tokens.find_chunk(i).get();
        } catch (const std::exception &) {
            return nullptr;
        }
        if (ch == nullptr || mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return nullptr;
        }
        return ch;
    }

    // mtmd names a bitmap by the SHA-256 of its bytes; the chunk carries it (empty for a placeholder)
    static std::string chunk_id(const mtmd_input_chunk * ch) {
        const char * id = mtmd_input_chunk_get_id(ch);
        return id == nullptr ? std::string() : std::string(id);
    }

    // one picture's rows: the cache's copy when the picture was seen before, else encoded now and remembered
    strata_frontend::PictureCache::Rows picture_rows(const mtmd_input_chunk * ch, int task_id, int index, std::string & err) {
        const std::string key = chunk_id(ch);
        if (auto hit = pictures.find(key)) {
            SRV_INF("task %d: picture %d: %d rows (%dx%d) from the cache\n", task_id, index, hit->n_tok, hit->nx, hit->ny);
            return hit;
        }
        const auto t0 = std::chrono::steady_clock::now();
        strata_frontend::PictureRows rows;
        bool swapped = false;
        if (!swap_worker.empty()) {
            std::string why;
            swapped = encode_rows_swap(ch, index, rows, why);
            if (!swapped) {
                SRV_WRN("task %d: picture %d: the GPU encoder did not run (%s); encoding on the CPU\n", task_id, index, why.c_str());
            }
        }
        if (!swapped && !encode_rows(ch, index, rows, err)) {
            return nullptr;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        SRV_INF("task %d: picture %d: %d rows (%dx%d) encoded in %.0f ms on the %s\n", task_id, index, rows.n_tok, rows.nx, rows.ny, ms,
                swapped ? "GPU (swap)" : p_mmproj_gpu ? "GPU" : "CPU");
        {
            std::lock_guard<std::mutex> lk(raw_m);
            raw.erase(key);
        }
        return pictures.put(key, std::move(rows));
    }

    // ---- --mmproj-swap ----------------------------------------------------------------------------------------------

    // The request's pictures as sent, kept by the id mtmd gave each chunk: the worker reads the file, not mctx's
    // prepared picture. `files` are the chunks' pictures in order (one chunk a picture; a tiled encoder is refused
    // later anyway).
    void remember_raw(const server_tokens & toks, const std::vector<raw_buffer> & files) const {
        if (swap_worker.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(raw_m);
        size_t k = 0;
        for (size_t i = 0; i < toks.size();) {
            if (toks[i] != LLAMA_TOKEN_NULL) {
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = toks.find_chunk(i).get();
            const std::string id = chunk_id(ch);
            if (k < files.size() && !id.empty() && raw.find(id) == raw.end()) {
                raw[id] = files[k];
                raw_order.push_back(id);
                while (raw_order.size() > 64) {
                    raw.erase(raw_order.front());
                    raw_order.pop_front();
                }
            }
            ++k;
            i += mtmd_input_chunk_get_n_tokens(ch);
        }
    }

    // The worker running in VRAM the engine gave back. Called between requests (launch), so the engine is idle.
    bool swap_up(std::string & err) {
        if (worker && worker->alive()) {
            return true;
        }
        if (worker) {
            swap_down("the GPU encoder exited");
        }
        if (swap_refused) {
            err = "the engine keeps its expert cache";
            return false;
        }
        const int64_t t0 = Engine::now_ms();
        std::string reply;
        if (!engine.command("CACHE " + std::to_string(swap_mib), "CACHE", reply, err, 120000)) {
            swap_refused = true; // (an engine without CACHE, or a cache that cannot change size)
            return false;
        }
        const int64_t t1 = Engine::now_ms();
        std::vector<std::string> args = {swap_worker, "--mmproj", swap_mmproj, "--model", swap_vocab, "--threads", "4"};
        if (swap_max_tokens > 0) { args.push_back("--image-max-tokens"); args.push_back(std::to_string(swap_max_tokens)); }
        if (swap_min_tokens > 0) { args.push_back("--image-min-tokens"); args.push_back(std::to_string(swap_min_tokens)); }
        worker = std::make_unique<Engine>();
        if (!worker->start(swap_worker, args, err) || !worker->wait_ready(err, 120)) {
            swap_down("the GPU encoder did not start");
            return false;
        }
        if (worker->max_context() != vision_width) {
            err = string_format("the GPU encoder's rows are %lld wide, not %d", worker->max_context(), vision_width);
            swap_down("the GPU encoder does not match");
            return false;
        }
        swap_is_up = true;
        swap_last_ms = Engine::now_ms();
        LOG_INF("vision swap: the expert cache gave %d MiB in %lld ms (%s); the GPU encoder started in %lld ms\n", swap_mib,
                (long long) (t1 - t0), reply.c_str(), (long long) (Engine::now_ms() - t1));
        return true;
    }

    // The worker stopped (its exit frees its VRAM) and the expert cache at its full size again. The engine must be
    // idle: between requests.
    void swap_down(const std::string & why) {
        if (worker) {
            worker->quit();
            worker.reset();
        }
        swap_is_up = false;
        std::string reply, err;
        if (!engine.alive() || engine.busy()) {
            return;
        }
        if (engine.command("CACHE 0", "CACHE", reply, err, 120000)) {
            LOG_INF("vision swap: %s: the GPU encoder stopped, the expert cache has its VRAM back (%s)\n", why.c_str(), reply.c_str());
        } else {
            SRV_WRN("vision swap: %s: the expert cache did not grow back: %s\n", why.c_str(), err.c_str());
        }
    }

    // one picture's rows from the worker; false (and `rows` untouched) when the CPU encoder has to do it
    bool encode_rows_swap(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        raw_buffer bytes;
        {
            std::lock_guard<std::mutex> lk(raw_m);
            const auto it = raw.find(chunk_id(ch));
            if (it == raw.end()) {
                err = "the picture's file was not kept";
                return false;
            }
            bytes = it->second;
        }
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        int32_t nx = 0, ny = 0;
        if (it == nullptr || n_tok < 1 || !picture_grid(it, n_tok, nx, ny)) {
            err = string_format("picture %d: %d rows are not a grid", index, n_tok);
            return false;
        }
        if (!swap_up(err)) {
            return false;
        }
        std::string name;
        std::FILE * f = open_unique_temp_file("unbiased-strata-picture-", name);
        if (f == nullptr) {
            err = "cannot create the picture file";
            return false;
        }
        const bool wrote = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        const std::string rows_name = name + ".rows";
        std::string reply;
        bool ok = wrote && worker->command(std::string("ENC ") + name + " " + rows_name, "OK", reply, err, 120000);
        remove_file_quiet(name);
        if (!wrote) {
            err = "cannot write the picture file";
        }
        long n = 0;
        std::vector<float> embd;
        if (ok) {
            std::sscanf(reply.c_str(), "OK %ld", &n);
            if (n != n_tok) {
                err = string_format("the GPU encoder made %ld rows, the CPU one's plan is %d", n, n_tok);
                ok = false;
            }
        }
        if (ok) {
            embd.resize((size_t) n_tok * (size_t) vision_width);
            std::FILE * r = std::fopen(rows_name.c_str(), "rb");
            ok = r != nullptr && std::fread(embd.data(), sizeof(float), embd.size(), r) == embd.size();
            if (r != nullptr) { std::fclose(r); }
            if (!ok) {
                err = "cannot read the GPU encoder's rows";
            }
        }
        remove_file_quiet(rows_name);
        swap_last_ms = Engine::now_ms();
        if (!ok) {
            return false;
        }
        rows.n_tok = n_tok;
        rows.nx    = nx;
        rows.ny    = ny;
        rows.width = vision_width;
        rows.embd  = std::move(embd);
        return true;
    }

    // the projector's output for one chunk
    bool encode_rows(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            err = "the vision encoder failed";
            return false;
        }
        const float * embd = mtmd_get_output_embd(mctx);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        if (embd == nullptr || it == nullptr || n_tok < 1) {
            err = "the vision encoder returned nothing";
            return false;
        }
        if (!picture_grid(it, n_tok, rows.nx, rows.ny)) {
            err = string_format("picture %d: %d rows are not a grid (tiled encoders are not supported)", index, n_tok);
            return false;
        }
        rows.n_tok = n_tok;
        rows.width = vision_width;
        rows.embd.assign(embd, embd + (size_t) n_tok * (size_t) vision_width);
        return true;
    }

    // the grid from the decoder positions of the last row (strata-vision does the same)
    static bool picture_grid(const mtmd_image_tokens * it, int32_t n_tok, int32_t & nx, int32_t & ny) {
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_tok - 1);
        nx = (int32_t) last.x + 1;
        ny = (int32_t) last.y + 1;
        if (n_tok > 1 && nx == n_tok && ny == n_tok) {
            ny = 1;
        }
        return (int64_t) nx * ny == n_tok;
    }

    // one strata-vision record: the header, then the rows
    static bool write_rows(std::FILE * f, const strata_frontend::PictureRows & r) {
        const int32_t hdr[5] = {0x31455653, r.n_tok, r.nx, r.ny, r.width};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) {
            return false;
        }
        return std::fwrite(r.embd.data(), sizeof(float), r.embd.size(), f) == r.embd.size();
    }

    void cancel_current() {
        if (!slot.active() || slot.cancelled) {
            return;
        }
        SRV_INF("task %d: cancelled by the client, stopping the engine's request\n", slot.task->id);
        slot.cancelled = true;
        if (!engine.stop()) {
            // the engine is gone; the supervisor will report it
            slot.release();
        }
    }

    void handle_line(const EngineLine & line) {
        switch (line.kind) {
            case EngineLine::TOKEN:
                if (!slot.cancelled && slot.has_next_token) {
                    on_token(line.token);
                }
                break;

            case EngineLine::RESUME:
                slot.stats.n_prompt_cached = (uint64_t) line.n;
                break;

            case EngineLine::PP:
                if (!slot.cancelled && slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(completion_token_output{}, /* is_progress */ true, false, line.pp_done);
                }
                break;

            case EngineLine::DONE:
                on_done(line);
                break;

            case EngineLine::ERR:
                SRV_ERR("task %d: engine: %s\n", slot.task->id, line.message.c_str());
                if (!slot.cancelled) {
                    send_error(*slot.task, "engine: " + line.message, ERROR_TYPE_SERVER);
                }
                finish_slot();
                break;

            case EngineLine::EOF_:
                SRV_ERR("%s", "the engine closed its output during a request\n");
                if (!slot.cancelled) {
                    send_error(*slot.task, "the engine exited during the request", ERROR_TYPE_UNAVAILABLE);
                }
                finish_slot();
                engine_dead = true;
                queue_tasks.terminate();
                break;

            case EngineLine::INFO:
                LOG_INF("engine: %s\n", line.raw.c_str());
                break;

            case EngineLine::REUSED:
            case EngineLine::OTHER:
            case EngineLine::NONE:
                break;
        }
    }

    bool accept_special_token(llama_token token) const {
        return params.special ||
            slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
    }

    // mirrors post_decode + process_token in server-context.cpp
    void on_token(llama_token tok) {
        if (slot.stats.n_gen == 0) {
            slot.stats.update_prompt_last();
        }
        slot.stats.n_gen++;
        slot.stats.update_gen_last();

        completion_token_output result;
        result.tok          = tok;
        result.prob         = 1.0f;
        result.text_to_send = common_token_to_piece(vocab, tok, accept_special_token(tok));

        const std::string token_str = result.text_to_send;
        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(tok);
        }
        slot.has_next_token = true;

        const bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());
            const std::string str_test = slot.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(slot.generated_text.begin() + pos + stop_pos, slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, tok)) {
                stop_pos  = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            if (send_text) {
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
            } else {
                result.text_to_send = "";
            }
        } else {
            // A token can end mid-character. Its ID is ready even while its text is buffered.
            result.text_to_send.clear();
        }
        if (slot.task->params.stream && (!incomplete || slot.task->params.return_tokens)) {
            send_partial_response(result, false, false);
        }

        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;
        }
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;
        }

        // a stop the engine does not know about (stop string, our limit): tell it, keep draining to its DONE
        if (!slot.has_next_token && slot.stop != STOP_TYPE_EOS && !slot.stop_sent) {
            slot.stop_sent = true;
            engine.stop();
        }
    }

    void on_done(const EngineLine & d) {
        if (!slot.active()) {
            return;
        }
        const server_task & t = *slot.task;
        // the engine's own clock: prompt and decode times as it measured them
        SRV_INF("task %d: DONE produced=%lld prompt=%lld prompt_ms=%.1f decode_ms=%.1f finish=%s drafts=%lld/%lld reused=%lld\n",
                t.id, d.produced, d.prompt_n, d.prompt_ms, d.decode_ms, d.finish.c_str(), d.draft_accepted, d.draft_offered, d.reused);

        if (d.prompt_n != (long long) t.n_tokens()) {
            // the engine answered for another prompt: never pass that off as this request's reply
            SRV_ERR("task %d: engine prompt size mismatch: sent %d, engine reports %lld; refusing the response\n", t.id, t.n_tokens(), d.prompt_n);
            if (!slot.cancelled) {
                send_error(t, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
            }
            finish_slot();
            return;
        }

        slot.stats.n_prompt_cached    = (uint64_t) std::max<long long>(d.reused, (long long) slot.stats.n_prompt_cached);
        slot.stats.n_prompt_processed = (uint64_t) std::max<long long>(0, d.prompt_n - (long long) slot.stats.n_prompt_cached);
        slot.stats.n_draft_tokens     = (uint64_t) d.draft_offered;
        slot.stats.n_draft_accepted   = (uint64_t) d.draft_accepted;
        if (slot.stats.t_prompt_last == 0) {
            slot.stats.update_prompt_last();
        }
        if (slot.stats.t_gen_last == 0 && slot.stats.n_gen > 0) {
            slot.stats.update_gen_last();
        }

        if (slot.cancelled) {
            finish_slot();
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(t, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot();
            return;
        }
        if (slot.stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                slot.stop      = STOP_TYPE_LIMIT;
                slot.truncated = false;
            } else {
                slot.stop = STOP_TYPE_EOS;
            }
        }
        send_final_response();
        finish_slot();
    }

    void finish_slot() {
        slot.release();
        queue_tasks.pop_deferred_task(-1);
    }

    // mirrors send_partial_response in server-context.cpp
    void send_partial_response(const completion_token_output & tkn, bool is_progress, bool is_begin, long long pp_done = 0) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();
        const server_task & t = *slot.task;

        res->id    = t.id;
        res->index = t.index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = t.n_tokens();
            res->progress.cache     = (int32_t) slot.stats.n_prompt_cached;
            res->progress.processed = (int32_t) pp_done;
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = (int32_t) slot.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) slot.stats.n_prompt_cached;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        if (slot.stop != STOP_TYPE_NONE || t.params.timings_per_token) {
            res->stats = slot.stats;
        }
        queue_results.send(std::move(res));
    }

    // mirrors send_final_response in server-context.cpp
    void send_final_response() {
        auto res = std::make_unique<server_task_result_cmpl_final>();
        server_task & t = *slot.task;

        res->id      = t.id;
        res->id_slot = 0;
        res->index   = t.index;

        if (t.params.stream) {
            res->content = "";
            res->tokens  = llama_tokens{};
        } else {
            res->content = std::move(slot.generated_text);
            res->tokens  = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = tokens_to_str(vocab, t.tokens.get_text_tokens());
        res->response_fields = std::move(t.params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = (int32_t) slot.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) slot.stats.n_prompt_cached;
        res->n_tokens_cached       = t.n_tokens() + (int32_t) slot.stats.n_gen;
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->stream            = t.params.stream;
        // always report usage in the final streamed chunk: upstream PolyStrata's server does, and its clients
        // (tools/strata_bench.py reads prompt_tokens from it) do not send stream_options.include_usage
        res->include_usage     = true;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        res->generation_params = t.params;

        // cumulative server metrics
        metrics.add_prompt(slot.stats.n_prompt_processed, (uint64_t) std::max<double>(0, slot.stats.t_prompt_ms() * 1000));
        metrics.add_prompt_cached(slot.stats.n_prompt_cached);
        metrics.predict.add(slot.stats.n_gen, slot.stats.n_gen_steps(), (uint64_t) slot.stats.t_gen_us());
        metrics.n_draft_tokens   += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted += slot.stats.n_draft_accepted;

        queue_results.send(std::move(res));
    }

    server_metrics metrics;

    // ---- routes ----------------------------------------------------------------------------------------------------

    std::unique_ptr<res_generator> create_response() {
        return std::make_unique<res_generator>(queue_tasks, queue_results);
    }

    json model_info_json() const {
        json modalities = json::array({"text"});
        if (chat_params.allow_image) {
            modalities.push_back("image");
        }
        return json {
            {"id",       model_name},
            {"object",   "model"},
            {"created",  std::time(0)},
            {"owned_by", "unbiasedstrata"},
            {"context_length",   n_ctx},
            {"input_modalities", modalities},
            {"meta", {
                {"vocab_type",  llama_vocab_type(vocab)},
                {"n_vocab",     llama_vocab_n_tokens(vocab)},
                {"n_ctx",       n_ctx},
                {"engine",      engine_name()},
            }},
        };
    }

    // ---- the literals of a request (literals.hpp) ----------------------------------------------------------------

    // the control tokens' texts and the marker-like added tokens' texts, from the vocabulary
    void init_literals() {
        std::vector<std::string> texts;
        const int32_t n = llama_vocab_n_tokens(vocab);
        for (int32_t id = 0; id < n; ++id) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
            const char * text = llama_vocab_get_text(vocab, id);
            if (text == nullptr || *text == '\0') continue;
            if (attr & LLAMA_TOKEN_ATTR_CONTROL) {
                texts.emplace_back(text);
            } else if ((attr & LLAMA_TOKEN_ATTR_USER_DEFINED) && strata_frontend::Literals::marker_like(text)) {
                texts.emplace_back(text);
            }
        }
        literals = strata_frontend::Literals::from_texts(std::move(texts));
        LOG_INF("literals: %zu control-token texts are text inside a message%s\n", literals.tags.size(),
                literals.think_open.empty() ? "" : " (an assistant message keeps a leading <think> block)");
    }

    // the first UTF-8 character boundary at or after the middle of `s`; 0 when `s` is one character
    static size_t utf8_half(const std::string & s) {
        size_t cut = s.size() / 2;
        while (cut < s.size() && ((unsigned char) s[cut] & 0xC0) == 0x80) ++cut;
        return cut < s.size() ? cut : 0;
    }

    // Text inside a plain span, tokenized as text. parse_special=false keeps the control tokens as text; an added
    // token the tokenizer matches regardless (USER_DEFINED: <think>, <tool_call> in Qwen's vocabulary) is split in
    // two and each half tokenized again, until no piece is one. A one-character added token is that character.
    void tokenize_plain(const std::string & text, llama_tokens & out) const {
        for (llama_token t : common_tokenize(vocab, text, false, false)) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, t);
            if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) {
                out.push_back(t);
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            const size_t cut = utf8_half(piece);
            if (cut == 0) { // one character: that character
                out.push_back(t);
                continue;
            }
            tokenize_plain(piece.substr(0, cut), out);
            tokenize_plain(piece.substr(cut), out);
        }
    }

    // the rendered prompt tokenized: the plain spans (literals.hpp) as text, the rest with specials parsed and the
    // media markers resolved, as process_mtmd_prompt / tokenize_input_prompts do for a prompt without plain spans
    server_tokens tokenize_prompt(const std::string & prompt, const std::vector<std::pair<size_t, size_t>> & plain,
                                  const std::vector<raw_buffer> & files) const {
        server_tokens out(llama_tokens{}, mctx != nullptr);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        if (add_bos) {
            out.push_back(llama_vocab_bos(vocab));
        }
        const std::string marker = mctx != nullptr ? std::string(get_media_marker()) : std::string();
        size_t next_file = 0;
        auto special_segment = [&](const std::string & seg) {
            if (seg.empty()) return;
            size_t n_media = 0;
            if (!marker.empty()) {
                for (size_t p = seg.find(marker); p != std::string::npos; p = seg.find(marker, p + marker.size())) ++n_media;
            }
            if (n_media == 0) {
                for (llama_token t : common_tokenize(vocab, seg, false, true)) out.push_back(t);
                return;
            }
            if (next_file + n_media > files.size()) {
                throw std::invalid_argument("the prompt has more media markers than files");
            }
            const std::vector<raw_buffer> sub(files.begin() + (long) next_file, files.begin() + (long) (next_file + n_media));
            next_file += n_media;
            server_tokens part = process_mtmd_prompt(mctx, seg, sub, init_opt);
            remember_raw(part, sub);
            // mtmd adds the BOS this prompt already has
            size_t i = (add_bos && part.size() > 0 && part[0] == llama_vocab_bos(vocab)) ? 1 : 0;
            while (i < part.size()) {
                if (part[i] == LLAMA_TOKEN_NULL) {
                    const mtmd_input_chunk * chunk = part.find_chunk(i).get();
                    out.push_back(chunk);
                    i += mtmd_input_chunk_get_n_tokens(chunk);
                } else {
                    out.push_back(part[i]);
                    ++i;
                }
            }
        };
        size_t pos = 0;
        llama_tokens plain_toks;
        for (const auto & span : plain) {
            special_segment(prompt.substr(pos, span.first - pos));
            plain_toks.clear();
            tokenize_plain(prompt.substr(span.first, span.second - span.first), plain_toks);
            for (llama_token t : plain_toks) out.push_back(t);
            pos = span.second;
        }
        special_segment(prompt.substr(pos));
        if (next_file != files.size()) {
            throw std::invalid_argument("the prompt has fewer media markers than files");
        }
        return out;
    }

    // mirrors handle_completions_impl in server-context.cpp without the parts the engine has no use for
    // (n_cmpl > 1, prompt logging, message spans for checkpoints). `plain`: the prompt's byte spans that are text
    // (a control token's text inside a message, literals.hpp)
    std::unique_ptr<res_generator> handle_completions(const server_http_req & req, const json & data,
                                                      const std::vector<raw_buffer> & files, task_response_type res_type,
                                                      const std::vector<std::pair<size_t, size_t>> & plain = {},
                                                      std::optional<CvecRequestRef> want_cvec = std::nullopt) {
        auto res = create_response();
        auto completion_id = gen_chatcmplid();
        auto & rd = res->rd;

        res->set_req(&req);

        int32_t sse_ping_interval = params.sse_ping_interval;

        try {
            const auto & prompt = data.at("prompt");

            std::vector<server_tokens> inputs;
            if (!plain.empty() && prompt.is_string()) {
                inputs.push_back(tokenize_prompt(prompt.get<std::string>(), plain, files));
            } else if (res_type != TASK_RESPONSE_TYPE_NONE && mctx != nullptr) {
                inputs.push_back(process_mtmd_prompt(mctx, prompt.get<std::string>(), files, init_opt));
                remember_raw(inputs.back(), files);
            } else {
                inputs = tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt);
            }
            if (inputs.size() != 1) {
                throw std::invalid_argument("this server takes one prompt per request");
            }

            server_task task = server_task(SERVER_TASK_TYPE_COMPLETION);
            task.id     = rd.get_new_id();
            task.tokens = std::move(inputs[0]);
            task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
            if (engine_is_hy4 && (!task.params.sampling.logit_bias.empty() || data.value("ignore_eos", false))) {
                throw std::invalid_argument("Hy4 does not implement logit_bias or ignore_eos");
            }
            if (engine_is_ik2 || engine_is_inkling_metal) {
                const auto & s = task.params.sampling;
                if (!s.logit_bias.empty() || data.value("ignore_eos", false)) {
                    throw std::invalid_argument("Inkling does not implement logit_bias or ignore_eos");
                }
                if (engine_is_ik2 && s.penalty_last_n != 0 &&
                    (s.penalty_repeat != 1.0f || s.penalty_present != 0.0f || s.penalty_freq != 0.0f)) {
                    throw std::invalid_argument("Inkling CUDA does not implement repetition, presence, or frequency penalties");
                }
                const int limit = engine_is_ik2 ? 1000 : 128;
                if (s.top_k > limit) {
                    throw std::invalid_argument("Inkling top_k exceeds the engine limit of " + std::to_string(limit));
                }
            }
            if (task.params.n_cmpl > 1) {
                throw std::invalid_argument("n > 1 is not supported by this server");
            }
            sse_ping_interval = task.params.sse_ping_interval;

            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = model_name;

            {
                std::lock_guard<std::mutex> lk(task_cvec_mu);
                task_cvecs[task.id] = std::move(want_cvec);
            }
            std::vector<server_task> tasks;
            tasks.push_back(std::move(task));
            rd.post_tasks(std::move(tasks));
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const auto should_stop = [this, &req] { return stopping.load() || req.should_stop(); };
        const bool stream = json_value(data, "stream", false);

        if (!stream) {
            auto all_results = rd.wait_for_all(should_stop);
            if (all_results.is_terminated) {
                return res; // connection closed
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            } else {
                GGML_ASSERT(all_results.results.size() == 1);
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(all_results.results[0].get()) != nullptr);
                res->ok(all_results.results[0]->to_json());
            }
            return res;
        }

        // streaming: the first error is a plain (non-stream) error response, as OpenAI does
        auto first_result = rd.next(should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(should_stop());
            return res;
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // headers and status only
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status       = 200;
        res->content_type = "text/event-stream";
        res->set_next([this, res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({{"event", "error"}, {"data", res_json}});
                }
                return format_oai_sse(json {{ "error", res_json }});
            };
            auto effective_should_stop = [this, res_this]() { return stopping.load() || res_this->should_stop(); };

            try {
                if (effective_should_stop()) {
                    return false;
                }
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                server_response_reader & rd = res_this->rd;
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;
                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    return false;
                }
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true;
                    }
                    if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t) sse_ping_interval * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                });
                if (timeout) {
                    // a client with an idle timeout (pi: 5 minutes) stays attached; a client that is gone fails this write
                    output = ":\n\n";
                    return true;
                }
                if (result == nullptr) {
                    GGML_ASSERT(effective_should_stop());
                    return false;
                }
                if (result->is_error()) {
                    output = format_error(res_type, result->to_json());
                    return false;
                }
                GGML_ASSERT(
                    dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr ||
                    dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                );
                json res_json = result->to_json();
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    output = format_anthropic_sse(res_json);
                } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    output = format_oai_resp_sse(res_json);
                } else {
                    output = format_oai_sse(res_json);
                }
                return true;
            } catch (const std::exception & e) {
                output = format_error(res_type, format_error_response(e.what(), ERROR_TYPE_SERVER));
                return false;
            }
        });
        return res;
    }
};

// ---- strata_context -------------------------------------------------------------------------------------------------

strata_context::strata_context() : impl(std::make_unique<strata_context_impl>()) {}
strata_context::~strata_context() = default;

bool strata_context::start_engine(const common_params & params, const std::string & engine_exe,
                                  const std::vector<std::string> & engine_args, std::string & err) {
    impl->params      = params;
    impl->engine_exe  = engine_exe;
    impl->engine_args = engine_args;
    impl->engine_is_poly = engine_exe.find("strata-poly") != std::string::npos;

    const std::filesystem::path checkpoint(params.model.path);
    const bool is_pack = checkpoint.extension() == ".strata";
#ifdef STRATA_INKLING_PACK
    if (is_pack && !identify_inkling_pack(checkpoint.string(), impl->engine_is_inkling_metal, err)) return false;
#endif
    impl->engine_is_hy4 = is_pack && !impl->engine_is_inkling_metal;
    std::vector<std::string> argv;
    argv.push_back(engine_exe);
    argv.push_back("--serve");
    if (is_pack) {
        // The child must execute the same pack whose vocabulary the front end reads.
        for (size_t i = 0; i < engine_args.size(); ++i) {
            if ((engine_args[i] == "--model" || engine_args[i] == "--native") &&
                (i + 1 == engine_args.size() || engine_args[i + 1] != checkpoint)) {
                err = "for .strata packs, -m selects the checkpoint for both the front end and the runner";
                return false;
            }
        }
    }
    if (impl->engine_is_inkling_metal) {
        argv.insert(argv.end(), {"--native", checkpoint.string()});
    }
    if (impl->engine_is_hy4) {
#ifndef STRATA_HY4_VOCAB
        err = "rebuild the front end with libzstd development files to read .strata checkpoints";
        return false;
#endif
        if (!params.mmproj.path.empty()) {
            err = "Hy4 text serving accepts a text checkpoint and its Engram shard";
            return false;
        }
        argv.insert(argv.end(), {"--model", checkpoint.string()});
        if (std::find(engine_args.begin(), engine_args.end(), "--engram") == engine_args.end()) {
            argv.insert(argv.end(), {"--engram", (checkpoint.parent_path() / "Hy4-Flash-Engram-Q8.strata").string()});
        }
    }
    for (const auto & a : engine_args) {
        argv.push_back(a);
    }
    return impl->engine.start(engine_exe, argv, err);
}

void strata_context::set_picture_cache(size_t entries, size_t bytes) {
    impl->pictures.configure(entries, bytes);
}

void strata_context::set_mmproj_swap(const std::string & worker_exe, const std::string & vocab_gguf, int mib, int idle_s) {
    impl->swap_worker = worker_exe;
    impl->swap_vocab  = vocab_gguf;
    impl->swap_mib    = mib;
    impl->swap_idle_s = idle_s;
}

void strata_context::add_startup_control_vector(const std::string & name, const std::string & path) {
    impl->startup_cvecs.emplace_back(name, path);
}

void strata_context::set_default_control_vector(const std::string & name) {
    impl->default_cvec_name = name;
}

bool strata_context::load(common_params & params, std::string & err) {
    auto & I = *impl;
    if (I.engine_is_hy4) {
        auto & defaults = params.default_template_kwargs;
        if (defaults.count("enable_thinking") && defaults.at("enable_thinking") == "false") {
            defaults["reasoning_effort"] = json("no_think").dump();
        } else if (defaults.count("reasoning_effort")) {
            auto effort = json::parse(defaults.at("reasoning_effort"));
            if (!effort.is_string()) {
                err = "Hy4 reasoning_effort must be a string";
                return false;
            }
            defaults["reasoning_effort"] = json(hy4_effort(effort.get<std::string>())).dump();
        }
    }
    I.params = params;

    // the vocabulary and the chat template, from the GGUF's metadata; no tensor is read
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
#ifdef STRATA_HY4_VOCAB
    if (I.engine_is_hy4) {
        I.model = load_hy4_vocab(params.model.path, mparams, err);

    } else
#endif
#ifdef STRATA_INKLING_PACK
    if (I.engine_is_inkling_metal) {
        I.model = load_inkling_vocab(params.model.path, mparams, err);
        if (!I.model) return false;
    } else
#endif
    {
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr && !I.engine_is_hy4) {
        // An architecture this llama.cpp does not know (GLM 5.3 Flash's file says "glm5-next", from neurall's fork)
        // still has an ordinary vocabulary and chat template; the engine, not llama.cpp, runs the tensors. A
        // vocabulary-only load reads nothing architecture-specific, so the name is overridden to one llama.cpp knows.
        LOG_WRN("vocabulary load failed; retrying with general.architecture overridden to \"llama\" (vocabulary only)\n");
        llama_model_kv_override ov[3] = {};
        snprintf(ov[0].key, sizeof(ov[0].key), "%s", "general.architecture");
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(ov[0].val_str, sizeof(ov[0].val_str), "%s", "llama");
        // Inkling 2 uses o200k's Unicode-mark-aware split and whole-piece BPE hits.
        // The pinned llama.cpp exposes this combination under its Granite embedding pre-tokenizer.
        gguf_context_ptr meta(gguf_init_from_file(params.model.path.c_str(), {true, nullptr}));
        auto meta_string = [&](const char * key) -> std::string {
            int64_t id = meta ? gguf_find_key(meta.get(), key) : -1;
            return id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_STRING
                ? gguf_get_val_str(meta.get(), id) : "";
        };
        if (meta_string("general.architecture") == "inkling2" || meta_string("general.architecture") == "inkling2_loop") {
            const std::string pre = meta_string("tokenizer.ggml.pre");
            if (pre == "inkling2" || pre == "inkling" || pre == "gpt-4o") {
                snprintf(ov[1].key, sizeof(ov[1].key), "%s", "tokenizer.ggml.pre");
                ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                snprintf(ov[1].val_str, sizeof(ov[1].val_str), "%s", "granite-embed-multi-97m");
            }
        }
        meta.reset();
        mparams.kv_overrides = ov;
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr) {
        if (err.empty()) err = "could not read the vocabulary from " + params.model.path;
        return false;
    }
    I.vocab      = llama_model_get_vocab(I.model);
    I.init_literals();
    I.model_path = params.model.path;
    I.model_name = params.model_alias.empty() ? file_stem(params.model.path) : *params.model_alias.begin();

    if (!params.mmproj.path.empty()) {
        if (!I.init_vision(params, err)) {
            return false;
        }
    }

    // mirrors the chat template setup in server_context_impl::load_model
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;
        try {
            std::string chat_template = params.chat_template;
            const char * embedded = llama_model_chat_template(I.model, nullptr);
            const std::string_view source = chat_template.empty() && embedded
                ? std::string_view(embedded) : std::string_view(chat_template);
            I.inkling_chat = params.use_jinja && source.find("<|content_invoke_tool_json|>") != source.npos &&
                             source.find("<|content_thinking|>") != source.npos;
            if (I.inkling_chat) {
                if (chat_template.empty()) chat_template = embedded;
                // The pinned Jinja supports compact JSON separators. The template
                // already constructs the tool descriptor's fields in sorted order.
                string_replace_all(chat_template, "tojson(sort_keys=true, ", "tojson(");
                // Hand the opaque request marker through to mtmd so it consumes the
                // corresponding file; keep the image in its own Inkling message.
                string_replace_all(chat_template, "part.type in (\"image\",", "part.type in (\"media_marker\", \"image\",");
                string_replace_all(chat_template, "\"<|content_image|><|unused_200054|><|end_message|>\"",
                    "\"<|content_image|>\" ~ (part.text if part.type == 'media_marker' else '<|unused_200054|>') ~ \"<|end_message|>\"");
            }
            chat_templates = common_chat_templates_init(I.model, chat_template);
            LOG_INF("chat template, example_format: '%s'\n",
                    common_chat_format_example(chat_templates.get(), params.use_jinja, params.default_template_kwargs).c_str());
            const bool template_supports_thinking = params.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params.enable_reasoning != 0 && template_supports_thinking;
            LOG_INF("chat template, thinking = %d\n", enable_thinking);
        } catch (const std::exception & e) {
            err = std::string("chat template parsing error: ") + e.what();
            return false;
        }
        I.chat_params = {
            /* use_jinja             */ params.use_jinja,
            /* prefill_assistant     */ params.prefill_assistant,
            /* reasoning_format      */ params.reasoning_format,
            /* chat_template_kwargs  */ params.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ I.mctx != nullptr,
            /* allow_audio           */ false,
            /* allow_video           */ false,
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ -1, // needs a sampler the engine does not expose
            /* reasoning_budget_msg  */ std::string(),
            /* media_path            */ params.media_path,
            /* force_pure_content    */ params.force_pure_content_parser
        };
        I.chat_caps = common_chat_templates_get_caps(I.chat_params.tmpls.get());
    }

    // the engine: READY carries the context it allocated
    LOG_INF("waiting for the engine (%s) to load\n", I.engine_exe.c_str());
    std::string eerr;
    if (!I.engine.wait_ready(eerr, /* timeout_s */ 3600)) {
        err = "engine: " + eerr;
        return false;
    }
    const auto & info = I.engine.info();
    I.engine_is_inkling_metal = info.count("engine_kind") && info.at("engine_kind") == "inkling-metal";
    I.engine_is_ik2 = info.count("engine_kind") && info.at("engine_kind") == "ik2";
    I.n_ctx = I.engine.max_context() > 0 ? I.engine.max_context() : params.n_ctx;
    if (I.n_ctx <= 0) {
        err = "the engine did not report its context size and -c was not given";
        return false;
    }
    if (!I.engine.can_stop()) {
        LOG_WRN("%s", "the engine does not honour STOP: a cancelled request runs to its end\n");
    }
    for (const auto & kv : I.engine.info()) {
        LOG_INF("engine info: %s=%s\n", kv.first.c_str(), kv.second.c_str());
    }
    LOG_INF("engine ready: context %lld tokens, model %s\n", I.n_ctx, I.model_name.c_str());

    I.queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
        return impl->process_new_task(std::move(task), is_yielding);
    });
    I.queue_tasks.on_update_slots([this]() {
        impl->update_slots();
    });
    if (!I.swap_worker.empty() && I.mctx != nullptr) {
        // the queue runs update_slots only after a task: wake it while the GPU encoder is past its idle time
        I.swap_timer = std::thread([impl = impl.get()]() {
            while (!impl->stopping) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (impl->swap_is_up && Engine::now_ms() - impl->swap_last_ms.load() >= (int64_t) impl->swap_idle_s * 1000) {
                    server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                    task.id = impl->queue_tasks.get_new_id();
                    impl->queue_tasks.post(std::move(task));
                }
            }
        });
        I.swap_timer.detach(); // (it only sleeps and posts; terminate() sets `stopping`)
    }
    // Register CLI --control-vector presets and validate --default-control-vector fail-closed at startup.
    for (const auto & kv : I.startup_cvecs) {
        RegisteredCvec meta;
        std::string cerr;
        if (!I.register_cvec_on_queue(kv.first, kv.second, /* owned_file */ false, meta, cerr)) {
            err = "failed to load --control-vector '" + kv.first + "=" + kv.second + "': " + cerr;
            return false;
        }
        LOG_INF("control vector registered: name=%s mode=%s spec=v%d rank=%d layers=%zu digest=%s\n",
                meta.name.c_str(), meta.mode.c_str(), meta.spec_version, meta.rank,
                meta.layers.size(), meta.runtime_digest.c_str());
    }
    if (!I.default_cvec_name.empty()) {
        CvecRequestRef ref;
        std::string cerr;
        if (!I.resolve_cvec_spec(I.default_cvec_name, ref, cerr)) {
            err = "--default-control-vector '" + I.default_cvec_name + "' invalid: " + cerr;
            return false;
        }
        LOG_INF("default control vector active for OpenAI routes: %s\n", I.default_cvec_name.c_str());
    }
    if (!I.startup_cvecs.empty()) {
        // Leave engine synced to stock until a request asks for steering.
        std::string cerr;
        I.ensure_engine_cvec_on_queue(std::nullopt, cerr);
    }
    I.metrics.init();
    return true;
}

void strata_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void strata_context::stop_loop() {
    impl->stopping.store(true);
    impl->queue_tasks.terminate();
    impl->drain_admin_commands(true);
}

void strata_context::terminate() {
    impl->stopping = true;
    if (impl->worker) {
        impl->worker->quit();
        impl->worker.reset();
    }
    {
        std::lock_guard<std::mutex> lk(impl->cvec_reg_mu);
        for (const auto & kv : impl->cvec_registry) {
            if (kv.second.owned_file) {
                remove_file_quiet(kv.second.file_path);
            }
        }
        impl->cvec_registry.clear();
    }
    impl->engine.quit();
    if (impl->mctx) {
        mtmd_free(impl->mctx);
        impl->mctx = nullptr;
    }
    if (impl->model) {
        llama_model_free(impl->model);
        impl->model = nullptr;
    }
}

bool strata_context::engine_exited(std::string & why) {
    if (impl->engine_dead) {
        why = "the engine closed its output";
        return true;
    }
    return impl->engine.reap_exit(why);
}

bool strata_context::engine_alive() const {
    return impl->engine.alive() && !impl->engine_dead;
}

long long strata_context::n_ctx() const {
    return impl->n_ctx;
}

void strata_context::init_routes(server_http_context & http) {
    strata_context_impl * I = impl.get();

    auto get_health = [I](const server_http_req &) {
        auto res = I->create_response();
        if (!I->engine.alive() || I->engine_dead) {
            res->error(format_error_response("the engine is not running", ERROR_TYPE_UNAVAILABLE));
            return res;
        }
        // llama.cpp's shape ("status") plus the fields upstream PolyStrata clients (tools/strata_bench.py,
        // its is_strata / wait_ready) look for: "service" and "loaded". The engine only serves once loaded.
        res->ok({{"status", "ok"}, {"busy", I->slot.active()},
                 {"service", "strata"}, {"loaded", true},
                 {"model", I->model_name}, {"max_context", I->n_ctx}});
        return res;
    };

    auto get_models = [I](const server_http_req &) {
        auto res = I->create_response();
        json arr = json::array();
        const json base_info = I->model_info_json();
        arr.push_back(base_info);
        {
            std::lock_guard<std::mutex> lk(I->cvec_reg_mu);
            for (const auto & kv : I->cvec_registry) {
                json alias_info = base_info;
                alias_info["id"] = I->model_name + "@" + kv.first;
                arr.push_back(std::move(alias_info));
            }
            if (!I->default_cvec_name.empty()) {
                json stock_info = base_info;
                stock_info["id"] = I->model_name + "@stock";
                arr.push_back(std::move(stock_info));
            }
        }
        res->ok(json {
            {"object", "list"},
            {"data", std::move(arr)},
        });
        return res;
    };

    auto get_props = [I](const server_http_req &) {
        auto res = I->create_response();
        json caps = json::object();
        for (const auto & kv : I->chat_caps) {
            caps[kv.first] = kv.second;
        }
        std::string kv_quant = "fp16";
        for (size_t i = 0; i < I->engine_args.size(); ++i) {
            if (I->engine_args[i] == "--kv" && i + 1 < I->engine_args.size()) {
                kv_quant = I->engine_args[i + 1];
            }
        }
        res->ok(json {
            {"default_generation_settings", {{"n_ctx", I->n_ctx}}},
            {"total_slots", 1},
            {"model_path", I->model_path},
            {"model_alias", I->model_name},
            {"modalities", {{"vision", I->chat_params.allow_image}, {"audio", false}}},
            {"chat_template", common_chat_templates_source(I->chat_params.tmpls.get())},
            {"chat_template_caps", caps},
            {"build_info", std::string(llama_build_info())},
            {"engine", I->engine_name()},
            {"kv_cache_quant", kv_quant},
            {"control_vector_api", !I->engine_is_poly && !I->engine_is_hy4 && !I->engine_is_ik2 && !I->engine_is_inkling_metal},
            {"inspect_api", !I->engine_is_poly && !I->engine_is_hy4 && !I->engine_is_ik2 && !I->engine_is_inkling_metal},
        });
        return res;
    };

    // a control token's text inside a message stays text (literals.hpp): marked before the template renders,
    // unmarked after, and the spans it covered are tokenized as text
    auto parse_chat = [I](json & body, std::vector<raw_buffer> & files, std::vector<std::pair<size_t, size_t>> & plain) {
        if (I->engine_is_hy4) {
            auto kwargs = body.value("chat_template_kwargs", json::object());
            std::string effort = json_value(body, "reasoning_effort", json_value(kwargs, "reasoning_effort", std::string()));
            if (!kwargs.value("enable_thinking", true)) effort = "no_think";
            if (!effort.empty()) {
                body["reasoning_effort"] = hy4_effort(effort);
                body["chat_template_kwargs"]["enable_thinking"] = body["reasoning_effort"] != "no_think";
            }
        }
        bool marked = false;
        if (body.contains("messages")) {
            json * tools = body.contains("tools") ? &body.at("tools") : nullptr;
            marked = I->literals.mark_request(body.at("messages"), tools);
        }
        // The generic server translates effort "none" into enable_thinking=false.
        // Inkling's template reads the effort itself and renders it as level zero.
        const bool no_thinking = I->inkling_chat &&
            strata_frontend::prepare_inkling_chat(body, I->params.default_template_kwargs);
        json data = oaicompat_chat_params_parse(body, I->chat_params, files);
        if (I->inkling_chat && !I->params.force_pure_content_parser) {
            auto tools = body.value("tools", json::array());
            if (body.value("tool_choice", json("auto")) == "none") tools.clear();
            auto format = body.contains("reasoning_format")
                ? common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>())
                : I->chat_params.reasoning_format;
            strata_frontend::inkling_chat_parser(data, tools, format != COMMON_REASONING_FORMAT_NONE);
            // Open the text block for effort zero. With tools the first block may be a call.
            if (no_thinking && tools.empty() && data.value("generation_prompt", std::string()).empty() &&
                body.value("add_generation_prompt", true)) {
                const std::string prefix = "<|message_model|><|content_text|>";
                data["prompt"] = data.at("prompt").get<std::string>() + prefix;
                data["generation_prompt"] = prefix;
            }
        }
        if (marked) {
            std::string prompt = data.at("prompt").get<std::string>();
            plain = I->literals.unmark(prompt);
            data["prompt"] = std::move(prompt);
            SRV_INF("%zu control-token texts inside the messages are sent as text\n", plain.size());
        }
        return data;
    };

    auto post_chat_completions = [I, parse_chat](const server_http_req & req) {
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        std::optional<CvecRequestRef> want_cvec;
        std::string stripped_model, cerr;
        bool aliased = false;
        if (!I->resolve_request_cvec(body, want_cvec, stripped_model, aliased, cerr)) {
            auto res = I->create_response();
            res->error(format_error_response(cerr, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (aliased) body["model"] = stripped_model;
        body.erase("control_vector");
        json body_parsed = parse_chat(body, files, plain);
        return I->handle_completions(req, body_parsed, files, TASK_RESPONSE_TYPE_OAI_CHAT, plain, std::move(want_cvec));
    };

    auto post_completions_oai = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        std::optional<CvecRequestRef> want_cvec;
        std::string stripped_model, cerr;
        bool aliased = false;
        if (!I->resolve_request_cvec(body, want_cvec, stripped_model, aliased, cerr)) {
            auto res = I->create_response();
            res->error(format_error_response(cerr, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (aliased) body["model"] = stripped_model;
        body.erase("control_vector");
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_OAI_CMPL, {}, std::move(want_cvec));
    };

    auto post_completions = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        const json body = json::parse(req.body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_NONE);
    };

    auto post_apply_template = [I, parse_chat](const server_http_req & req) {
        auto res = I->create_response();
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        json data = parse_chat(body, files, plain);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    auto post_tokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special   = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces   = json_value(body, "with_pieces", false);
            llama_tokens tokens = tokenize_mixed(I->vocab, body.at("content"), add_special, parse_special);
            if (with_pieces) {
                for (const auto & token : tokens) {
                    std::string piece = common_token_to_piece(I->vocab, token);
                    json piece_json;
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }
                    tokens_response.push_back({{"id", token}, {"piece", piece_json}});
                }
            } else {
                tokens_response = tokens;
            }
        }
        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    auto post_detokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(I->vocab, tokens);
        }
        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    // ---- Control vector hot-swap (Tier 1) and diagnostic inspection (Tier 2) ------------------------------------
    auto resolve_inspect_tokens = [I, parse_chat](const json & body, std::vector<int32_t> & ids, std::string & err) -> bool {
        ids.clear();
        if (body.contains("token_ids") && body.at("token_ids").is_array()) {
            for (const auto & v : body.at("token_ids")) {
                ids.push_back(v.get<int32_t>());
            }
        } else if (body.contains("messages")) {
            json tmp = body;
            std::vector<raw_buffer> files;
            std::vector<std::pair<size_t, size_t>> plain;
            json data = parse_chat(tmp, files, plain);
            const std::string prompt = data.at("prompt").get<std::string>();
            if (!plain.empty()) {
                ids = I->tokenize_prompt(prompt, plain, files).get_text_tokens();
            } else {
                ids = tokenize_mixed(I->vocab, json(prompt), /* add_special */ true, /* parse_special */ true);
            }
        } else if (body.contains("prompt")) {
            const bool add_special   = json_value(body, "add_special", true);
            const bool parse_special = json_value(body, "parse_special", true);
            ids = tokenize_mixed(I->vocab, body.at("prompt"), add_special, parse_special);
        } else {
            err = "expected one of 'token_ids', 'messages', or 'prompt'";
            return false;
        }
        if (ids.empty()) {
            err = "prompt tokenized to zero tokens";
            return false;
        }
        if ((long long) ids.size() > I->n_ctx) {
            err = "prompt length exceeds max_context";
            return false;
        }
        return true;
    };

    auto join_i32_csv = [](const std::vector<int32_t> & xs) -> std::string {
        std::string s;
        s.reserve(xs.size() * 7);
        for (size_t i = 0; i < xs.size(); ++i) {
            if (i) s.push_back(',');
            s += std::to_string(xs[i]);
        }
        return s;
    };

    auto format_spec_field = [](const json & body, const char * key, const char * def) -> std::string {
        if (!body.contains(key) || body.at(key).is_null()) return def;
        const json & v = body.at(key);
        if (v.is_string()) return v.get<std::string>();
        if (v.is_array()) {
            std::string s;
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) s.push_back(',');
                s += std::to_string(v[i].get<int64_t>());
            }
            return s.empty() ? def : s;
        }
        return def;
    };

    auto post_cvec_load = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::string path = json_value(body, "path", std::string());
        const std::string glp_b64 = json_value(body, "glp_base64", std::string());
        std::string tmp_path;
        struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup;

        if (!glp_b64.empty()) {
            std::vector<uint8_t> raw_glp;
            if (!base64_decode_bytes(glp_b64, raw_glp) || raw_glp.empty()) {
                res->error(format_error_response("invalid 'glp_base64' payload", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            std::FILE * tf = open_unique_temp_file("unbiased-strata-cvec-", tmp_path);
            if (tf == nullptr) {
                res->error(format_error_response("cannot create temporary control vector file", ERROR_TYPE_SERVER));
                return res;
            }
            const size_t wrote = std::fwrite(raw_glp.data(), 1, raw_glp.size(), tf);
            std::fclose(tf);
            cleanup.p = tmp_path;
            if (wrote != raw_glp.size()) {
                res->error(format_error_response("failed writing temporary control vector file", ERROR_TYPE_SERVER));
                return res;
            }
            path = tmp_path;
        }
        if (path.empty()) {
            res->error(format_error_response("missing required 'path' or 'glp_base64'", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (path.find('\n') != std::string::npos || path.find('\r') != std::string::npos) {
            res->error(format_error_response("control vector path must not contain newlines", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const double alpha = body.contains("alpha") && !body.at("alpha").is_null() ? body.at("alpha").get<double>() : -1.0;
        const std::string clamp = json_value(body, "clamp", std::string("-1"));
        std::ostringstream cmd;
        cmd << "CVEC_LOAD " << alpha << " " << clamp << " " << path;
        std::string reply, err;
        if (!I->run_admin_command(cmd.str(), "CVEC", reply, err, 60000)) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::istringstream iss(reply);
        std::string tag, status, digest, summary;
        iss >> tag >> status >> digest >> summary;
        res->ok(json{{"ok", true}, {"digest", digest}, {"summary", summary}, {"raw", reply}});
        return res;
    };

    auto post_cvec_unload = [I](const server_http_req &) {
        auto res = I->create_response();
        std::string reply, err;
        if (!I->run_admin_command("CVEC_CLEAR", "CVEC", reply, err, 60000)) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        res->ok(json{{"ok", true}, {"digest", "0"}, {"summary", "none"}});
        return res;
    };

    auto get_cvec_status = [I](const server_http_req &) {
        auto res = I->create_response();
        std::string reply, err;
        if (!I->run_admin_command("CVEC_STATUS", "CVEC", reply, err, 30000)) {
            res->error(format_error_response(err, ERROR_TYPE_UNAVAILABLE));
            return res;
        }
        std::istringstream iss(reply);
        std::string tag, digest, summary;
        int on = 0;
        iss >> tag >> on >> digest >> summary;
        res->ok(json{{"enabled", on != 0}, {"digest", digest}, {"summary", summary}});
        return res;
    };

    auto post_inspect_activations = [I, resolve_inspect_tokens, join_i32_csv, format_spec_field](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::vector<int32_t> ids;
        std::string err;
        if (!resolve_inspect_tokens(body, ids, err)) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const int apply_cvec = json_value(body, "apply_control_vector", false) ? 1 : 0;
        const std::string layers_spec = format_spec_field(body, "layers", "all");
        const std::string pos_spec    = format_spec_field(body, "positions", "-1");

        std::string tmp_path;
        std::FILE * tf = open_unique_temp_file("unbiased-strata-acts-", tmp_path);
        if (tf == nullptr) {
            res->error(format_error_response("cannot create temporary activation file", ERROR_TYPE_SERVER));
            return res;
        }
        std::fclose(tf);
        struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup{tmp_path};

        const std::string cmd = "INSPECT_ACTS " + std::to_string(apply_cvec) + " " + layers_spec + " " +
                                pos_spec + " " + tmp_path + " | " + join_i32_csv(ids);
        std::string reply;
        if (!I->run_admin_command(cmd, "INSPECT", reply, err, 300000)) {
            res->error(format_error_response(err, ERROR_TYPE_SERVER));
            return res;
        }

        std::ifstream in(tmp_path, std::ios::binary);
        char magic[4] = {};
        uint32_t hdr[5] = {};
        if (!in.read(magic, 4) || std::memcmp(magic, "SACT", 4) != 0 ||
            !in.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
            res->error(format_error_response("malformed SACT file from engine", ERROR_TYPE_SERVER));
            return res;
        }
        const uint32_t n_layers = hdr[1], n_pos = hdr[2], hc = hdr[3], n_embd = hdr[4];
        std::vector<int32_t> layers(n_layers), positions(n_pos);
        if (n_layers && !in.read(reinterpret_cast<char *>(layers.data()), (std::streamsize) (n_layers * 4))) {
            res->error(format_error_response("truncated SACT layers", ERROR_TYPE_SERVER));
            return res;
        }
        if (n_pos && !in.read(reinterpret_cast<char *>(positions.data()), (std::streamsize) (n_pos * 4))) {
            res->error(format_error_response("truncated SACT positions", ERROR_TYPE_SERVER));
            return res;
        }
        const size_t n_bytes = (size_t) n_layers * (size_t) n_pos * (size_t) hc * (size_t) n_embd * sizeof(float);
        std::vector<uint8_t> raw(n_bytes);
        if (n_bytes && !in.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) n_bytes)) {
            res->error(format_error_response("truncated SACT payload", ERROR_TYPE_SERVER));
            return res;
        }
        res->ok(json{
            {"format", "sact_v1"},
            {"dtype", "float32"},
            {"n_tokens", ids.size()},
            {"token_ids", ids},
            {"layers", layers},
            {"positions", positions},
            {"hc", hc},
            {"n_embd", n_embd},
            {"shape", json::array({n_layers, n_pos, hc, n_embd})},
            {"data_b64", base64_encode_bytes(raw.data(), raw.size())},
        });
        return res;
    };

    auto post_inspect_logprobs = [I, resolve_inspect_tokens, join_i32_csv, format_spec_field](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::vector<int32_t> ids;
        std::string err;
        if (!resolve_inspect_tokens(body, ids, err)) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const int apply_cvec = json_value(body, "apply_control_vector", true) ? 1 : 0;
        const int top_k      = json_value(body, "top_k", 64);
        const std::string pos_spec = format_spec_field(body, "positions", "-1");
        const std::string tgt_spec = format_spec_field(body, "target_token_ids", "none");

        std::string tmp_path;
        std::FILE * tf = open_unique_temp_file("unbiased-strata-lps-", tmp_path);
        if (tf == nullptr) {
            res->error(format_error_response("cannot create temporary logprobs file", ERROR_TYPE_SERVER));
            return res;
        }
        std::fclose(tf);
        struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup{tmp_path};

        const std::string cmd = "INSPECT_LOGPROBS " + std::to_string(apply_cvec) + " " + std::to_string(top_k) + " " +
                                pos_spec + " " + tgt_spec + " " + tmp_path + " | " + join_i32_csv(ids);
        std::string reply;
        if (!I->run_admin_command(cmd, "INSPECT", reply, err, 300000)) {
            res->error(format_error_response(err, ERROR_TYPE_SERVER));
            return res;
        }

        std::ifstream in(tmp_path, std::ios::binary);
        char magic[4] = {};
        uint32_t hdr[5] = {};
        if (!in.read(magic, 4) || std::memcmp(magic, "SLGP", 4) != 0 ||
            !in.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
            res->error(format_error_response("malformed SLGP file from engine", ERROR_TYPE_SERVER));
            return res;
        }
        const uint32_t n_pos = hdr[1], eff_k = hdr[2], n_tgt = hdr[3], n_vocab = hdr[4];
        std::vector<int32_t> target_ids(n_tgt);
        if (n_tgt && !in.read(reinterpret_cast<char *>(target_ids.data()), (std::streamsize) (n_tgt * 4))) {
            res->error(format_error_response("truncated SLGP targets", ERROR_TYPE_SERVER));
            return res;
        }
        json pos_arr = json::array();
        std::vector<int32_t> tids(eff_k);
        std::vector<float> tlps(eff_k);
        std::vector<float> tgt_lps(n_tgt);
        for (uint32_t p = 0; p < n_pos; ++p) {
            int32_t pos = 0, next_tok = -1;
            float next_lp = 0.0f, logZ = 0.0f;
            if (!in.read(reinterpret_cast<char *>(&pos), 4) ||
                !in.read(reinterpret_cast<char *>(&next_tok), 4) ||
                !in.read(reinterpret_cast<char *>(&next_lp), 4) ||
                !in.read(reinterpret_cast<char *>(&logZ), 4)) {
                res->error(format_error_response("truncated SLGP row header", ERROR_TYPE_SERVER));
                return res;
            }
            if (eff_k && (!in.read(reinterpret_cast<char *>(tids.data()), (std::streamsize) (eff_k * 4)) ||
                          !in.read(reinterpret_cast<char *>(tlps.data()), (std::streamsize) (eff_k * 4)))) {
                res->error(format_error_response("truncated SLGP top_k", ERROR_TYPE_SERVER));
                return res;
            }
            if (n_tgt && !in.read(reinterpret_cast<char *>(tgt_lps.data()), (std::streamsize) (n_tgt * 4))) {
                res->error(format_error_response("truncated SLGP target_logps", ERROR_TYPE_SERVER));
                return res;
            }
            pos_arr.push_back(json{
                {"pos", pos},
                {"next_token_id", next_tok},
                {"next_token_logprob", next_lp},
                {"log_z", logZ},
                {"top_token_ids", tids},
                {"top_logprobs", tlps},
                {"target_logprobs", tgt_lps},
            });
        }
        res->ok(json{
            {"n_tokens", ids.size()},
            {"n_vocab", n_vocab},
            {"token_ids", ids},
            {"target_token_ids", target_ids},
            {"positions", std::move(pos_arr)},
        });
        return res;
    };

    // ---- Native Hademarus Protocol v1 (Tier 1 + Tier 2) under /v1/* ---------------------------------------------
    auto get_control_vectors = [I](const server_http_req &) {
        auto res = I->create_response();
        json arr = json::array();
        json def_val = nullptr;
        {
            std::lock_guard<std::mutex> lk(I->cvec_reg_mu);
            if (!I->default_cvec_name.empty()) def_val = I->default_cvec_name;
            for (const auto & kv : I->cvec_registry) {
                const auto & c = kv.second;
                arr.push_back(json{
                    {"name", c.name},
                    {"model_alias", I->model_name + "@" + c.name},
                    {"layout", c.layout},
                    {"mode", c.mode},
                    {"spec_version", c.spec_version},
                    {"rank", c.rank},
                    {"hook_point", c.hook_point},
                    {"alpha_default", c.alpha_default},
                    {"layers", c.layers},
                    {"content_sha256", c.content_sha256},
                    {"runtime_digest", c.runtime_digest},
                    {"provenance_warnings", c.provenance_warnings},
                });
            }
        }
        res->ok(json{
            {"default_control_vector", def_val},
            {"control_vectors", std::move(arr)},
        });
        return res;
    };

    auto ensure_diag_geometry = [I](int & num_layers, int & hidden_size, int & num_streams, std::string & err) -> bool {
        {
            std::lock_guard<std::mutex> lk(I->diag_geom_mu);
            if (I->diag_geom_ready) {
                num_layers = I->diag_num_layers;
                hidden_size = I->diag_hidden_size;
                num_streams = I->diag_num_streams;
                return true;
            }
        }
        std::string tmp_path;
        std::FILE * tf = open_unique_temp_file("unbiased-strata-geom-", tmp_path);
        if (tf == nullptr) {
            err = "cannot create temporary geometry probe file";
            return false;
        }
        std::fclose(tf);
        struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup{tmp_path};

        std::string reply;
        const std::string cmd = "INSPECT_ACTS 0 all -1 " + tmp_path + " | 1";
        if (!I->run_admin_command(cmd, "INSPECT", reply, err, 120000)) {
            return false;
        }
        std::ifstream in(tmp_path, std::ios::binary);
        char magic[4] = {};
        uint32_t hdr[5] = {};
        if (!in.read(magic, 4) || std::memcmp(magic, "SACT", 4) != 0 ||
            !in.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
            err = "malformed SACT header while probing model geometry";
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(I->diag_geom_mu);
            I->diag_num_layers  = (int) hdr[1];
            I->diag_num_streams = (int) hdr[3];
            I->diag_hidden_size = (int) hdr[4];
            I->diag_geom_ready  = true;
            num_layers  = I->diag_num_layers;
            hidden_size = I->diag_hidden_size;
            num_streams = I->diag_num_streams;
        }
        return true;
    };

    auto get_diagnostics_info = [I, ensure_diag_geometry](const server_http_req &) {
        auto res = I->create_response();
        int num_layers = 0, hidden_size = 0, num_streams = 1;
        std::string err;
        if (!ensure_diag_geometry(num_layers, hidden_size, num_streams, err)) {
            res->error(format_error_response(err, ERROR_TYPE_SERVER));
            return res;
        }
        std::string kv_quant = "fp16";
        for (size_t i = 0; i < I->engine_args.size(); ++i) {
            if (I->engine_args[i] == "--kv" && i + 1 < I->engine_args.size()) {
                kv_quant = I->engine_args[i + 1];
            }
        }
        const std::string tmpl = common_chat_templates_source(I->chat_params.tmpls.get());
        const std::string tmpl_sha = tmpl.empty() ? std::string() : sha256_hex(tmpl.data(), tmpl.size());
        const std::string q_sha = I->model_path.empty()
            ? std::string("unknown")
            : sha256_hex(I->model_path.data(), I->model_path.size());
        const std::string q_spec = I->model_path.empty()
            ? std::string("unknown")
            : std::filesystem::path(I->model_path).filename().string();
        json stream_modes = num_streams > 1
            ? json::array({"concat", "mean", "per_stream", "single"})
            : json::array({"single"});
        res->ok(json{
            {"protocol_version", 1},
            {"engine", "unbiased-strata"},
            {"engine_version", std::string(llama_build_info()).substr(0, 64)},
            {"server", "unbiased-strata"},
            {"model_id", I->model_name},
            {"quant_sha256", q_sha},
            {"quant_spec", q_spec},
            {"num_layers", num_layers},
            {"hidden_size", hidden_size},
            {"num_streams", num_streams},
            {"kv_cache_quant", kv_quant},
            {"context_length", I->n_ctx},
            {"supported_sites", json::array({
                "residual_stream_post_layer",
                "attn_out_pre_residual",
                "ffn_out_pre_residual",
                "router_logits",
            })},
            {"supported_stream_modes", stream_modes},
            {"chat_template_sha256", tmpl_sha},
            {"chat_template", tmpl},
            {"reasoning_tags", json::array({"<think>", "</think>"})},
        });
        return res;
    };

    auto post_diagnostics_cvec_register = [I](const server_http_req & req) {
        auto res = I->create_response();
        std::string name = req.get_param("name");
        if (name.empty()) {
            for (const auto & h : req.headers) {
                std::string k = h.first;
                std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                if (k == "x-control-vector-name") {
                    name = h.second;
                    break;
                }
            }
        }
        const uint8_t * raw_ptr = nullptr;
        size_t raw_len = 0;
        if (!req.files.empty()) {
            auto fit = req.files.find("file");
            if (fit == req.files.end()) {
                res->error(format_error_response("missing 'file' part in multipart upload", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (name.empty()) {
                auto nit = req.files.find("name");
                if (nit != req.files.end()) {
                    name.assign(reinterpret_cast<const char *>(nit->second.data.data()), nit->second.data.size());
                }
            }
            raw_ptr = fit->second.data.data();
            raw_len = fit->second.data.size();
        } else {
            raw_ptr = reinterpret_cast<const uint8_t *>(req.body.data());
            raw_len = req.body.size();
        }
        if (name.empty()) {
            res->error(format_error_response("missing control vector 'name' parameter", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (raw_ptr == nullptr || raw_len == 0) {
            res->error(format_error_response("empty control vector payload", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string tmp_path;
        std::FILE * tf = open_unique_temp_file("unbiased-strata-reg-", tmp_path);
        if (tf == nullptr) {
            res->error(format_error_response("cannot create temporary control vector file", ERROR_TYPE_SERVER));
            return res;
        }
        const size_t wrote = std::fwrite(raw_ptr, 1, raw_len, tf);
        std::fclose(tf);
        if (wrote != raw_len) {
            remove_file_quiet(tmp_path);
            res->error(format_error_response("failed writing temporary control vector file", ERROR_TYPE_SERVER));
            return res;
        }

        RegisteredCvec meta;
        std::string err;
        const bool ok = I->run_on_queue_thread([I, &name, &tmp_path, &meta](std::string & qerr) {
            return I->register_cvec_on_queue(name, tmp_path, /* owned_file */ true, meta, qerr);
        }, err);
        if (!ok) {
            res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        res->ok(json{
            {"name", meta.name},
            {"content_sha256", meta.content_sha256},
            {"runtime_digest", meta.runtime_digest},
            {"layers", meta.layers},
            {"cache_isolated", true},
            {"provenance_warnings", meta.provenance_warnings},
        });
        return res;
    };

    auto delete_diagnostics_cvec = [I](const server_http_req & req) {
        auto res = I->create_response();
        const std::string name = req.get_param("name");
        if (name.empty()) {
            res->error(format_error_response("missing control vector name", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::string owned_to_remove;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(I->cvec_reg_mu);
            auto it = I->cvec_registry.find(name);
            if (it != I->cvec_registry.end()) {
                found = true;
                if (it->second.owned_file) owned_to_remove = it->second.file_path;
                I->cvec_registry.erase(it);
            }
        }
        if (!found) {
            res->error(format_error_response("control vector '" + name + "' not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        std::string err;
        I->run_on_queue_thread([I, &name](std::string & qerr) {
            if (I->active_cvec_key.rfind(name + "@", 0) == 0 || I->active_cvec_key.rfind(name + ":", 0) == 0) {
                I->ensure_engine_cvec_on_queue(std::nullopt, qerr);
            }
            return true;
        }, err);
        if (!owned_to_remove.empty()) remove_file_quiet(owned_to_remove);
        res->ok(json{{"deleted", true}});
        return res;
    };

    auto post_diagnostics_capture = [I, join_i32_csv](const server_http_req & req) {
        auto res = I->create_response();
        const auto t0 = std::chrono::steady_clock::now();
        const json body = json::parse(req.body);
        if (!body.contains("prompts") || !body.at("prompts").is_array() || body.at("prompts").empty()) {
            res->error(format_error_response("prompts must be a non-empty list", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const bool tokenized = json_value(body, "tokenized", false);
        std::vector<std::pair<std::string, int>> req_sites;
        if (body.contains("sites") && body.at("sites").is_array() && !body.at("sites").empty()) {
            for (const auto & sv : body.at("sites")) {
                const std::string sn = sv.get<std::string>();
                int sid = -1;
                if (sn == "residual_stream_post_layer") sid = 0;
                else if (sn == "attn_out_pre_residual") sid = 1;
                else if (sn == "ffn_out_pre_residual") sid = 2;
                else if (sn == "router_logits") sid = 3;
                if (sid < 0) {
                    res->error(format_error_response("unsupported hook site '" + sn + "'", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                req_sites.emplace_back(sn, sid);
            }
        } else {
            req_sites.emplace_back("residual_stream_post_layer", 0);
        }
        const std::string stream_mode = json_value(body, "stream_mode", std::string("mean"));
        if (stream_mode != "concat" && stream_mode != "mean" && stream_mode != "per_stream" && stream_mode != "single") {
            res->error(format_error_response("unsupported stream_mode '" + stream_mode + "'", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        std::string layers_spec = "all";
        if (body.contains("layers") && body.at("layers").is_array() && !body.at("layers").empty()) {
            std::vector<int32_t> ls;
            for (const auto & v : body.at("layers")) ls.push_back(v.get<int32_t>());
            layers_spec = join_i32_csv(ls);
        }

        // Diagnostics endpoints NEVER inherit default_control_vector!
        std::optional<CvecRequestRef> want_cvec;
        if (body.contains("control_vector") && !body.at("control_vector").is_null()) {
            if (!body.at("control_vector").is_string() || body.at("control_vector").get<std::string>().empty()) {
                res->error(format_error_response("control_vector must be a non-empty string or null", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            CvecRequestRef ref;
            std::string cerr;
            if (!I->resolve_cvec_spec(body.at("control_vector").get<std::string>(), ref, cerr)) {
                res->error(format_error_response(cerr, ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            want_cvec = std::move(ref);
        }

        std::vector<SafetensorsEntry> entries;
        json token_counts = json::array();
        std::string pos_meta_str = "last_prompt_token";
        const json pos_val = body.contains("position") ? body.at("position") : json("last_prompt_token");
        if (pos_val.is_string()) pos_meta_str = pos_val.get<std::string>();
        else if (pos_val.is_number_integer()) pos_meta_str = std::to_string(pos_val.get<int64_t>());

        const auto & prompts_arr = body.at("prompts");
        for (size_t p_idx = 0; p_idx < prompts_arr.size(); ++p_idx) {
            std::vector<int32_t> ids;
            if (tokenized) {
                const json tok_j = prompts_arr[p_idx].is_string()
                    ? json::parse(prompts_arr[p_idx].get<std::string>())
                    : prompts_arr[p_idx];
                if (!tok_j.is_array()) {
                    res->error(format_error_response("tokenized prompt must be a JSON int array", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                for (const auto & v : tok_j) ids.push_back(v.get<int32_t>());
            } else {
                ids = tokenize_mixed(I->vocab, prompts_arr[p_idx], /* add_special */ true, /* parse_special */ true);
            }
            if (ids.empty()) {
                res->error(format_error_response("prompt tokenized to zero tokens", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if ((long long) ids.size() > I->n_ctx) {
                res->error(format_error_response("prompt length exceeds context_length", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const int n_tok = (int) ids.size();
            token_counts.push_back(n_tok);

            bool single_pos = false;
            std::string pos_spec = "-1";
            if (pos_val.is_number_integer()) {
                int idx = (int) pos_val.get<int64_t>();
                if (idx < 0) idx = n_tok + idx;
                idx = std::max(0, std::min(n_tok - 1, idx));
                pos_spec = std::to_string(idx);
                single_pos = true;
            } else if (pos_val.is_string()) {
                const std::string ps = pos_val.get<std::string>();
                if (ps == "last" || ps == "last_prompt_token") {
                    pos_spec = "-1";
                    single_pos = true;
                } else if (ps == "all") {
                    pos_spec = "all";
                    single_pos = false;
                } else if (ps.rfind("sample_", 0) == 0) {
                    const int k_req = std::max(1, std::atoi(ps.substr(7).c_str()));
                    const int k = std::min(k_req, n_tok);
                    std::set<int32_t> picked;
                    if (k == 1) {
                        picked.insert(0);
                    } else {
                        for (int i = 0; i < k; ++i) {
                            const int idx = (int) ((double) i * (double) (n_tok - 1) / (double) (k - 1));
                            picked.insert(idx);
                        }
                    }
                    std::vector<int32_t> pv(picked.begin(), picked.end());
                    pos_spec = join_i32_csv(pv);
                    single_pos = false;
                } else {
                    res->error(format_error_response("unsupported capture position '" + ps + "'", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
            } else {
                single_pos = true;
            }

            for (const auto & [site_name, site_id] : req_sites) {
                std::string tmp_path;
                std::FILE * tf = open_unique_temp_file("unbiased-strata-cap-", tmp_path);
                if (tf == nullptr) {
                    res->error(format_error_response("cannot create temporary capture file", ERROR_TYPE_SERVER));
                    return res;
                }
                std::fclose(tf);
                struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup{tmp_path};

                const int apply_flag = want_cvec.has_value() ? 1 : 0;
                const std::string flag_arg = site_id == 0
                    ? std::to_string(apply_flag)
                    : (std::to_string(apply_flag) + ":" + std::to_string(site_id));
                const std::string cmd = "INSPECT_ACTS " + flag_arg + " " + layers_spec + " " +
                                        pos_spec + " " + tmp_path + " | " + join_i32_csv(ids);
                std::string err;
                const bool ok = I->run_on_queue_thread([I, &want_cvec, &cmd](std::string & qerr) {
                    if (!I->ensure_engine_cvec_on_queue(want_cvec, qerr)) return false;
                    std::string reply;
                    return I->engine.command(cmd, "INSPECT", reply, qerr, 300000);
                }, err);
                if (!ok) {
                    res->error(format_error_response(err, ERROR_TYPE_SERVER));
                    return res;
                }

                std::ifstream in(tmp_path, std::ios::binary);
                char magic[4] = {};
                uint32_t hdr[5] = {};
                if (!in.read(magic, 4) || std::memcmp(magic, "SACT", 4) != 0 ||
                    !in.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
                    res->error(format_error_response("malformed SACT file from engine", ERROR_TYPE_SERVER));
                    return res;
                }
                const uint32_t n_layers = hdr[1], n_pos = hdr[2], hc = hdr[3], n_embd = hdr[4];
                std::vector<int32_t> layers(n_layers), positions(n_pos);
                if (n_layers && !in.read(reinterpret_cast<char *>(layers.data()), (std::streamsize) (n_layers * 4))) {
                    res->error(format_error_response("truncated SACT layers", ERROR_TYPE_SERVER));
                    return res;
                }
                if (n_pos && !in.read(reinterpret_cast<char *>(positions.data()), (std::streamsize) (n_pos * 4))) {
                    res->error(format_error_response("truncated SACT positions", ERROR_TYPE_SERVER));
                    return res;
                }
                const size_t total_f = (size_t) n_layers * (size_t) n_pos * (size_t) hc * (size_t) n_embd;
                std::vector<float> buf(total_f);
                if (total_f && !in.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) (total_f * sizeof(float)))) {
                    res->error(format_error_response("truncated SACT payload", ERROR_TYPE_SERVER));
                    return res;
                }

                for (uint32_t li = 0; li < n_layers; ++li) {
                    SafetensorsEntry e;
                    e.name = "p" + std::to_string(p_idx) + ".layer." + std::to_string(layers[li]) + "." + site_name;
                    const float * lptr = buf.data() + (size_t) li * (size_t) n_pos * (size_t) hc * (size_t) n_embd;
                    if (site_id != 0) {
                        const size_t w = (size_t) n_embd;
                        e.shape = single_pos ? std::vector<size_t>{w} : std::vector<size_t>{(size_t) n_pos, w};
                        e.data.assign(lptr, lptr + (size_t) n_pos * w);
                    } else if (stream_mode == "concat") {
                        const size_t w = (size_t) hc * (size_t) n_embd;
                        e.shape = single_pos ? std::vector<size_t>{w} : std::vector<size_t>{(size_t) n_pos, w};
                        e.data.assign(lptr, lptr + (size_t) n_pos * w);
                    } else if (stream_mode == "per_stream") {
                        e.shape = single_pos
                            ? std::vector<size_t>{(size_t) hc, (size_t) n_embd}
                            : std::vector<size_t>{(size_t) n_pos, (size_t) hc, (size_t) n_embd};
                        e.data.assign(lptr, lptr + (size_t) n_pos * (size_t) hc * (size_t) n_embd);
                    } else if (stream_mode == "single") {
                        e.shape = single_pos ? std::vector<size_t>{(size_t) n_embd} : std::vector<size_t>{(size_t) n_pos, (size_t) n_embd};
                        e.data.resize((size_t) n_pos * (size_t) n_embd);
                        for (uint32_t pi = 0; pi < n_pos; ++pi) {
                            const float * src_p = lptr + (size_t) pi * (size_t) hc * (size_t) n_embd;
                            std::memcpy(e.data.data() + (size_t) pi * (size_t) n_embd, src_p, (size_t) n_embd * sizeof(float));
                        }
                    } else { // mean
                        e.shape = single_pos ? std::vector<size_t>{(size_t) n_embd} : std::vector<size_t>{(size_t) n_pos, (size_t) n_embd};
                        e.data.resize((size_t) n_pos * (size_t) n_embd, 0.0f);
                        const double inv_hc = 1.0 / (double) std::max<uint32_t>(1, hc);
                        for (uint32_t pi = 0; pi < n_pos; ++pi) {
                            const float * src_p = lptr + (size_t) pi * (size_t) hc * (size_t) n_embd;
                            float * dst_p = e.data.data() + (size_t) pi * (size_t) n_embd;
                            for (uint32_t d = 0; d < n_embd; ++d) {
                                double acc = 0.0;
                                for (uint32_t s = 0; s < hc; ++s) acc += (double) src_p[(size_t) s * (size_t) n_embd + d];
                                dst_p[d] = (float) (acc * inv_hc);
                            }
                        }
                    }
                    entries.push_back(std::move(e));
                }
            }
        }

        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::string kv_quant = "fp16";
        for (size_t i = 0; i < I->engine_args.size(); ++i) {
            if (I->engine_args[i] == "--kv" && i + 1 < I->engine_args.size()) kv_quant = I->engine_args[i + 1];
        }
        const std::string q_sha = I->model_path.empty()
            ? std::string("unknown")
            : sha256_hex(I->model_path.data(), I->model_path.size());
        const json st_meta = {
            {"quant_sha256", q_sha},
            {"kv_cache_quant", kv_quant},
            {"stream_mode", stream_mode},
            {"position", pos_meta_str},
            {"token_counts", token_counts.dump()},
            {"elapsed_ms", std::to_string(elapsed_ms)},
        };
        res->status = 200;
        res->content_type = "application/octet-stream";
        res->data = encode_safetensors_binary(entries, st_meta);
        return res;
    };

    auto post_diagnostics_logprobs = [I, join_i32_csv](const server_http_req & req) {
        auto res = I->create_response();
        const auto t0 = std::chrono::steady_clock::now();
        const json body = json::parse(req.body);
        if (!body.contains("prompt") || !body.at("prompt").is_string() || body.at("prompt").get<std::string>().empty()) {
            res->error(format_error_response("prompt must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const std::string prompt_str = body.at("prompt").get<std::string>();
        const std::string cont_str = (body.contains("continuation") && body.at("continuation").is_string())
            ? body.at("continuation").get<std::string>()
            : std::string();
        const int top_k = std::max(1, json_value(body, "top_k", 64));
        const int max_positions = std::max(1, json_value(body, "max_positions", 50));
        const bool include_prompt_nll = json_value(body, "include_prompt_nll", false);

        // Diagnostics endpoints NEVER inherit default_control_vector!
        std::optional<CvecRequestRef> want_cvec;
        if (body.contains("control_vector") && !body.at("control_vector").is_null()) {
            if (!body.at("control_vector").is_string() || body.at("control_vector").get<std::string>().empty()) {
                res->error(format_error_response("control_vector must be a non-empty string or null", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            CvecRequestRef ref;
            std::string cerr;
            if (!I->resolve_cvec_spec(body.at("control_vector").get<std::string>(), ref, cerr)) {
                res->error(format_error_response(cerr, ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            want_cvec = std::move(ref);
        }

        std::vector<int32_t> p_ids = tokenize_mixed(I->vocab, json(prompt_str), /* add_special */ true, /* parse_special */ true);
        std::vector<int32_t> all_ids = p_ids;
        std::vector<int32_t> positions;
        if (!cont_str.empty()) {
            std::vector<int32_t> c_ids = tokenize_mixed(I->vocab, json(cont_str), /* add_special */ false, /* parse_special */ true);
            all_ids.insert(all_ids.end(), c_ids.begin(), c_ids.end());
            const int m = std::min((int) c_ids.size(), max_positions);
            if (!p_ids.empty() && m > 0) {
                for (int i = 0; i < m; ++i) positions.push_back((int32_t) ((int) p_ids.size() - 1 + i));
            }
        } else if (include_prompt_nll && p_ids.size() >= 2) {
            const int m = std::min((int) p_ids.size() - 1, max_positions);
            const int start = (int) p_ids.size() - 1 - m;
            for (int i = start; i < (int) p_ids.size() - 1; ++i) positions.push_back((int32_t) i);
        } else if (!p_ids.empty()) {
            positions.push_back((int32_t) (p_ids.size() - 1));
        }

        if (positions.empty()) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            res->ok(json{{"num_tokens", 0}, {"mean_nll", 0.0}, {"positions", json::array()}, {"elapsed_ms", elapsed_ms}});
            return res;
        }
        if ((long long) all_ids.size() > I->n_ctx) {
            res->error(format_error_response("prompt + continuation exceeds context_length", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::vector<int32_t>> req_targets;
        std::vector<int32_t> union_targets;
        std::unordered_map<int32_t, size_t> target_idx;
        if (body.contains("target_token_ids") && body.at("target_token_ids").is_array()) {
            for (const auto & row : body.at("target_token_ids")) {
                std::vector<int32_t> rvec;
                if (row.is_array()) {
                    for (const auto & tv : row) {
                        const int32_t tid = tv.get<int32_t>();
                        if (tid >= 0) {
                            rvec.push_back(tid);
                            if (target_idx.find(tid) == target_idx.end()) {
                                target_idx[tid] = union_targets.size();
                                union_targets.push_back(tid);
                            }
                        }
                    }
                }
                req_targets.push_back(std::move(rvec));
            }
        }

        std::string tmp_path;
        std::FILE * tf = open_unique_temp_file("unbiased-strata-dlp-", tmp_path);
        if (tf == nullptr) {
            res->error(format_error_response("cannot create temporary logprobs file", ERROR_TYPE_SERVER));
            return res;
        }
        std::fclose(tf);
        struct Cleanup { std::string p; ~Cleanup() { remove_file_quiet(p); } } cleanup{tmp_path};

        const int lp_prompt_end = (!cont_str.empty() || !include_prompt_nll)
                                      ? (int) std::max<size_t>(1, p_ids.size()) - 1
                                      : -1;
        const std::string cvec_arg = want_cvec.has_value()
                                         ? (std::string("1:") + std::to_string(lp_prompt_end))
                                         : std::string("0");
        const int eff_req_k = union_targets.empty() ? top_k : 0;
        const std::string pos_spec = join_i32_csv(positions);
        const std::string tgt_spec = union_targets.empty() ? std::string("none") : join_i32_csv(union_targets);
        const std::string cmd = "INSPECT_LOGPROBS " + cvec_arg + " " + std::to_string(eff_req_k) + " " +
                                pos_spec + " " + tgt_spec + " " + tmp_path + " | " + join_i32_csv(all_ids);
        std::string err;
        const bool ok = I->run_on_queue_thread([I, &want_cvec, &cmd](std::string & qerr) {
            if (!I->ensure_engine_cvec_on_queue(want_cvec, qerr)) return false;
            std::string reply;
            return I->engine.command(cmd, "INSPECT", reply, qerr, 300000);
        }, err);
        if (!ok) {
            res->error(format_error_response(err, ERROR_TYPE_SERVER));
            return res;
        }

        std::ifstream in(tmp_path, std::ios::binary);
        char magic[4] = {};
        uint32_t hdr[5] = {};
        if (!in.read(magic, 4) || std::memcmp(magic, "SLGP", 4) != 0 ||
            !in.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) {
            res->error(format_error_response("malformed SLGP file from engine", ERROR_TYPE_SERVER));
            return res;
        }
        const uint32_t n_pos = hdr[1], eff_k = hdr[2], n_tgt = hdr[3];
        std::vector<int32_t> target_ids(n_tgt);
        if (n_tgt && !in.read(reinterpret_cast<char *>(target_ids.data()), (std::streamsize) (n_tgt * 4))) {
            res->error(format_error_response("truncated SLGP targets", ERROR_TYPE_SERVER));
            return res;
        }
        std::unordered_map<int32_t, size_t> file_tgt_idx;
        for (size_t i = 0; i < target_ids.size(); ++i) file_tgt_idx[target_ids[i]] = i;

        json out_positions = json::array();
        std::vector<int32_t> tids(eff_k);
        std::vector<float> tlps(eff_k);
        std::vector<float> tgt_lps(n_tgt);
        double nll_sum = 0.0;
        int nll_count = 0;
        for (uint32_t pi = 0; pi < n_pos; ++pi) {
            int32_t pos = 0, next_tok = -1;
            float next_lp = 0.0f, logZ = 0.0f;
            if (!in.read(reinterpret_cast<char *>(&pos), 4) ||
                !in.read(reinterpret_cast<char *>(&next_tok), 4) ||
                !in.read(reinterpret_cast<char *>(&next_lp), 4) ||
                !in.read(reinterpret_cast<char *>(&logZ), 4)) {
                res->error(format_error_response("truncated SLGP row header", ERROR_TYPE_SERVER));
                return res;
            }
            if (eff_k && (!in.read(reinterpret_cast<char *>(tids.data()), (std::streamsize) (eff_k * 4)) ||
                          !in.read(reinterpret_cast<char *>(tlps.data()), (std::streamsize) (eff_k * 4)))) {
                res->error(format_error_response("truncated SLGP top_k", ERROR_TYPE_SERVER));
                return res;
            }
            if (n_tgt && !in.read(reinterpret_cast<char *>(tgt_lps.data()), (std::streamsize) (n_tgt * 4))) {
                res->error(format_error_response("truncated SLGP target_logps", ERROR_TYPE_SERVER));
                return res;
            }
            if (next_tok >= 0) {
                nll_sum += -(double) next_lp;
                ++nll_count;
            }
            json want_ids = json::array();
            json want_lps = json::array();
            if (!req_targets.empty()) {
                const auto & row_t = req_targets[std::min((size_t) pi, req_targets.size() - 1)];
                for (int32_t tid : row_t) {
                    auto it = file_tgt_idx.find(tid);
                    if (it != file_tgt_idx.end()) {
                        want_ids.push_back(tid);
                        want_lps.push_back((double) tgt_lps[it->second]);
                    }
                }
            } else {
                for (uint32_t k = 0; k < eff_k; ++k) {
                    want_ids.push_back(tids[k]);
                    want_lps.push_back((double) tlps[k]);
                }
            }
            // For KL0 (next_tok < 0), report argmax token_id and token_logprob from the scored distribution.
            int32_t rep_tok = next_tok;
            double rep_lp = (double) next_lp;
            if (rep_tok < 0 && !want_ids.empty()) {
                size_t best_i = 0;
                for (size_t i = 1; i < want_lps.size(); ++i) {
                    if (want_lps[i].get<double>() > want_lps[best_i].get<double>()) best_i = i;
                }
                rep_tok = want_ids[best_i].get<int32_t>();
                rep_lp = want_lps[best_i].get<double>();
            }
            out_positions.push_back(json{
                {"token_id", rep_tok},
                {"token_logprob", rep_lp},
                {"top_k_ids", std::move(want_ids)},
                {"top_k_logprobs", std::move(want_lps)},
            });
        }
        const double mean_nll = nll_count > 0 ? (nll_sum / (double) nll_count) : 0.0;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res->ok(json{
            {"num_tokens", nll_count > 0 ? nll_count : (int) out_positions.size()},
            {"mean_nll", mean_nll},
            {"positions", std::move(out_positions)},
            {"elapsed_ms", elapsed_ms},
        });
        return res;
    };

    http.get ("/v1/control_vectors",              ex_wrapper(get_control_vectors));
    http.get ("/v1/diagnostics/info",             ex_wrapper(get_diagnostics_info));
    http.post("/v1/diagnostics/control_vectors",  ex_wrapper(post_diagnostics_cvec_register));
    http.del ("/v1/diagnostics/control_vectors/:name", ex_wrapper(delete_diagnostics_cvec));
    http.post("/v1/diagnostics/capture",          ex_wrapper(post_diagnostics_capture));
    http.post("/v1/diagnostics/logprobs",         ex_wrapper(post_diagnostics_logprobs));

    http.get ("/health",                  ex_wrapper(get_health));
    http.get ("/v1/health",               ex_wrapper(get_health));
    http.get ("/props",                   ex_wrapper(get_props));
    http.get ("/models",                  ex_wrapper(get_models));
    http.get ("/v1/models",               ex_wrapper(get_models));
    http.post("/completion",              ex_wrapper(post_completions));
    http.post("/completions",             ex_wrapper(post_completions));
    http.post("/v1/completions",          ex_wrapper(post_completions_oai));
    http.post("/chat/completions",        ex_wrapper(post_chat_completions));
    http.post("/v1/chat/completions",     ex_wrapper(post_chat_completions));
    http.post("/tokenize",                ex_wrapper(post_tokenize));
    http.post("/detokenize",              ex_wrapper(post_detokenize));
    http.post("/apply-template",          ex_wrapper(post_apply_template));
    http.post("/v1/control_vector/load",  ex_wrapper(post_cvec_load));
    http.post("/v1/control_vector/unload",ex_wrapper(post_cvec_unload));
    http.get ("/v1/control_vector/status",ex_wrapper(get_cvec_status));
    http.post("/v1/inspect/activations",  ex_wrapper(post_inspect_activations));
    http.post("/v1/inspect/logprobs",     ex_wrapper(post_inspect_logprobs));
}
