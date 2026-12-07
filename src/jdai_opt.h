/*******************************************************************************/
/*! \file    jdai_opt.h
    \brief   The JData encoding settings of saved files (--jdata key=val,...), for jdai

    jdai (https://github.com/NeuroJSON/jdai, BSD-3-Clause; src/jdai/jdai.hpp, a single
    header generated with `tools/amalgamate.py --codecs lz4,labelac`) reads and writes the
    JSON / BJData containers and does the compression: zlib and gzip (deflated in parallel
    blocks, one standard stream), lz4 / lz4hc, labelac / slabelac (label volumes) and base64.
    It replaced nlohmann/json and mimamo's zlib here.

    `--jdata 'key=val,...'` (also as several --jdata options) sets, for the arrays of saved
    .jnii / .bnii / .jmsh / .bmsh files:
      zip=NAME     codec: zlib, gzip, lz4, lz4hc, slabelac, labelac, base64, none
                   (default: slabelac for label volumes, zlib for the rest)
      level=N      compression level (0: the codec's default)
      thread=N     threads (0: all cores, at most 8)
      chunk=0|auto|NxNxN  tiles of a saved array (0: one payload; the default, but
                   auto for slabelac / labelac: the tiles decode in parallel)
      index=0|1    save the tile offsets (BJData only)
      const=0|1    store tiles of one value as a number
      shuffle=0|-1|N  byte-shuffle before compressing (-1: by the element size)
      min=N        compress arrays of more than N elements (default 64: the small
                   header matrices stay plain)
      align=N      BJData: uncompressed arrays at a multiple of N bytes
    The ZLIBMT_THREADS and ZLIBMT_LEVEL environment variables of earlier releases still set
    the defaults of thread and level.

    Shared by siamize and trussnet (v2mesh); C++11 or later.
*/
/*******************************************************************************/

#ifndef JDAI_OPT_H
#define JDAI_OPT_H

#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "jdai/jdai.hpp"

namespace jdopt {

/** @brief The --jdata settings; the unset ones leave the caller's defaults */
struct Options {
    std::string zip;                     ///< codec; empty: the caller's default; "none": no compression
    int level = -1;                      ///< -1: unset
    int threads = -1;                    ///< -1: unset
    int shuffle = INT_MIN;               ///< INT_MIN: unset
    std::vector<std::uint64_t> chunks;   ///< tile shape (empty: one payload)
    bool chunk_auto = false;
    bool chunk_set = false;              ///< chunk= was given (else slabelac / labelac use auto)
    bool index = false;
    bool constant = false;
    long long min = -1;                  ///< -1: unset (the default, 64)
    int align = 0;
};

namespace detail {
inline int env_int(const char* name, int dflt) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::atoi(s) : dflt;
}
}  // namespace detail

/** @brief The settings of this process (filled from the command line) */
inline Options& global() {
    static Options o;
    return o;
}

/** @brief Whether this build has a codec (and "none") */
inline bool has_codec(const std::string& z) {
    return z == "none" || jdai::codec::has_method(z.c_str());
}

/** @brief One key=val setting; false for an unknown key or a bad value */
inline bool set(Options& o, const std::string& key, const std::string& val) {
    std::string k;

    for (char c : key) {
        k += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    char* end = nullptr;
    const long long v = std::strtoll(val.c_str(), &end, 10);
    const bool isnum = !val.empty() && end && *end == '\0';

    if (k == "zip" || k == "codec" || k == "compression") {
        std::string z;

        for (char c : val) {
            z += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }

        if (!has_codec(z)) {
            return false;
        }

        o.zip = z;
        return true;
    }

    if (k == "chunk" || k == "chunks") {
        o.chunks.clear();
        o.chunk_set = true;
        o.chunk_auto = (val == "auto");

        if (o.chunk_auto || val == "0" || val == "none" || val.empty()) {
            return true;
        }

        const char* p = val.c_str();

        while (*p) {
            char* e = nullptr;
            const long long n = std::strtoll(p, &e, 10);

            if (e == p || n <= 0) {
                return false;
            }

            o.chunks.push_back(static_cast<std::uint64_t>(n));
            p = e;

            if (*p == 'x' || *p == 'X' || *p == ',' || *p == '*') {
                p++;
            } else if (*p) {
                return false;
            }
        }

        return true;
    }

    if (!isnum) {
        return false;
    }

    if (k == "level") {
        o.level = static_cast<int>(v);
    } else if (k == "thread" || k == "threads") {
        o.threads = static_cast<int>(v < 0 ? 0 : v);
    } else if (k == "index" || k == "chunkindex") {
        o.index = (v != 0);
    } else if (k == "const" || k == "chunkconst") {
        o.constant = (v != 0);
    } else if (k == "shuffle") {
        o.shuffle = static_cast<int>(v);
    } else if (k == "min" || k == "compressmin") {
        o.min = v < 0 ? 0 : v;
    } else if (k == "align") {
        o.align = static_cast<int>(v < 0 ? 0 : v);
    } else {
        return false;
    }

    return true;
}

/** @brief "key=val[,key=val...]"; false at the first unknown key or bad value (a chunk shape
 *  may use 'x' between its numbers: chunk=64x64x64) */
inline bool parse(Options& o, const std::string& spec) {
    size_t p = 0;

    while (p < spec.size()) {
        const size_t e = spec.find(',', p);
        std::string kv = spec.substr(p, e == std::string::npos ? std::string::npos : e - p);
        p = (e == std::string::npos) ? spec.size() : e + 1;

        if (kv.empty()) {
            continue;
        }

        const size_t eq = kv.find('=');

        if (eq == std::string::npos) {
            return false;
        }

        std::string val = kv.substr(eq + 1);

        // a chunk shape written with commas (chunk=64,64,64): the numbers that follow are its own
        while ((kv.compare(0, 5, "chunk") == 0) && p < spec.size() && std::isdigit(static_cast<unsigned char>(spec[p]))) {
            const size_t e2 = spec.find(',', p);
            val += "x" + spec.substr(p, e2 == std::string::npos ? std::string::npos : e2 - p);
            p = (e2 == std::string::npos) ? spec.size() : e2 + 1;
        }

        if (!set(o, kv.substr(0, eq), val)) {
            return false;
        }
    }

    return true;
}

/** @brief The help text of --jdata (each line indented by `pad`) */
inline std::string help(const std::string& pad) {
    const char* lines[] = {
        "zip=NAME   codec: zlib gzip lz4 lz4hc slabelac labelac",
        "           base64 none (default: slabelac for labels,",
        "           zlib for the rest)",
        "level=N    compression level (0: the codec's default)",
        "thread=N   threads (0: all cores, at most 8)",
        "chunk=0|auto|NxNxN  tiles (0: one payload, default;",
        "           auto for slabelac/labelac: parallel decoding)",
        "index=0|1  save the tile offsets (BJData only)",
        "const=0|1  store tiles of one value as a number",
        "shuffle=0|-1|N  byte-shuffle before compressing",
        "           (-1: by the element size)",
        "min=N      compress arrays of more than N elements (64)",
        "align=N    BJData: raw arrays at a multiple of N bytes",
    };
    std::string s;

    for (const char* l : lines) {
        s += pad + l + "\n";
    }

    return s;
}

/**
 * @brief The jdai save settings for a file: its format from the extension, the arrays
 *        compressed by the --jdata settings, else by dflt_zip ("" or "none": not compressed)
 *        with byte shuffle dflt_shuffle (0: none, -1: by the element size) at level
 *        dflt_level (0: the codec's default)
 *
 * Written so that jsonlab 2.9.8 reads them (no structure-of-arrays records; base64 payloads in
 * JSON text); NaN and infinities as the JData strings "_NaN_", "_Inf_" and "-_Inf_". The
 * slabelac / labelac / lz4 codecs and byte shuffle need a newer reader (jsonlab 2.9.9+, jdai).
 */
inline jdai::SaveOptions save_options(const std::string& dflt_zip, int dflt_shuffle = 0, int dflt_level = 0,
                                      const Options& o = global()) {
    jdai::SaveOptions s;
    std::string zip = o.zip.empty() ? dflt_zip : o.zip;

    if (zip == "none") {
        zip.clear();
    }

    s.jdata.compression = zip;
    s.jdata.level = o.level >= 0 ? o.level : detail::env_int("ZLIBMT_LEVEL", dflt_level);
    s.jdata.threads = o.threads >= 0 ? o.threads : detail::env_int("ZLIBMT_THREADS", 0);
    s.jdata.shuffle = o.shuffle != INT_MIN ? o.shuffle : dflt_shuffle;
    s.jdata.compress_min = o.min >= 0 ? static_cast<std::uint64_t>(o.min) : 64;
    s.jdata.chunks = o.chunks;
    // slabelac / labelac code a payload as one stream: tiles (about 256 KiB; arrays under
    // 2 MiB stay whole) let readers decode them on several threads, for ~3% in size
    s.jdata.chunk_auto = o.chunk_set ? o.chunk_auto : (zip == "slabelac" || zip == "labelac");
    s.jdata.chunk_index = o.index;
    s.jdata.chunk_constants = o.constant;
    s.binary.soa = jdai::WriteOptions::SoAOff;   // (record lists stay lists: jsonlab 2.9.8 reads them)
    s.binary.align = static_cast<std::size_t>(o.align);
    s.json.nonfinite = jdai::JsonWriteOptions::NonFiniteJData;
    return s;
}

/** @brief Threads for jdai's decompression and transposes, as --jdata thread= says (0: default) */
inline void apply_threads(const Options& o = global()) {
    const int t = o.threads >= 0 ? o.threads : detail::env_int("ZLIBMT_THREADS", 0);
    jdai::set_threads(t > 0 ? t : 0);
}

}  // namespace jdopt

#endif  // JDAI_OPT_H
