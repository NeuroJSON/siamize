/***************************************************************************//**
**  \mainpage siamize - native C++ port of SIAM full-head MRI/CT segmentation
**
**  \author    Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2026
**
**  \section sref Reference:
**  \li \c (\b Valabregue2026) Romain Valabregue, Ikram Khemir, Eric Bardinet,
**         Francois Rousseau, Guillaume Auzias, Reuben Dorent, "SIAM: Head and
**         Brain MRI Segmentation from Few High-Quality Templates via Synthetic
**         Training," arXiv:2605.02737 (2026).
**         <a href="https://arxiv.org/abs/2605.02737">arxiv.org/abs/2605.02737</a>
**
**  \section slicense License
**          Apache License 2.0, see LICENSE for details
*******************************************************************************/

/***************************************************************************//**
\file    sliding.cpp
\brief   Sliding-window inference: tile generation, fold averaging

Mirrors the Python reference in py/siam_ref.py / siam_ort.py:

  - Build a Gaussian-weighted importance map sized to the patch
    (matches scipy.ndimage.gaussian_filter(sigma=patch/8) on a delta,
    normalized so the max is 10x and zero entries are floored to the
    smallest nonzero weight to avoid voxels with no coverage).
  - Generate evenly-spaced tile starts per axis at `step_ratio *
    patch_size` stride, with the last tile snug against the far edge.
  - For each fold: construct an Engine (ORT or MNN, depending on
    build-time SIAMIZE_BACKEND), feed (1, 1, Z, Y, X) fp32 patches via
    Engine::run_tile(), accumulate logits * Gaussian, track per-voxel
    weight, then divide at the end.

The backend selection (CPU, CUDA, TensorRT, CoreML for ORT; CPU,
OpenCL, Vulkan, Metal for MNN) is encapsulated in the Engine layer.
This file knows nothing about either runtime -- it just allocates
buffers, tiles, and accumulates.

fp32 accumulators throughout; only one fold's Engine lives in memory
at any moment so peak working-set stays bounded.
*******************************************************************************/

#include "sliding.h"
#include "engine.h"
#include "siam.h"
#include "siam_log.h"
#include "preprocess.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace siam {

// ---- engine prefetch -------------------------------------------------------
// Engines built ahead of time (prefetch_engines), taken by the sliding window
// that would otherwise build them: keyed by model path and patch. A multimap:
// the same model may be listed more than once (-M 0,0), one engine each.
namespace {
std::mutex g_engine_mtx;
std::multimap<std::string, std::future<std::unique_ptr<Engine>>> g_engine_futures;
std::condition_variable g_engine_cv;
size_t g_engines_taken = 0;     // prefetched engines handed out so far

std::string engine_key(const std::string& path, std::array<int64_t, 3> patch) {
    return path + "|" + std::to_string(patch[0]) + "x" + std::to_string(patch[1]) + "x" + std::to_string(patch[2]);
}

std::unique_ptr<Engine> take_prefetched_engine(const std::string& path, std::array<int64_t, 3> patch) {
    std::future<std::unique_ptr<Engine>> f;
    {
        std::lock_guard<std::mutex> lk(g_engine_mtx);
        const std::string key = engine_key(path, patch);
        auto it = g_engine_futures.lower_bound(key);   // the first one queued: built first

        if (it == g_engine_futures.end() || it->first != key) {
            return nullptr;
        }

        f = std::move(it->second);
        g_engine_futures.erase(it);
        ++g_engines_taken;
    }
    g_engine_cv.notify_all();
    return f.get();   // rethrows a failed background build
}
}  // namespace

void prefetch_engines(const std::vector<std::pair<std::string, std::array<int64_t, 3>>>& items,
                      int intra_threads, const std::string& device, const EngineTuning& tuning,
                      bool verbose) {
    // one background thread, building the engines in order: the first is
    // ready soonest, each later one is built once the one before it was taken
    // (so at most the running engine and the next one exist on the device)
    auto promises = std::make_shared<std::vector<std::promise<std::unique_ptr<Engine>>>>(items.size());
    size_t base = 0;
    {
        std::lock_guard<std::mutex> lk(g_engine_mtx);
        base = g_engines_taken;

        // replaces what an earlier, failed run may have left
        for (const auto& it : items) {
            g_engine_futures.erase(engine_key(it.first, it.second));
        }

        for (size_t i = 0; i < items.size(); ++i) {
            g_engine_futures.emplace(engine_key(items[i].first, items[i].second), (*promises)[i].get_future());
        }
    }
    std::thread([items, promises, intra_threads, device, tuning, verbose, base]() {
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0) {
                std::unique_lock<std::mutex> lk(g_engine_mtx);
                g_engine_cv.wait(lk, [&] { return g_engines_taken >= base + i; });
            }
            try {
                (*promises)[i].set_value(make_engine(items[i].first, items[i].second, intra_threads,
                                                     device, tuning, verbose));
            } catch (...) {
                (*promises)[i].set_exception(std::current_exception());
            }
        }
    }).detach();
}

namespace {

/*******************************************************************************/
/*! \fn    std::vector<float> compute_gaussian(std::array<int64_t, 3> patch,
                                               float sigma_scale,
                                               float value_scaling)
    \brief Build the per-tile Gaussian importance map

    Equivalent to `scipy.ndimage.gaussian_filter(delta, sigma=patch/8)`
    -- the filter response to a delta IS a Gaussian, so we evaluate
    the closed form directly. After normalize-by-max, scipy's
    truncation and edge handling become irrelevant. Zero entries
    (well outside the Gaussian's mass) are floored to the smallest
    nonzero weight so every voxel in the tile contributes some
    coverage to the accumulator.
*/
std::vector<float> compute_gaussian(std::array<int64_t, 3> patch,
                                    float sigma_scale = 1.0f / 8.0f,
                                    float value_scaling = 10.0f) {
    std::vector<float> g(patch[0] * patch[1] * patch[2]);
    const float sz = patch[0] * sigma_scale;
    const float sy = patch[1] * sigma_scale;
    const float sx = patch[2] * sigma_scale;
    // siam_ref/siam_ort use `s // 2` as center -> integer center.
    const float icz = static_cast<float>(patch[0] / 2);
    const float icy = static_cast<float>(patch[1] / 2);
    const float icx = static_cast<float>(patch[2] / 2);

    // Parallel over z with per-slice max / min (no OpenMP min/max reduction:
    // MSVC's OpenMP 2.0 lacks it); every value is the serial loop's.
    const int64_t pz = patch[0], pyx = patch[1] * patch[2];
    std::vector<double> zmax(pz, 0.0), zmin(pz, std::numeric_limits<double>::infinity());

    #pragma omp parallel for schedule(static)

    for (int64_t z = 0; z < pz; ++z) {
        float dz = (z - icz) / sz;
        double m = 0.0;

        for (int64_t y = 0; y < patch[1]; ++y) {
            float dy = (y - icy) / sy;

            for (int64_t x = 0; x < patch[2]; ++x) {
                float dx = (x - icx) / sx;
                double v = std::exp(-0.5 * (dx * dx + dy * dy + dz * dz));
                g[z * pyx + y * patch[2] + x] = static_cast<float>(v);

                if (v > m) {
                    m = v;
                }
            }
        }

        zmax[z] = m;
    }

    double gmax = 0.0;

    for (double m : zmax) {
        gmax = std::max(gmax, m);
    }

    const double inv_max = (gmax > 0.0) ? (value_scaling / gmax) : 1.0;

    #pragma omp parallel for schedule(static)

    for (int64_t z = 0; z < pz; ++z) {
        double m = std::numeric_limits<double>::infinity();

        for (int64_t i = z * pyx; i < (z + 1) * pyx; ++i) {
            float& v = g[i];
            v = static_cast<float>(v * inv_max);

            if (v > 0.0f && v < m) {
                m = v;
            }
        }

        zmin[z] = m;
    }

    double nz_min = std::numeric_limits<double>::infinity();

    for (double m : zmin) {
        nz_min = std::min(nz_min, m);
    }

    if (!std::isfinite(nz_min)) {
        nz_min = 1e-6;
    }

    for (auto& v : g) {
        if (v == 0.0f) {
            v = static_cast<float>(nz_min);
        }
    }

    return g;
}

/*******************************************************************************/
/*! \fn    std::vector<int64_t> compute_steps(int64_t image_size,
                                              int64_t patch,
                                              float step_ratio)
    \brief Generate tile start indices along one axis (matches nnUNet)
*/
std::vector<int64_t> compute_steps(int64_t image_size, int64_t patch, float step_ratio) {
    if (image_size < patch) {
        throw std::runtime_error("image smaller than patch (pad first)");
    }

    double target_step = patch * step_ratio;
    int64_t num_steps = static_cast<int64_t>(std::ceil((image_size - patch) / target_step)) + 1;

    if (num_steps < 1) {
        num_steps = 1;
    }

    double actual = (num_steps > 1)
                    ? static_cast<double>(image_size - patch) / (num_steps - 1)
                    : 1e12;
    std::vector<int64_t> steps;
    steps.reserve(num_steps);

    for (int64_t i = 0; i < num_steps; ++i) {
        steps.push_back(static_cast<int64_t>(std::llround(actual * i)));
    }

    return steps;
}

}  // anonymous namespace

/*******************************************************************************/
/*! \fn    LogitsVolume sliding_window(...)
    \brief Run sliding-window inference over one canonical volume

    Backend-agnostic. The per-fold inference is delegated to an Engine
    (siam::make_engine() picks the build-time backend: ORT or MNN).
*/
LogitsVolume sliding_window(const Volume& data,
                            const std::vector<std::string>& model_paths,
                            std::array<int64_t, 3> patch_size,
                            int64_t num_classes,
                            int intra_threads,
                            float step_ratio,
                            bool verbose,
                            const std::string& device,
                            const std::string& trt_cache_dir,
                            const EngineTuning& engine_tuning,
                            const std::vector<EngineTuning>& device_tunings,
                            const std::vector<float>& workload,
                            GpuPostLabels* gpu_post,
                            const std::vector<uint8_t>* prev_labels,
                            int prev_nlabels) {
    if (model_paths.empty()) {
        throw std::runtime_error("no model paths provided");
    }

    // Carry the legacy trt_cache_dir parameter through EngineTuning so
    // make_engine() sees one consistent options struct. trt_cache_dir
    // is only meaningful to OrtEngine; MnnEngine ignores it.
    EngineTuning tuning = engine_tuning;

    if (tuning.trt_cache_dir.empty()) {
        tuning.trt_cache_dir = trt_cache_dir;
    }

    const int64_t Z = data.shape[0], Y = data.shape[1], X = data.shape[2];
    // Pad if input is smaller than patch in any dim.
    int64_t padZ = std::max<int64_t>(patch_size[0], Z);
    int64_t padY = std::max<int64_t>(patch_size[1], Y);
    int64_t padX = std::max<int64_t>(patch_size[2], X);
    // the padded volume: \a data itself unless it is smaller than the patch
    Volume padded_store;
    const Volume* padded_ptr = &data;

    if (!(padZ == Z && padY == Y && padX == X)) {
        Volume& padded = padded_store;
        padded_ptr = &padded_store;
        padded.resize(padZ, padY, padX);
        int64_t lz = (padZ - Z) / 2, ly = (padY - Y) / 2, lx = (padX - X) / 2;

        for (int64_t z = 0; z < Z; ++z) {
            for (int64_t y = 0; y < Y; ++y) {
                std::copy_n(&data.data[z * data.stride(0) + y * data.stride(1)],
                            X,
                            &padded.data[(z + lz) * padded.stride(0) + (y + ly) * padded.stride(1) + lx]);
            }
        }
    }

    const Volume& padded = *padded_ptr;
    int64_t spatZ = padded.shape[0], spatY = padded.shape[1], spatX = padded.shape[2];

    // Cascade input: the previous stage's labels, padded like the image
    // (label 0 in the pad). Gathered per tile as one-hot channels.
    const int64_t in_ch = 1 + ((prev_labels && prev_nlabels > 0) ? prev_nlabels : 0);
    std::vector<uint8_t> prev_store;
    const uint8_t* prev_padded = nullptr;

    if (in_ch > 1) {
        if (prev_labels->size() != static_cast<size_t>(Z * Y * X)) {
            throw std::runtime_error("cascade labels do not match the image grid");
        }

        if (spatZ == Z && spatY == Y && spatX == X) {
            prev_padded = prev_labels->data();
        } else {
            prev_store.assign(static_cast<size_t>(spatZ * spatY * spatX), 0);
            prev_padded = prev_store.data();
            const int64_t lz = (spatZ - Z) / 2, ly = (spatY - Y) / 2, lx = (spatX - X) / 2;

            for (int64_t z = 0; z < Z; ++z) {
                for (int64_t y = 0; y < Y; ++y) {
                    std::copy_n(&(*prev_labels)[(z * Y + y) * X], X,
                                &prev_store[((z + lz) * spatY + y + ly) * spatX + lx]);
                }
            }
        }
    }

    auto stepsZ = compute_steps(spatZ, patch_size[0], step_ratio);
    auto stepsY = compute_steps(spatY, patch_size[1], step_ratio);
    auto stepsX = compute_steps(spatX, patch_size[2], step_ratio);
    int64_t n_tiles = stepsZ.size() * stepsY.size() * stepsX.size();

    siam::log_tag("infer",
                  "image (Z,Y,X) (%" PRId64 ",%" PRId64 ",%" PRId64
                  ")  patch (%" PRId64 ",%" PRId64 ",%" PRId64
                  ")  step %.2f  tiles %" PRId64 "  weights %zu  backend %s",
                  spatZ, spatY, spatX,
                  patch_size[0], patch_size[1], patch_size[2],
                  step_ratio, n_tiles, model_paths.size(),
                  siam::backend_name());
    (void)verbose;

    siam::phase_mark("pre-inference setup");
    auto gauss = compute_gaussian(patch_size);
    siam::phase_mark("compute_gaussian");

    // GPU post-processing (labels): with one device the whole result, every
    // fold's, lives in one device accumulator (handed from engine to engine).
    // The host logits volume (C x the padded grid, ~1 GB) is then never
    // allocated, unless the engine turns out not to support it.
    const bool want_post = gpu_post != nullptr && gpu_post->codes != nullptr &&
                           device_tunings.size() <= 1;
    bool post_done = false;
    LogitsVolume logits;

    if (!want_post) {
        logits.resize(num_classes, spatZ, spatY, spatX);
    }
    std::vector<float> weights(static_cast<size_t>(spatZ) * spatY * spatX, 0.0f);

    siam::phase_mark("allocate logits + weights");
    // The tile origins, in the fixed z/y/x order; and the per-voxel Gaussian
    // coverage, which depends only on the tiles (the same for every fold).
    std::vector<std::array<int64_t, 3>> tiles;
    tiles.reserve(n_tiles);

    for (int64_t sz : stepsZ) {
        for (int64_t sy : stepsY) {
            for (int64_t sx : stepsX) {
                tiles.push_back({sz, sy, sx});

                // rows of one tile are disjoint: in parallel, the per-voxel
                // sum keeps its tile order (few threads: ~28 MB per tile, and
                // a 128-thread pool per tile costs more than it saves)
                #pragma omp parallel for schedule(static) num_threads(8)

                for (int64_t z = 0; z < patch_size[0]; ++z) {
                    for (int64_t y = 0; y < patch_size[1]; ++y) {
                        float* wdst = weights.data() + (sz + z) * spatY * spatX + (sy + y) * spatX + sx;
                        const float* gs = gauss.data() + z * patch_size[1] * patch_size[2] + y * patch_size[2];

                        for (int64_t x = 0; x < patch_size[2]; ++x) {
                            wdst[x] += gs[x];
                        }
                    }
                }
            }
        }
    }

    const int64_t patchN = patch_size[0] * patch_size[1] * patch_size[2];
    const int64_t n_folds = static_cast<int64_t>(model_paths.size());

    // ----- devices: one worker thread (and one Engine per fold) per device -----
    std::vector<EngineTuning> devs = device_tunings;

    if (devs.empty()) {
        devs.push_back(tuning);
    }

    for (auto& d : devs) {
        if (d.trt_cache_dir.empty()) {
            d.trt_cache_dir = tuning.trt_cache_dir;
        }
    }

    const int ndev = static_cast<int>(devs.size());

    // Tile split. With -W/--workload, device d takes a fixed contiguous share
    // of each fold's tiles in proportion to its workload; without, the devices
    // pull tiles from a shared queue, so a faster device simply takes more.
    const bool dynamic = workload.empty() || ndev == 1;
    std::vector<int64_t> tile_beg(ndev + 1, 0);

    if (!dynamic) {
        double wsum = 0.0;

        for (int d = 0; d < ndev; ++d) {
            wsum += workload[d];
        }

        double cum = 0.0;

        for (int d = 0; d < ndev; ++d) {
            tile_beg[d] = std::llround(n_tiles * cum / wsum);
            cum += workload[d];
        }

        tile_beg[ndev] = n_tiles;
    }

    if (ndev > 1) {
        std::string split;

        for (int d = 0; d < ndev; ++d) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%s%d:%" PRId64, d ? " " : "", d + 1,
                          dynamic ? int64_t(-1) : tile_beg[d + 1] - tile_beg[d]);
            split += buf;
        }

        siam::log_tag("infer", "%d devices, %s", ndev,
                      dynamic ? "tiles shared on demand (no -W)"
                      : ("tiles per fold " + split).c_str());
    }

    std::atomic<int64_t> next_item{0};          // dynamic: (fold, tile) = item / n_tiles, item % n_tiles
    std::atomic<long long> tiles_done{0};
    std::mutex accum_mtx;                       // the host logits accumulator
    std::mutex log_mtx;
    std::vector<std::exception_ptr> errors(ndev);
    const bool prof = std::getenv("SIAMIZE_PHASE") != nullptr ||
                      std::getenv("SIAMIZE_OP_PROFILE") != nullptr;
    using sclk = std::chrono::steady_clock;

    siam::phase_mark("tile list + gaussian coverage");
    const auto worker = [&](int dev) {
        std::vector<float> input_buf(patchN);  // channel 0; grown for the host one-hot path
        std::vector<uint8_t> lab_buf;         // cascade tile labels (device one-hot path)
        std::vector<float> pred_buf;          // host path only (allocated on first use)
        siam::phase_mark("worker: input/pred buffers");
        std::unique_ptr<GpuAccum> carry;      // the folds' sum, between two engines
        std::unique_ptr<Engine> engine;
        bool use_gpu_accum = false;
        int64_t cur_fold = -1, ntile = 0;
        double t_gather = 0, t_run = 0, t_accum = 0;

        // Under GPU accumulation, leave the sum on the device for the next
        // fold; after the last one (or if the engine can't), post-process it
        // there or add it into the host accumulator.
        const auto close_fold = [&](bool last) {
            if (engine && use_gpu_accum) {
                auto _f0 = sclk::now();

                if (!last) {
                    carry = engine->gpu_accum_detach();
                }

                std::lock_guard<std::mutex> lk(accum_mtx);

                // (not when part of the sum is on the host already)
                if (last && want_post && logits.data.empty()) {
                    gpu_post->weights   = weights.data();
                    gpu_post->num_folds = static_cast<float>(n_folds);
                    gpu_post->padded    = {spatZ, spatY, spatX};
                    gpu_post->src       = {Z, Y, X};
                    gpu_post->pad_lo    = {(spatZ - Z) / 2, (spatY - Y) / 2, (spatX - X) / 2};
                    post_done = engine->gpu_post_labels(*gpu_post);
                }

                if (!post_done && !carry) {
                    if (logits.data.empty()) {
                        logits.resize(num_classes, spatZ, spatY, spatX);
                    }

                    engine->gpu_accum_finish(logits.data.data());
                }

                t_run += std::chrono::duration<double, std::milli>(sclk::now() - _f0).count();
            }

            engine.reset();
        };

        const auto open_fold = [&](int64_t fi) {
            {
                std::lock_guard<std::mutex> lk(log_mtx);

                if (ndev > 1) {
                    siam::log_tag("weight", "%" PRId64 "/%" PRId64 "  %s  (device %d)",
                                  fi + 1, n_folds, model_paths[fi].c_str(), dev + 1);
                } else {
                    siam::log_tag("weight", "%" PRId64 "/%" PRId64 "  %s",
                                  fi + 1, n_folds, model_paths[fi].c_str());
                }
            }

            // One Engine per fold. The Engine owns the session (ORT
            // Ort::Session / MNN MNN::Session) for this fold's weights.
            // Released at the fold's end before the next fold loads.
            auto _me0 = sclk::now();
            engine = (ndev == 1) ? take_prefetched_engine(model_paths[fi], patch_size) : nullptr;

            if (!engine) {
                engine = siam::make_engine(model_paths[fi], patch_size, intra_threads,
                                           device, devs[dev], verbose);
            }

            if (prof) {
                fprintf(stderr, "[sliding] device %d fold %" PRId64 " make_engine (model load + session + resize): %.1f ms\n",
                        dev + 1, fi, std::chrono::duration<double, std::milli>(sclk::now() - _me0).count());
            }

            // Defensive: the model's declared num_classes must agree with
            // the caller's. If it doesn't, the accumulator math silently
            // misaligns.
            if (engine->in_channels() != in_ch) {
                throw std::runtime_error(
                    "fold " + std::to_string(fi) + " (" + model_paths[fi] + ") takes " +
                    std::to_string(engine->in_channels()) + " input channels, the pipeline gives " +
                    std::to_string(in_ch) + (in_ch > 1 ? " (cascade stage: image + previous labels)" :
                                             " (is it a cascade-stage model?)"));
            }

            if (engine->num_classes() != num_classes) {
                throw std::runtime_error(
                    "fold " + std::to_string(fi) + " (" + model_paths[fi] +
                    ") declares num_classes=" + std::to_string(engine->num_classes()) +
                    " but caller passed num_classes=" + std::to_string(num_classes));
            }

            // Opt into GPU-side accumulation when the engine supports it (MNN
            // OpenCL, fp32, BUFFER mode): each tile's Gaussian-weighted logits
            // are accumulated on the GPU into a full-volume device buffer, so
            // the per-tile device->host readback and the host accumulate loop
            // are replaced by one readback in close_fold(). Falls back
            // to the host path if begin() fails (e.g. device alloc too big).
            // Accumulate on the device whenever the engine can (MNN OpenCL,
            // fp32 BUFFER): one readback (none with GPU post) instead
            // of every tile's logits. A device accumulator too big for the GPU
            // fails begin() and keeps the host path.
            if (carry && !engine->gpu_accum_adopt(carry)) {
                std::lock_guard<std::mutex> lk(accum_mtx);

                if (logits.data.empty()) {
                    logits.resize(num_classes, spatZ, spatY, spatX);
                }

                carry->add_to(logits.data.data());
                carry.reset();
            }

            use_gpu_accum = (engine->gpu_accum_supported() || engine->gpu_post_supported()) &&
                            engine->gpu_accum_begin({spatZ, spatY, spatX}, gauss.data());

            if (!use_gpu_accum && logits.data.empty()) {
                std::lock_guard<std::mutex> lk(accum_mtx);
                logits.resize(num_classes, spatZ, spatY, spatX);
            }

            if (prof && (engine->gpu_accum_supported() || engine->gpu_post_supported())) {
                fprintf(stderr, "[sliding] device %d fold %" PRId64 " GPU accumulation: %s\n",
                        dev + 1, fi, use_gpu_accum ? "ON" : "begin() failed -> host path");
            }

            cur_fold = fi;
        };

        const auto run_one = [&](int64_t fi, int64_t ti) {
            if (fi != cur_fold) {
                close_fold(false);
                open_fold(fi);
            }

            const int64_t sz = tiles[ti][0], sy = tiles[ti][1], sx = tiles[ti][2];
            auto _g0 = sclk::now();

            // copy patch into contiguous input buffer
            for (int64_t z = 0; z < patch_size[0]; ++z) {
                for (int64_t y = 0; y < patch_size[1]; ++y) {
                    std::copy_n(
                        &padded.data[(sz + z) * padded.stride(0) + (sy + y) * padded.stride(1) + sx],
                        patch_size[2],
                        &input_buf[z * patch_size[1] * patch_size[2] + y * patch_size[2]]);
                }
            }

            // cascade on the GPU path: the labels go up as uint8, expanded to
            // the one-hot channels on the device (8x less host->device data)
            const bool onehot_dev = in_ch > 1 && use_gpu_accum && engine->gpu_onehot_supported();

            if (onehot_dev) {
                lab_buf.resize(patchN);

                for (int64_t z = 0; z < patch_size[0]; ++z) {
                    for (int64_t y = 0; y < patch_size[1]; ++y) {
                        std::copy_n(&prev_padded[((sz + z) * spatY + sy + y) * spatX + sx], patch_size[2],
                                    &lab_buf[(z * patch_size[1] + y) * patch_size[2]]);
                    }
                }
            }

            // cascade: one-hot channels 1..prev_nlabels of the previous labels
            // (8 x the patch: ~30 ms per 192^3 tile single-threaded)
            if (in_ch > 1 && !onehot_dev && input_buf.size() < static_cast<size_t>(in_ch * patchN)) {
                input_buf.resize(in_ch * patchN);
            }

            if (in_ch > 1 && !onehot_dev) {
                #pragma omp parallel for schedule(static)

                for (int64_t z = 0; z < patch_size[0]; ++z) {
                    for (int64_t y = 0; y < patch_size[1]; ++y) {
                        const uint8_t* lab = &prev_padded[((sz + z) * spatY + sy + y) * spatX + sx];
                        const int64_t row = z * patch_size[1] * patch_size[2] + y * patch_size[2];

                        for (int64_t c = 1; c < in_ch; ++c) {
                            float* dst = &input_buf[c * patchN + row];

                            for (int64_t x = 0; x < patch_size[2]; ++x) {
                                dst[x] = (lab[x] == c) ? 1.0f : 0.0f;
                            }
                        }
                    }
                }
            }

            auto _r0 = sclk::now();

            if (use_gpu_accum) {
                // Forward + accumulate on the GPU; no readback here.
                engine->gpu_accum_tile(input_buf.data(), sz, sy, sx, onehot_dev ? lab_buf.data() : nullptr);
            } else {
                if (pred_buf.empty()) {
                    pred_buf.resize(num_classes * patchN);
                }

                engine->run_tile(input_buf.data(), pred_buf.data());
            }

            auto _a0 = sclk::now();

            // accumulate: logits[c, z, y, x] += pred[c, ...] * gauss
            //
            // Parallelized across output channels: each channel writes a
            // disjoint region of `logits` (distinct channel_ptr), so the
            // threads never touch the same memory. The inner x loop is a
            // contiguous fma the compiler auto-vectorizes. Devices share the
            // accumulator, so one device accumulates at a time.
            if (!use_gpu_accum) {
                std::lock_guard<std::mutex> lk(accum_mtx);
                const auto accum_channels = [&](int64_t c0, int64_t c1) {
                    for (int64_t c = c0; c < c1; ++c) {
                        float* logit_ch = logits.channel_ptr(c);
                        const float* pred_ch = pred_buf.data() + c * patchN;

                        for (int64_t z = 0; z < patch_size[0]; ++z) {
                            for (int64_t y = 0; y < patch_size[1]; ++y) {
                                float* dst = logit_ch + (sz + z) * spatY * spatX + (sy + y) * spatX + sx;
                                const float* src = pred_ch + z * patch_size[1] * patch_size[2] + y * patch_size[2];
                                const float* gs = gauss.data() + z * patch_size[1] * patch_size[2] + y * patch_size[2];

                                for (int64_t x = 0; x < patch_size[2]; ++x) {
                                    dst[x] += src[x] * gs[x];
                                }
                            }
                        }
                    }
                };

                int nthreads = intra_threads > 0
                               ? intra_threads
                               : static_cast<int>(std::thread::hardware_concurrency());
                nthreads = std::max(1, std::min<int>(nthreads, static_cast<int>(num_classes)));

                if (nthreads == 1) {
                    accum_channels(0, num_classes);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(nthreads - 1);
                    const int64_t per = (num_classes + nthreads - 1) / nthreads;

                    for (int t = 1; t < nthreads; ++t) {
                        int64_t c0 = std::min<int64_t>(num_classes, t * per);
                        int64_t c1 = std::min<int64_t>(num_classes, c0 + per);

                        if (c0 < c1) {
                            pool.emplace_back(accum_channels, c0, c1);
                        }
                    }

                    accum_channels(0, std::min<int64_t>(num_classes, per));

                    for (auto& th : pool) {
                        th.join();
                    }
                }
            }

            auto _e0 = sclk::now();
            t_gather += std::chrono::duration<double, std::milli>(_r0 - _g0).count();
            t_run    += std::chrono::duration<double, std::milli>(_a0 - _r0).count();
            t_accum  += std::chrono::duration<double, std::milli>(_e0 - _a0).count();
            ++ntile;

            // TTY-aware progress bar (self-redrawing on a terminal,
            // one-line-per-tile when piped / inside a MEX).
            std::lock_guard<std::mutex> lk(log_mtx);
            siam::log_progress("tile", ++tiles_done, static_cast<long long>(n_tiles * n_folds));
        };

        try {
            if (dynamic) {
                for (int64_t it; (it = next_item++) < n_folds * n_tiles;) {
                    run_one(it / n_tiles, it % n_tiles);
                }
            } else {
                for (int64_t fi = 0; fi < n_folds; ++fi) {
                    for (int64_t ti = tile_beg[dev]; ti < tile_beg[dev + 1]; ++ti) {
                        run_one(fi, ti);
                    }
                }
            }

            siam::phase_mark("worker: model load + tiles");
            close_fold(true);
            siam::phase_mark("worker: release engine");
        } catch (...) {
            errors[dev] = std::current_exception();
            next_item = n_folds * n_tiles;      // stop the other devices pulling tiles
            engine.reset();
        }

        if (prof) {
            std::lock_guard<std::mutex> lk(log_mtx);
            fprintf(stderr,
                    "\n[sliding] device %d CPU/GPU split over %lld tiles:\n"
                    "  patch gather (CPU)      : %8.1f ms  (%6.1f ms/tile)\n"
                    "  run_tile (GPU+xfer)     : %8.1f ms  (%6.1f ms/tile)\n"
                    "  gaussian accumulate(CPU): %8.1f ms  (%6.1f ms/tile)\n",
                    dev + 1, (long long)ntile,
                    t_gather, t_gather / std::max<int64_t>(1, ntile),
                    t_run,    t_run    / std::max<int64_t>(1, ntile),
                    t_accum,  t_accum  / std::max<int64_t>(1, ntile));
        }
    };

    if (ndev == 1) {
        worker(0);
        siam::phase_mark("worker: free buffers");
    } else {
        std::vector<std::thread> pool;

        for (int d = 0; d < ndev; ++d) {
            pool.emplace_back(worker, d);
        }

        for (auto& th : pool) {
            th.join();
        }
    }

    for (auto& e : errors) {
        if (e) {
            std::rethrow_exception(e);
        }
    }

    if (post_done) {
        gpu_post->done = true;
        return LogitsVolume{};
    }

    // Normalize
    const float num_folds = static_cast<float>(model_paths.size());

    for (int64_t c = 0; c < num_classes; ++c) {
        float* lp = logits.channel_ptr(c);
        const int64_t N = spatZ * spatY * spatX;

        for (int64_t i = 0; i < N; ++i) {
            float w = weights[i] * num_folds;
            lp[i] /= w;
        }
    }

    // Crop back if we padded.
    if (spatZ != Z || spatY != Y || spatX != X) {
        int64_t lz = (spatZ - Z) / 2, ly = (spatY - Y) / 2, lx = (spatX - X) / 2;
        LogitsVolume out;
        out.resize(num_classes, Z, Y, X);

        for (int64_t c = 0; c < num_classes; ++c) {
            const float* src = logits.channel_ptr(c);
            float* dst = out.channel_ptr(c);

            for (int64_t z = 0; z < Z; ++z) {
                for (int64_t y = 0; y < Y; ++y) {
                    std::copy_n(src + (z + lz) * spatY * spatX + (y + ly) * spatX + lx,
                                X,
                                dst + z * Y * X + y * X);
                }
            }
        }

        return out;
    }

    return logits;
}

/*******************************************************************************/
/*! \fn    std::vector<uint8_t> resize_labels(const std::vector<uint8_t>& lab,
                                          std::array<int64_t, 3> in,
                                          std::array<int64_t, 3> out)
    \brief nnU-Net's resize_segmentation (order 1): a label map on another grid

    For each label, its indicator is resampled linearly (half-pixel centers,
    edge clamped: skimage's resize, as resample_trilinear) and the voxels where
    it reaches 0.5 take the label, the larger labels last; 0 elsewhere. How
    nnU-Net brings a cascade's first-stage segmentation to the second stage's
    grid.
*/
std::vector<uint8_t> resize_labels(const std::vector<uint8_t>& lab,
        std::array<int64_t, 3> in, std::array<int64_t, 3> out) {
    std::array<std::vector<int64_t>, 3> i0, i1;
    std::array<std::vector<double>, 3> w;

    for (int a = 0; a < 3; ++a) {
        const double s = static_cast<double>(in[a]) / out[a];
        i0[a].resize(out[a]);
        i1[a].resize(out[a]);
        w[a].resize(out[a]);

        for (int64_t k = 0; k < out[a]; ++k) {
            const double t = (k + 0.5) * s - 0.5;
            const int64_t f = static_cast<int64_t>(std::floor(t));
            i0[a][k] = std::min<int64_t>(std::max<int64_t>(f, 0), in[a] - 1);
            i1[a][k] = std::min<int64_t>(std::max<int64_t>(f + 1, 0), in[a] - 1);
            w[a][k] = t - f;
        }
    }

    std::vector<uint8_t> res(static_cast<size_t>(out[0] * out[1] * out[2]), 0);

    #pragma omp parallel for schedule(static)

    for (int64_t z = 0; z < out[0]; ++z) {
        for (int64_t y = 0; y < out[1]; ++y) {
            for (int64_t x = 0; x < out[2]; ++x) {
                double acc[256] = {0};
                int lmax = 0;

                for (int c = 0; c < 8; ++c) {
                    const int64_t zz = (c & 4) ? i1[0][z] : i0[0][z];
                    const int64_t yy = (c & 2) ? i1[1][y] : i0[1][y];
                    const int64_t xx = (c & 1) ? i1[2][x] : i0[2][x];
                    const double wt = ((c & 4) ? w[0][z] : 1.0 - w[0][z]) *
                                      ((c & 2) ? w[1][y] : 1.0 - w[1][y]) *
                                      ((c & 1) ? w[2][x] : 1.0 - w[2][x]);
                    const uint8_t l = lab[(zz * in[1] + yy) * in[2] + xx];
                    acc[l] += wt;
                    lmax = std::max<int>(lmax, l);
                }

                uint8_t best = 0;

                for (int l = 1; l <= lmax; ++l) {
                    if (acc[l] >= 0.5) {
                        best = static_cast<uint8_t>(l);
                    }
                }

                res[(z * out[1] + y) * out[2] + x] = best;
            }
        }
    }

    return res;
}

/*******************************************************************************/
/*! \fn    std::vector<uint8_t> cascade_first_stage(...)
    \brief SIAM v0.4 cascade, first (1 mm) stage: its labels on the cropped grid

    Resamples the cropped, z-scored input to \a spacing, runs the first-stage
    models and brings the argmax back to the cropped input grid, as nnU-Net
    exports the first stage before the second reads it: logits resampled
    linearly to the input grid, then the argmax. On MNN OpenCL with one fold
    the logits never leave the GPU (GpuPostLabels).
*/
std::vector<uint8_t> cascade_first_stage(const Volume& cropped,
        std::array<float, 3> spacing_zyx, float spacing,
        const std::vector<std::string>& models, std::array<int64_t, 3> patch,
        int64_t num_classes, int threads, float step_ratio, bool verbose,
        const std::string& device, const std::string& trt_cache_dir,
        const EngineTuning& engine_tuning,
        const std::vector<EngineTuning>& device_tunings,
        const std::vector<float>& workload) {
    const std::array<int64_t, 3> cdim = {cropped.shape[0], cropped.shape[1], cropped.shape[2]};
    const auto shape1 = compute_new_shape(cdim, spacing_zyx, {spacing, spacing, spacing});
    log_tag("stage1", "v0.4 first stage (Z,Y,X) (%" PRId64 ",%" PRId64 ",%" PRId64 ") @ %.3f mm",
                  shape1[0], shape1[1], shape1[2], spacing);
    Volume r1 = resample_cubic(cropped, shape1[0], shape1[1], shape1[2]);

    std::vector<uint8_t> codes(static_cast<size_t>(cdim[0] * cdim[1] * cdim[2]));
    GpuPostLabels post;
    post.dst = cdim;
    post.codes = codes.data();
    LogitsVolume lg = sliding_window(r1, models, patch, num_classes, threads, step_ratio, verbose,
                                           device, trt_cache_dir, engine_tuning, device_tunings, workload, &post);
    r1 = Volume{};

    if (post.done) {
        for (auto& c : codes) {
            c &= 31;
        }

        return codes;
    }

    // host path: per-channel trilinear back to the cropped grid, then argmax
    std::vector<float> best(codes.size(), -std::numeric_limits<float>::infinity());
    Volume tmp;
    tmp.shape = {lg.spat[0], lg.spat[1], lg.spat[2]};
    tmp.data.resize(static_cast<size_t>(lg.cstride()));

    for (int64_t c = 0; c < num_classes; ++c) {
        std::copy_n(lg.channel_ptr(c), lg.cstride(), tmp.data.data());
        Volume v = resample_trilinear(tmp, cdim[0], cdim[1], cdim[2]);
        const int64_t n = static_cast<int64_t>(codes.size());

        #pragma omp parallel for schedule(static)

        for (int64_t i = 0; i < n; ++i) {
            if (c == 0 || v.data[i] > best[i]) {
                best[i] = v.data[i];
                codes[i] = static_cast<uint8_t>(c);
            }
        }
    }

    return codes;
}


}  // namespace siam
