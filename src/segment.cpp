/***************************************************************************//**
**  \file    segment.cpp
**  \brief   siamize's in-memory pipeline (see segment.h), shared by the MEX and
**           the Python module; the steps are those of siamize.cpp's main()
**
**  \copyright Qianqian Fang, 2026; Apache License 2.0, see LICENSE
*******************************************************************************/

#include "segment.h"

#include "siam_log.h"
#include "orient.h"
#include "preprocess.h"
#include "weights.h"
#include "dkatlas.h"
#include "engine.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifndef SIAMIZE_VERSION_STR
#define SIAMIZE_VERSION_STR "0.2.0"
#endif

namespace siam {

namespace {

// a column-major (X, Y, Z) buffer to the canonical (Z, Y, X) volume, by the affine
template <typename SrcT>
void load_volume(const SrcT* src, int64_t X, int64_t Y, int64_t Z,
                 const std::array<float, 16>& affine,
                 Volume& canon_out,
                 std::array<int, 3>& dst, std::array<int, 3>& sgn,
                 std::array<float, 16>& affine_canon_out) {
    axes_to_canonical(affine, dst, sgn);
    copy_reorient_to_canonical<SrcT>(src, X, Y, Z, dst, sgn, canon_out);
    affine_canon_out = canonicalize_affine(affine, dst, sgn, {X, Y, Z});
}

// split a path into its directory (with the separator) and its basename
void split_path(const std::string& p, std::string& dir, std::string& base) {
    const size_t s = p.find_last_of("/\\");
    dir  = s == std::string::npos ? "" : p.substr(0, s + 1);
    base = s == std::string::npos ? p : p.substr(s + 1);
}

}  // namespace

std::string default_fold_name(int k) {
#ifdef SIAMIZE_HAS_MNN
    return "fold_" + std::to_string(k) + "_fp16.mnn";
#else
    return "fold_" + std::to_string(k) + "_fp16.onnx";
#endif
}

SegmentInfo segment(const void* img, VoxelType type, int64_t X, int64_t Y, int64_t Z,
                    const std::array<float, 16>& affine, std::vector<std::string> models,
                    SegmentOptions opts, const SegmentAlloc& alloc) {
    SegmentInfo info;
    info.affine = affine;
    set_verbose(opts.verbose);

    if (models.empty()) {
        models.push_back(default_fold_name(0));
    }

    // SIAM v0.4: fold_<N>* names (the digit shortcuts) are the cascade stage's
    // v04_cascade_fold_<N>*; the first stage's files, unless given, are the matching
    // v04_lowres_*; with lowres those run alone (as siamize.m and the CLI)
    if (opts.siam == 4) {
        const bool derive = opts.models_lowres.empty();

        for (auto& m : models) {
            std::string dir, base;
            split_path(m, dir, base);

            if (base.compare(0, 5, "fold_") == 0) {
                base = "v04_cascade_" + base;
            }

            m = dir + base;

            if (derive) {
                const size_t at = base.find("v04_cascade_");
                opts.models_lowres.push_back(dir + (at == std::string::npos ? base
                                                    : base.substr(0, at) + "v04_lowres_" + base.substr(at + 12)));
            }
        }

        if (opts.lowres) {
            models = opts.models_lowres;
            opts.models_lowres.clear();
        }
    }

    {
        // SIAM v0.4: 9 classes, a 1 mm first stage and a 0.5 mm cascade stage
        // (opts.lowres: the first only); defaults as the CLI's --siam 0.4
        if (opts.siam == 4) {
            if (!opts.classes_set || opts.class_set == ClassSet::SPM) {
                opts.classes = 9;
            }
            if (!opts.classes_set) {
                opts.classes_out = 9;
            }
            if (!opts.patch_set) {
                opts.patch = opts.lowres ? opts.patch1 : std::array<int64_t, 3> {192, 192, 192};
            } else if (opts.lowres) {
                opts.patch1 = opts.patch;
            }
            if (!opts.spacing_set) {
                opts.spacing = opts.lowres ? 1.0f : 0.5f;
            }
        }
        // Same backend / EP gating as siamize.cpp. The MEX inherits
        // opts.device from the caller's struct, so the decision
        // propagates identically.
        WeightVariant weight_variant = WeightVariant::DYNSHAPE;
#ifdef SIAMIZE_HAS_MNN
        // SIAMIZE_BACKEND=mnn: the MNN runtime cannot consume .onnx, so
        // the .mnn bundles are the only valid pre-baked weight sets
        // (fold_<N>_fp16.mnn from mnn_f16, _fp32.mnn from mnn_n3d).
        weight_variant = WeightVariant::MNN;
#elif defined(SIAMIZE_HAS_COREML)

        if (opts.device == "coreml" || opts.device == "auto") {
            weight_variant = WeightVariant::COREML;
        }

#else

        if (opts.device == "coreml") {
            weight_variant = WeightVariant::COREML;
        }

#endif

        for (auto& m : models) {
            m = resolve_model_path(m, opts.verbose, weight_variant);
        }

        for (auto& m : opts.models_lowres) {
            m = resolve_model_path(m, opts.verbose, weight_variant);
        }

        // ----- Lowmem preset (manual or auto-detected) ---------------------
        // Mirrors the CLI auto-safe block. opts.lowmem forces the
        // preset; otherwise we detect tight host RAM via /proc/meminfo
        // and tight GPU VRAM via nvidia-smi.
#ifdef SIAMIZE_HAS_MNN
        bool gpu_active = (opts.device == "auto" ||
                           opts.device == "opencl" ||
                           opts.device == "vulkan" ||
                           opts.device == "metal");
#else
        bool gpu_active = (opts.device == "auto" ||
                           opts.device == "cuda" ||
                           opts.device == "tensorrt");
#endif
        long avail_ram_mb_l  = 0;
        long avail_vram_mb_l = 0;
#ifdef __linux__
        {
            FILE* mf = fopen("/proc/meminfo", "r");

            if (mf) {
                char ln[128];

                while (fgets(ln, sizeof(ln), mf)) {
                    if (std::strncmp(ln, "MemAvailable:", 13) == 0) {
                        long kb = 0;

                        if (sscanf(ln, "MemAvailable: %ld kB", &kb) == 1) {
                            avail_ram_mb_l = kb / 1024;
                        }

                        break;
                    }
                }

                fclose(mf);
            }
        }
#elif defined(_WIN32)
        {
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);

            if (GlobalMemoryStatusEx(&ms)) {
                avail_ram_mb_l = static_cast<long>(
                                     ms.ullAvailPhys / (1024ULL * 1024ULL));
            }
        }
#endif

        if (gpu_active) {
#ifdef _WIN32
            FILE* nv = _popen("nvidia-smi --query-gpu=memory.free "
                              "--format=csv,noheader,nounits 2>NUL", "r");
#else
            FILE* nv = popen("nvidia-smi --query-gpu=memory.free "
                             "--format=csv,noheader,nounits 2>/dev/null", "r");
#endif

            if (nv) {
                char ln[64] = {0};

                if (fgets(ln, sizeof(ln), nv)) {
                    long parsed = 0;

                    if (sscanf(ln, "%ld", &parsed) == 1 && parsed > 0) {
                        avail_vram_mb_l = parsed;
                    }
                }

#ifdef _WIN32
                _pclose(nv);
#else
                pclose(nv);
#endif
            }
        }

        bool ram_tight  = opts.lowmem
                          || (avail_ram_mb_l  > 0 && avail_ram_mb_l  < 14 * 1024);
        bool vram_tight = (opts.lowmem && gpu_active)
                          || (avail_vram_mb_l > 0 && avail_vram_mb_l < 12 * 1024);

        // Patch shrink: same tiering as the CLI's main() block.
        // 128x128x96 only kicks in on really tight GPUs (< 8 GB);
        // for 8-12 GB GPUs we stay at 192x192x128, which more than
        // triples tile count vs the canonical 256x256x192 but avoids
        // the 12.5x explosion the 128x128x96 tier would cause.
        {
            bool patch_shrink_allowed = opts.lowmem;
#ifdef SIAMIZE_HAS_MNN
            patch_shrink_allowed = true;
#endif
            const bool vram_very_tight = gpu_active
                                         && avail_vram_mb_l > 0
                                         && avail_vram_mb_l < 8 * 1024;

            if (opts.siam == 4) {
                // as the CLI: v0.4's patches fit an 8 GB GPU, smaller ones cost
                // accuracy; only a small GPU or a RAM-tight CPU run shrinks them
                const bool gpu_small = gpu_active && avail_vram_mb_l > 0 && avail_vram_mb_l < 7 * 1024;
                const bool gpu_tiny  = gpu_active && avail_vram_mb_l > 0 && avail_vram_mb_l < 5 * 1024;
                if (patch_shrink_allowed && !opts.patch_set && gpu_tiny) {
                    opts.patch = opts.patch1 = {128, 128, 96};
                } else if (patch_shrink_allowed && !opts.patch_set && (gpu_small || (!gpu_active && ram_tight))) {
                    opts.patch = opts.patch1 = {160, 160, 128};
                }
            } else if (patch_shrink_allowed && !opts.patch_set
                    && (ram_tight || vram_tight)) {
                if (vram_very_tight) {
                    opts.patch = {128, 128, 96};
                } else {
                    opts.patch = {192, 192, 128};
                }
            }
        }

        if (ram_tight) {
            if (!opts.cpu_arena_set) {
                opts.engine_tuning.cpu_arena = false;
            }
        }

        if (vram_tight) {
            if (!opts.cudnn_max_workspace_set) {
                opts.engine_tuning.cudnn_max_workspace = 0;
            }

            if (!opts.gpu_mem_limit_set) {
                opts.engine_tuning.gpu_mem_limit_bytes = 6ull * 1024 * 1024 * 1024;
            }
        }

        // Match the CLI: auto -> min(hardware_concurrency, 16). When
        // ram_tight is in effect (manual --lowmem or detected tight
        // RAM), the auto-cap drops to 8 to halve thread-local scratch.
        bool threads_auto = (opts.threads <= 0);

        if (threads_auto) {
            unsigned hc = std::thread::hardware_concurrency();
            int detected = (hc > 0) ? static_cast<int>(hc) : 4;
            const int auto_cap = ram_tight ? 8 : 16;
            opts.threads = std::min(detected, auto_cap);
        }

        if (opts.verbose) {
            log_tag("siamize",
                          "v" SIAMIZE_VERSION_STR "  device=%s  threads=%d%s%s%s%s",
                          opts.device.c_str(), opts.threads,
                          threads_auto ? " (auto)" : "",
                          opts.tpm ? "  tpm" : "",
                          opts.engine_tuning.cpu_arena ? "" : "  no-arena",
                          opts.lowmem ? "  lowmem" : "");

            if (ram_tight || vram_tight) {
                const char* source = opts.lowmem ? "opts.lowmem=true"
                                     : "memory-tight host detected";
                log_hint("lowmem preset applied (%s)", source);
            }
        }

#ifdef SIAMIZE_HAS_MNN
        // as the CLI: the engines (model + session + kernels) are built in a background
        // thread while the input is reoriented and preprocessed, the first stage's
        // first; every fold's, one ahead of the running one, with >= 20 GB of VRAM
        // (two sessions on the GPU). SIAMIZE_ENGINE_PREFETCH=0: the model parse only.
        {
            const char* ep = std::getenv("SIAMIZE_ENGINE_PREFETCH");
            const std::vector<std::string>& first = opts.models_lowres.empty() ? models : opts.models_lowres;
            const std::string cached = first.empty() ? std::string() : cached_model_path(first[0], WeightVariant::MNN);
            const std::string second = opts.models_lowres.empty() || models.empty() ? std::string()
                                       : cached_model_path(models[0], WeightVariant::MNN);
            const bool ahead = avail_vram_mb_l >= 20 * 1024;

            if (!(ep && ep[0] == '0') && opts.device_tunings.size() <= 1 && !cached.empty()) {
                std::vector<std::pair<std::string, std::array<int64_t, 3>>> items;

                for (const auto& m : opts.models_lowres) {
                    const std::string c = cached_model_path(m, WeightVariant::MNN);

                    if (c.empty() || (!items.empty() && !ahead)) {
                        break;
                    }

                    items.emplace_back(c, opts.patch1);
                }

                for (const auto& m : models) {
                    const std::string c = cached_model_path(m, WeightVariant::MNN);

                    if (c.empty() || (!items.empty() && !ahead)) {
                        break;
                    }

                    items.emplace_back(c, opts.patch);
                }

                if (!second.empty() && !ahead) {
                    prefetch_model(second, opts.device, opts.engine_tuning.mnn_buffer);
                }

                prefetch_engines(items, opts.threads, opts.device, opts.engine_tuning, opts.verbose);
            } else {
                if (!cached.empty()) {
                    prefetch_model(cached, opts.device, opts.engine_tuning.mnn_buffer);
                }

                if (!second.empty()) {
                    prefetch_model(second, opts.device, opts.engine_tuning.mnn_buffer);
                }
            }
        }
#endif

        // ---- reorient to canonical (Z, Y, X) -----------------------------
        Volume canon;
        std::array<int, 3> dst{}, sgn{};
        std::array<float, 16> affine_canon{};

        switch (type) {
#define SIAM_LOAD_(T)  load_volume<T>(static_cast<const T*>(img), X, Y, Z, affine, canon, dst, sgn, affine_canon); break
            case VoxelType::F64: SIAM_LOAD_(double);
            case VoxelType::F32: SIAM_LOAD_(float);
            case VoxelType::U8:  SIAM_LOAD_(uint8_t);
            case VoxelType::I8:  SIAM_LOAD_(int8_t);
            case VoxelType::I16: SIAM_LOAD_(int16_t);
            case VoxelType::U16: SIAM_LOAD_(uint16_t);
            case VoxelType::I32: SIAM_LOAD_(int32_t);
            case VoxelType::U32: SIAM_LOAD_(uint32_t);
#undef SIAM_LOAD_
            default:
                throw std::runtime_error("img dtype not supported");
        }

        // ---- pipeline (same as siamize.cpp main) -------------------------
        std::array<int64_t, 3> shape_canon = {
            canon.shape[0], canon.shape[1], canon.shape[2]
        };

        // the DK parcellation: merged into the labels (parcel_merge), or the 3rd output (parcel 'dk')
        const bool want_dk = opts.parcel_merge || !opts.parcel.empty();

        if (want_dk && opts.tpm) {
            throw std::runtime_error("parcel / parcel_merge need a label output (not tpm)");
        }

        // DKatlas reads the whole input (canonical) and its affine
        NiftiImage t1;

        if (want_dk) {
            t1.volume = canon;
            t1.affine_canon = affine_canon;
        }

        const int dk_device = opts.device == "cpu" ? -1 : 0;   // (0: the first OpenCL GPU)
        // DK on the cortical GM of `gm` (1 there) on the grid (shape, affine), canonical (Z, Y, X):
        // merged into `labels` (parcel_merge), else returned
        auto run_dk = [&](const std::array<int64_t, 3>& shape, const std::array<float, 16>& aff,
        const uint8_t* gm, uint8_t* labels) {
            NiftiImage grid;
            grid.volume.shape = shape;
            grid.affine_canon = aff;
            DKStats st;
            const std::vector<uint8_t> par = dk_parcellate(t1, grid, gm, 1, opts.parcel_weights,
                                             dk_device, st);
            log_tag("parcel", "DKatlas on %s", st.device.c_str());
            log_tag("parcel", "DKatlas %.1fs (%d classes); GM %" PRId64 ": %.1f%% inside a DK cortical "
                          "label, %.1f%% grown through the GM, %" PRId64 " unreached",
                          st.seconds_net, st.classes, st.gm, st.gm ? 100.0 * st.direct / st.gm : 0.0,
                          st.gm ? 100.0 * st.grown / st.gm : 0.0, st.unreached);

            if (opts.parcel_merge) {
                for (size_t i = 0; i < par.size(); ++i) {
                    if (par[i]) {
                        labels[i] = static_cast<uint8_t>(DK_MERGE_OFFSET + par[i]);
                    }
                }

                log_tag("parcel", "merged into the labels as %d + the DK index", DK_MERGE_OFFSET);
            }

            return par;
        };

        auto crop = crop_to_nonzero(canon);
        canon = Volume{};   // free

        zscore_inplace(crop.cropped);

        std::array<float, 3> spacing_zyx_in = {
            std::fabs(affine_canon[10]),
            std::fabs(affine_canon[5]),
            std::fabs(affine_canon[0]),
        };
        std::array<float, 3> spacing_new = {opts.spacing, opts.spacing, opts.spacing};
        auto new_shape = compute_new_shape(
        {crop.cropped.shape[0], crop.cropped.shape[1], crop.cropped.shape[2]},
        spacing_zyx_in, spacing_new);

        Volume resampled = resample_cubic(
                                     crop.cropped, new_shape[0], new_shape[1], new_shape[2]);

        // v0.4 cascade: the first stage, its labels on the final grid as the
        // second stage's extra input channels (as the CLI)
        std::vector<uint8_t> prev_labels;
        const bool cascade = opts.siam == 4 && !opts.lowres;

        if (cascade) {
            const std::array<int64_t, 3> cdim = {crop.cropped.shape[0], crop.cropped.shape[1], crop.cropped.shape[2]};
            std::vector<uint8_t> lab1 = cascade_first_stage(
                                            crop.cropped, spacing_zyx_in, 1.0f, opts.models_lowres, opts.patch1,
                                            opts.classes, opts.threads, opts.step, opts.verbose, opts.device,
                                            opts.trt_cache, opts.engine_tuning, opts.device_tunings, opts.workload);
            prev_labels = resize_labels(lab1, cdim, new_shape);
        }
        crop.cropped = Volume{};

        // as the CLI: for the label output, the engine may normalize, resample back
        // and argmax on the device (MNN OpenCL), returning one code per cropped-grid
        // voxel (argmax | SPM-6 bin << 5) instead of the logits volume
        std::vector<uint8_t> post_codes;
        GpuPostLabels gpu_post;
        const int8_t* spm_map = spm6_map(opts.classes);

        if (!opts.tpm && !opts.upsample && opts.classes <= 32 &&
                (opts.class_set == ClassSet::CUSTOM_N || (opts.class_set == ClassSet::SPM && spm_map))) {
            gpu_post.dst = {crop.bbox[0][1] - crop.bbox[0][0], crop.bbox[1][1] - crop.bbox[1][0],
                            crop.bbox[2][1] - crop.bbox[2][0]
                           };
            gpu_post.spm_map = opts.class_set == ClassSet::SPM ? spm_map : nullptr;
            post_codes.resize(static_cast<size_t>(gpu_post.dst[0] * gpu_post.dst[1] * gpu_post.dst[2]));
            gpu_post.codes = post_codes.data();
        }

        LogitsVolume logits = sliding_window(
                                        resampled, models, opts.patch, opts.classes,
                                        opts.threads, opts.step, opts.verbose,
                                        opts.device, opts.trt_cache, opts.engine_tuning,
                                        opts.device_tunings, opts.workload, gpu_post.codes ? &gpu_post : nullptr,
                                        cascade ? &prev_labels : nullptr,
                                        cascade ? static_cast<int>(opts.classes - 1) : 0);
        resampled = Volume{};

        const int64_t cZ = crop.bbox[0][1] - crop.bbox[0][0];
        const int64_t cY = crop.bbox[1][1] - crop.bbox[1][0];
        const int64_t cX = crop.bbox[2][1] - crop.bbox[2][0];

        // ---- Upsample branch: skip back-resample, return output at the
        //      internal inference resolution (canonical RAS, full canonical
        //      extent). Mirrors siamize.cpp --upsample. Output is column-major
        //      (X, Y, Z[, C]); info.affine is the new grid's 4x4 affine.
        if (opts.upsample) {
            // Full canonical shape at the inference spacing. compute_new_shape
            // takes (Z, Y, X) shape + (Z, Y, X) input spacing + (Z, Y, X)
            // target spacing -- same convention used for the cropped resample
            // above.
            const std::array<float, 3> target_zyx = {
                opts.spacing, opts.spacing, opts.spacing
            };
            auto full_up_shape = compute_new_shape(
                                     shape_canon, spacing_zyx_in, target_zyx);

            // bbox_lo_up: where the (cropped, network-resampled) region sits
            // inside the full upsampled canonical grid. Per-axis floor of
            // bbox_lo scaled by input_spacing / target_spacing.
            std::array<int64_t, 3> bbox_lo_up{};

            for (int i = 0; i < 3; ++i) {
                bbox_lo_up[i] = static_cast<int64_t>(std::llround(
                        static_cast<double>(crop.bbox[i][0]) *
                        spacing_zyx_in[i] / target_zyx[i]));
            }

            const std::array<int64_t, 3> net_extent = {
                logits.spat[0], logits.spat[1], logits.spat[2]
            };
            std::array<int64_t, 3> bbox_hi_up{};

            for (int i = 0; i < 3; ++i) {
                bbox_hi_up[i] = std::min(bbox_lo_up[i] + net_extent[i],
                                         full_up_shape[i]);
            }

            // Upsampled-grid affine. Columns indexed by world-axis (X, Y, Z =
            // i=0..2); zooms_canon there is in world-axis order, the REVERSE
            // of spacing_zyx_in (which is canonical voxel order Z, Y, X).
            const std::array<float, 3> zooms_canon = {
                spacing_zyx_in[2], spacing_zyx_in[1], spacing_zyx_in[0]
            };
            std::array<float, 16> A_up{};
            A_up[15] = 1.0f;

            for (int r = 0; r < 3; ++r) {
                float origin_shift = 0.0f;

                for (int i = 0; i < 3; ++i) {
                    const float scale = opts.spacing / zooms_canon[i];
                    A_up[r * 4 + i] = affine_canon[r * 4 + i] * scale;
                    origin_shift += affine_canon[r * 4 + i] * 0.5f * (scale - 1.0f);
                }

                A_up[r * 4 + 3] = affine_canon[r * 4 + 3] + origin_shift;
            }

            log_tag("upsample",
                          "full canonical at %.3f mm  (Z,Y,X) (%" PRId64 ",%"
                          PRId64 ",%" PRId64 ")  bbox lo (%" PRId64 ",%"
                          PRId64 ",%" PRId64 ")",
                          opts.spacing,
                          full_up_shape[0], full_up_shape[1], full_up_shape[2],
                          bbox_lo_up[0], bbox_lo_up[1], bbox_lo_up[2]);

            const int64_t Zup = full_up_shape[0];
            const int64_t Yup = full_up_shape[1];
            const int64_t Xup = full_up_shape[2];
            const int64_t plane_up = Yup * Xup;

            const int64_t lzN = logits.spat[0];
            const int64_t lyN = logits.spat[1];
            const int64_t lxN = logits.spat[2];

            if (opts.tpm) {
                // softmax + optional SPM merge at network resolution.
                // See the non-upsample TPM branch below for the rationale on
                // the per-voxel scratch buffer pattern; same logic applies.
                const bool spm = (opts.class_set == ClassSet::SPM);
                const float inv_T = 1.0f / opts.tpm_temperature;
                const int64_t N_net = lzN * lyN * lxN;

                #pragma omp parallel for schedule(static)

                for (int64_t i = 0; i < N_net; ++i) {
                    float m = logits.channel_ptr(0)[i] * inv_T;

                    for (int64_t c = 1; c < opts.classes; ++c) {
                        float v = logits.channel_ptr(c)[i] * inv_T;

                        if (v > m) {
                            m = v;
                        }
                    }

                    float s = 0.0f;

                    for (int64_t c = 0; c < opts.classes; ++c) {
                        float e = std::exp(logits.channel_ptr(c)[i] * inv_T - m);
                        logits.channel_ptr(c)[i] = e;
                        s += e;
                    }

                    float invs = 1.0f / s;

                    for (int64_t c = 0; c < opts.classes; ++c) {
                        logits.channel_ptr(c)[i] *= invs;
                    }

                    if (spm) {
                        float spm_bin[SPM6_NUM_CLASSES] = {0, 0, 0, 0, 0, 0};

                        for (int64_t c = 0; c < opts.classes; ++c) {
                            spm_bin[spm6_map(opts.classes)[c]] += logits.channel_ptr(c)[i];
                        }

                        for (int64_t b = 0; b < SPM6_NUM_CLASSES; ++b) {
                            logits.channel_ptr(b)[i] = spm_bin[b];
                        }
                    }
                }

                // Allocate MATLAB 4D output [Xup, Yup, Zup, C] (column-major
                // matches canonical X-fastest layout). Background channel
                // starts at 1.0 outside the bbox (channel 0 default, or
                // channel 5 = Air in SPM ordering).
                const int64_t out_classes = opts.classes_out;
                const int64_t bg_channel  = spm
                                            ? SPM6_AIR_CHANNEL
                                            : 0;
                info.dims = {Xup, Yup, Zup, out_classes};
                float* tpm_ptr = static_cast<float*>(alloc(1, info.dims));
                const int64_t per_chan_up = Xup * Yup * Zup;
                std::fill_n(tpm_ptr + bg_channel * per_chan_up, per_chan_up, 1.0f);

                for (int64_t c = 0; c < out_classes; ++c) {
                    const float* src = logits.channel_ptr(c);
                    float* dst_chan = tpm_ptr + c * per_chan_up;

                    for (int64_t z = bbox_lo_up[0]; z < bbox_hi_up[0]; ++z) {
                        const int64_t lz = z - bbox_lo_up[0];

                        for (int64_t y = bbox_lo_up[1]; y < bbox_hi_up[1]; ++y) {
                            const int64_t ly = y - bbox_lo_up[1];
                            const int64_t copy_n_x = bbox_hi_up[2] - bbox_lo_up[2];
                            std::copy_n(
                                &src[lz * lyN * lxN + ly * lxN],
                                copy_n_x,
                                &dst_chan[z * plane_up + y * Xup + bbox_lo_up[2]]);
                        }
                    }
                }
            } else {
                // Labels: argmax (SPM-aware) at network resolution, then
                // bbox-copy into the upsampled canonical buffer; outside the
                // bbox is label 0, the background (Air with --classes spm).
                const bool spm = (opts.class_set == ClassSet::SPM);
                const uint8_t bg_label = 0;   // the background (Air with --classes spm: SPM6_LABEL)
                info.dims = {Xup, Yup, Zup, 1};
                uint8_t* out_ptr = static_cast<uint8_t*>(alloc(0, info.dims));
                std::fill_n(out_ptr,
                            static_cast<size_t>(Xup) * Yup * Zup, bg_label);
                // parcel_merge with --classes spm: the cortex is SIAM's own GM (the 18-class argmax)
                std::vector<uint8_t> cortex_up;

                if (spm && want_dk) {
                    cortex_up.assign(static_cast<size_t>(Xup) * Yup * Zup, 0);
                }

                #pragma omp parallel for schedule(static) collapse(2)

                for (int64_t z = bbox_lo_up[0]; z < bbox_hi_up[0]; ++z) {
                    for (int64_t y = bbox_lo_up[1]; y < bbox_hi_up[1]; ++y) {
                        const int64_t lz = z - bbox_lo_up[0];
                        const int64_t ly = y - bbox_lo_up[1];

                        for (int64_t x = bbox_lo_up[2]; x < bbox_hi_up[2]; ++x) {
                            const int64_t lx = x - bbox_lo_up[2];
                            const int64_t i_net = lz * lyN * lxN + ly * lxN + lx;
                            int best = 0;

                            if (spm) {
                                float M = logits.channel_ptr(0)[i_net];
                                int top = 0;

                                for (int64_t c = 1; c < opts.classes; ++c) {
                                    float v = logits.channel_ptr(c)[i_net];

                                    if (v > M) {
                                        M = v;
                                        top = static_cast<int>(c);
                                    }
                                }

                                if (!cortex_up.empty()) {
                                    cortex_up[z * plane_up + y * Xup + x] = top == 1;
                                }

                                float bin[SPM6_NUM_CLASSES] = {0, 0, 0, 0, 0, 0};

                                for (int64_t c = 0; c < opts.classes; ++c) {
                                    bin[spm6_map(opts.classes)[c]] +=
                                        std::exp(logits.channel_ptr(c)[i_net] - M);
                                }

                                float bestv = bin[0];

                                for (int64_t b = 1; b < SPM6_NUM_CLASSES; ++b) {
                                    if (bin[b] > bestv) {
                                        bestv = bin[b];
                                        best = static_cast<int>(b);
                                    }
                                }
                            } else {
                                float bestv = logits.channel_ptr(0)[i_net];

                                for (int64_t c = 1; c < opts.classes; ++c) {
                                    float v = logits.channel_ptr(c)[i_net];

                                    if (v > bestv) {
                                        bestv = v;
                                        best = static_cast<int>(c);
                                    }
                                }
                            }

                            out_ptr[z * plane_up + y * Xup + x] =
                                spm ? SPM6_LABEL[best] : static_cast<uint8_t>(best);
                        }
                    }
                }

                if (want_dk) {
                    const std::vector<uint8_t> par = run_dk({Zup, Yup, Xup}, A_up, spm ? cortex_up.data() : out_ptr,
                                                            out_ptr);

                    if (!opts.parcel_merge) {   // (the same canonical layout as the labels)
                        std::copy(par.begin(), par.end(), static_cast<uint8_t*>(alloc(2, info.dims)));
                        info.has_dk = true;
                    }
                }
            }

            info.affine = A_up;
            info.upsampled = true;
            info.class_set = opts.class_set;
            info.classes_out = static_cast<int>(opts.classes_out);
            return info;
        }

        // ---- end upsample branch; non-upsample path below ----

        LogitsVolume logits_back;

        if (!gpu_post.done) {
            logits_back.resize(opts.classes, cZ, cY, cX);
            Volume tmp_in;
            tmp_in.shape = {logits.spat[0], logits.spat[1], logits.spat[2]};
            tmp_in.data.resize(static_cast<size_t>(logits.cstride()));

            for (int64_t c = 0; c < opts.classes; ++c) {
                std::copy_n(logits.channel_ptr(c), logits.cstride(), tmp_in.data.data());
                Volume v = resample_trilinear(
                                     tmp_in, logits_back.spat[0], logits_back.spat[1], logits_back.spat[2]);
                std::copy_n(v.data.data(), v.numel(), logits_back.channel_ptr(c));
            }
        }
        logits = LogitsVolume{};

        const int64_t Zc = shape_canon[0], Yc = shape_canon[1], Xc = shape_canon[2];

        if (opts.tpm) {
            // ---- TPM mode: softmax -> (optional SPM merge) ->
            //               un-crop -> reorient -> 4D float32 ----
            // See siamize.cpp for the rationale on the per-voxel
            // SPM merge running in-place inside the softmax loop.
            const bool spm = (opts.class_set == ClassSet::SPM);
            const float inv_T = 1.0f / opts.tpm_temperature;
            const int64_t N = cZ * cY * cX;

            #pragma omp parallel for schedule(static)

            for (int64_t i = 0; i < N; ++i) {
                float m = logits_back.channel_ptr(0)[i] * inv_T;

                for (int64_t c = 1; c < opts.classes; ++c) {
                    float v = logits_back.channel_ptr(c)[i] * inv_T;

                    if (v > m) {
                        m = v;
                    }
                }

                float s = 0.0f;

                for (int64_t c = 0; c < opts.classes; ++c) {
                    float e = std::exp(logits_back.channel_ptr(c)[i] * inv_T - m);
                    logits_back.channel_ptr(c)[i] = e;
                    s += e;
                }

                float invs = 1.0f / s;

                for (int64_t c = 0; c < opts.classes; ++c) {
                    logits_back.channel_ptr(c)[i] *= invs;
                }

                if (spm) {
                    float spm_bin[SPM6_NUM_CLASSES] = {0, 0, 0, 0, 0, 0};

                    for (int64_t c = 0; c < opts.classes; ++c) {
                        spm_bin[spm6_map(opts.classes)[c]] += logits_back.channel_ptr(c)[i];
                    }

                    for (int64_t b = 0; b < SPM6_NUM_CLASSES; ++b) {
                        logits_back.channel_ptr(b)[i] = spm_bin[b];
                    }
                }
            }

            // Un-crop into canonical (C, Zc, Yc, Xc); outside bbox =
            // [1, 0, ...] in default (background-first) ordering, or
            // [0, 0, 0, 0, 0, 1] in SPM ordering (Air at channel 5).
            const int64_t out_classes  = opts.classes_out;
            const int64_t bg_chan_tpm  = spm ? SPM6_AIR_CHANNEL : 0;
            std::vector<float> tpm_canon(
                static_cast<size_t>(out_classes) * Zc * Yc * Xc, 0.0f);
            std::fill_n(tpm_canon.data() + bg_chan_tpm * Zc * Yc * Xc,
                        Zc * Yc * Xc, 1.0f);

            for (int64_t c = 0; c < out_classes; ++c) {
                const float* src = logits_back.channel_ptr(c);
                float* dst_chan = tpm_canon.data() + c * Zc * Yc * Xc;

                for (int64_t z = 0; z < cZ; ++z) {
                    for (int64_t y = 0; y < cY; ++y) {
                        std::copy_n(
                            &src[z * cY * cX + y * cX],
                            cX,
                            &dst_chan[(z + crop.bbox[0][0]) * Yc * Xc +
                                                            (y + crop.bbox[1][0]) * Xc +
                                                            crop.bbox[2][0]]);
                    }
                }
            }

            // Allocate the MATLAB 4D output (single, [X, Y, Z, C]) and
            // reorient each channel to input-axis order.
            info.dims = {X, Y, Z, out_classes};
            float* tpm_ptr = static_cast<float*>(alloc(1, info.dims));
            const int64_t per_chan_out = X * Y * Z;
            const int64_t per_chan_in  = Zc * Yc * Xc;

            for (int64_t c = 0; c < out_classes; ++c) {
                copy_reorient_from_canonical<float, float>(
                    tpm_canon.data() + c * per_chan_in,
                    Zc, Yc, Xc,
                    X, Y, Z, dst, sgn,
                    tpm_ptr + c * per_chan_out);
            }
        } else {
            // ---- Labels mode: argmax -> un-crop -> reorient -> 3D uint8 ---
            // --classes spm: see siamize.cpp for why argmax-on-logits
            // doesn't commute with the SPM merge. Use exp-sum-per-bin
            // and argmax that; skip the divide-by-Z since argmax is
            // scale invariant.
            const bool spm_labels = (opts.class_set == ClassSet::SPM);
            const uint8_t bg_label = 0;   // the background (Air with --classes spm: SPM6_LABEL)
            std::vector<uint8_t> labels_crop(static_cast<size_t>(cZ) * cY * cX, bg_label);
            // parcel_merge with --classes spm: the cortex is SIAM's own GM (the 18-class argmax)
            std::vector<uint8_t> cortex_crop;

            if (spm_labels && want_dk) {
                cortex_crop.assign(labels_crop.size(), 0);
            }

            if (gpu_post.done) {
                // the codes from the GPU: argmax | (SPM-6 bin << 5)
                #pragma omp parallel for schedule(static)

                for (int64_t i = 0; i < static_cast<int64_t>(labels_crop.size()); ++i) {
                    const uint8_t code = post_codes[i];

                    if (!cortex_crop.empty()) {
                        cortex_crop[i] = (code & 31) == 1;
                    }

                    labels_crop[i] = spm_labels ? SPM6_LABEL[code >> 5] : static_cast<uint8_t>(code & 31);
                }
            }

            #pragma omp parallel for schedule(static)

            for (int64_t z = 0; z < (gpu_post.done ? 0 : cZ); ++z) {
                for (int64_t y = 0; y < cY; ++y) {
                    for (int64_t x = 0; x < cX; ++x) {
                        int64_t i = z * cY * cX + y * cX + x;
                        int best = 0;

                        if (spm_labels) {
                            float M = logits_back.channel_ptr(0)[i];
                            int top = 0;

                            for (int64_t c = 1; c < opts.classes; ++c) {
                                float v = logits_back.channel_ptr(c)[i];

                                if (v > M) {
                                    M = v;
                                    top = static_cast<int>(c);
                                }
                            }

                            if (!cortex_crop.empty()) {
                                cortex_crop[i] = top == 1;
                            }

                            float bin[SPM6_NUM_CLASSES] = {0, 0, 0, 0, 0, 0};

                            for (int64_t c = 0; c < opts.classes; ++c) {
                                bin[spm6_map(opts.classes)[c]] +=
                                    std::exp(logits_back.channel_ptr(c)[i] - M);
                            }

                            float bestv = bin[0];

                            for (int64_t b = 1; b < SPM6_NUM_CLASSES; ++b) {
                                if (bin[b] > bestv) {
                                    bestv = bin[b];
                                    best = static_cast<int>(b);
                                }
                            }
                        } else {
                            float bestv = logits_back.channel_ptr(0)[i];

                            for (int64_t c = 1; c < opts.classes; ++c) {
                                float v = logits_back.channel_ptr(c)[i];

                                if (v > bestv) {
                                    bestv = v;
                                    best = static_cast<int>(c);
                                }
                            }
                        }

                        labels_crop[i] = spm_labels ? SPM6_LABEL[best] : static_cast<uint8_t>(best);
                    }
                }
            }

            std::vector<uint8_t> labels_canon(
                static_cast<size_t>(Zc) * Yc * Xc, bg_label);
            std::vector<uint8_t> cortex_canon(cortex_crop.empty() ? 0 : labels_canon.size(), 0);

            for (int64_t z = 0; z < cZ; ++z) {
                for (int64_t y = 0; y < cY; ++y) {
                    const int64_t to = (z + crop.bbox[0][0]) * Yc * Xc + (y + crop.bbox[1][0]) * Xc + crop.bbox[2][0];
                    std::copy_n(&labels_crop[z * cY * cX + y * cX], cX, &labels_canon[to]);

                    if (!cortex_crop.empty()) {
                        std::copy_n(&cortex_crop[z * cY * cX + y * cX], cX, &cortex_canon[to]);
                    }
                }
            }

            std::vector<uint8_t> par;

            if (want_dk) {
                par = run_dk({Zc, Yc, Xc}, affine_canon, spm_labels ? cortex_canon.data() : labels_canon.data(),
                             labels_canon.data());
            }

            info.dims = {X, Y, Z, 1};
            uint8_t* out_ptr = static_cast<uint8_t*>(alloc(0, info.dims));

            copy_reorient_from_canonical<uint8_t>(
                labels_canon.data(),
                Zc, Yc, Xc,
                X, Y, Z,
                dst, sgn,
                out_ptr);

            if (!par.empty() && !opts.parcel_merge) {   // the DK map, in the input's axis order
                copy_reorient_from_canonical<uint8_t>(par.data(), Zc, Yc, Xc, X, Y, Z, dst, sgn,
                        static_cast<uint8_t*>(alloc(2, info.dims)));
                info.has_dk = true;
            }
        }
        info.class_set = opts.class_set;
        info.classes_out = static_cast<int>(opts.classes_out);
        return info;
    }
}

}  // namespace siam
