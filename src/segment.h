/***************************************************************************//**
**  \file    segment.h
**  \brief   siamize's in-memory pipeline: a voxel array in, labels / TPMs out
**
**  Shared by the MATLAB / Octave MEX (siamize_mex.cpp) and the Python module
**  (python/siamize_python.cpp): reorient to canonical, crop, z-score, resample,
**  the SIAM v0.4 first stage when cascading, the sliding window, then argmax or
**  softmax (with the optional SPM-6 merge and DK parcellation) back on the
**  input grid (or on the inference grid with `upsample`).
**
**  \copyright Qianqian Fang, 2026; Apache License 2.0, see LICENSE
*******************************************************************************/

#ifndef SIAMIZE_SEGMENT_H
#define SIAMIZE_SEGMENT_H

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "siam.h"
#include "sliding.h"

namespace siam {

/** \brief Options of segment(); defaults are the CLI's */
struct SegmentOptions {
    std::string device = "auto";                       /**< "auto" | "cpu" | "opencl" | "vulkan" | "cuda" | ... */
    int threads = 0;                                   /**< 0: min(hardware threads, 16; 8 when RAM is tight) */
    std::array<int64_t, 3> patch = {256, 256, 192};    /**< sliding-window patch (Z, Y, X) */
    float spacing = 0.75f;                             /**< inference voxel size, mm */
    int64_t classes = 18;                              /**< network output channels */
    int64_t classes_out = 18;                          /**< returned channels (6 with SPM) */
    ClassSet class_set = ClassSet::CUSTOM_N;           /**< SPM: merge to the 6 SPM tissues */
    std::string trt_cache;                             /**< TensorRT engine cache directory */
    bool verbose = true;                               /**< progress lines (stderr / mexPrintf) */
    EngineTuning engine_tuning;                        /**< device id, memory knobs, MNN precision ... */
    std::vector<EngineTuning> device_tunings;          /**< 2+ devices (a '0101' mask): one per device */
    std::vector<float> workload;                       /**< the devices' tile shares */
    float step = 0.5f;                                 /**< sliding-window stride / patch */
    bool tpm = false;                                  /**< 4D float32 probabilities instead of labels */
    float tpm_temperature = 1.0f;                      /**< softmax temperature */
    bool upsample = false;                             /**< return the inference grid (canonical RAS) */
    bool parcel_merge = false;                         /**< DK parcellation merged into the labels */
    std::string parcel;                                /**< "dk": the DK map as an extra output */
    std::string parcel_weights;                        /**< other DKatlas weights */
    int siam = 3;                                      /**< model generation: 3 = SIAM v0.3, 4 = v0.4 */
    bool lowres = false;                               /**< v0.4: the 1 mm first stage only */
    std::vector<std::string> models_lowres;            /**< v0.4 first-stage files (default: from models) */
    std::array<int64_t, 3> patch1 = {224, 192, 160};   /**< v0.4 first-stage patch */
    bool lowmem = false;                               /**< force the low-memory preset */
    // set by the caller when the option was given explicitly (the presets keep them)
    bool spacing_set = false, classes_set = false, patch_set = false, threads_set = false;
    bool cpu_arena_set = false, cudnn_max_workspace_set = false, gpu_mem_limit_set = false;
};

/** \brief Voxel types segment() reads */
enum class VoxelType { F64, F32, U8, I8, I16, U16, I32, U32 };

/** \brief What segment() returns besides the arrays it filled */
struct SegmentInfo {
    std::array<int64_t, 4> dims = {0, 0, 0, 1};        /**< output (X, Y, Z, C); C = 1 for labels */
    std::array<float, 16> affine{};                    /**< the output grid's affine, row-major 4x4 */
    bool upsampled = false;                            /**< the output is the inference grid */
    bool has_dk = false;                               /**< the DK map was written (parcel "dk", not merged) */
    ClassSet class_set = ClassSet::CUSTOM_N;           /**< the output's label set, for its LabelTable */
    int classes_out = 0;                               /**< the output's class count, for its LabelTable */
};

/** \brief The output arrays segment() writes, allocated by the caller
 *
 *  kind 0: labels, uint8 (X, Y, Z); 1: probabilities, float32 (X, Y, Z, C);
 *  2: the DK map, uint8 (X, Y, Z). X is the fastest axis (column-major). Return
 *  the buffer to write into (numel elements of the kind's type).
 */
using SegmentAlloc = std::function<void* (int kind, const std::array<int64_t, 4>& dims)>;

/** \brief The fold names for the backend this build uses: "fold_<k>_fp16.mnn" or ".onnx" */
std::string default_fold_name(int k);

/** \brief Apply the v0.4 / low-memory presets, resolve (download) the models, and
 *         segment a column-major (X, Y, Z) volume with its 4x4 row-major affine */
SegmentInfo segment(const void* img, VoxelType type, int64_t X, int64_t Y, int64_t Z,
                    const std::array<float, 16>& affine, std::vector<std::string> models,
                    SegmentOptions opts, const SegmentAlloc& alloc);

}  // namespace siam

#endif
