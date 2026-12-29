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
\file    siamize_mex.cpp
\brief   MATLAB / GNU Octave MEX bridge for the siamize inference pipeline

Bridges the C++ inference core (siam::sliding_window + preprocess +
orient) to MATLAB / Octave. The pure-MATLAB dispatcher in
matlab/siamize.m massages user-friendly inputs (file paths, jnifti
structs, 3D arrays, default affines) into this MEX's strict
positional ABI, so end-users normally call siamize(), not the MEX
directly.

MEX signature (low-level ABI):

    labels = siamex(img, affine, models)
    labels = siamex(img, affine, models, opts)

Inputs:

  - img:     3D numeric array. Any standard MATLAB dtype
             (uint8 / int16 / int32 / uint16 / uint32 / single /
             double). Interpreted as a NIfTI voxel grid in MATLAB's
             natural (X, Y, Z) column-major layout.
  - affine:  3x4 or 4x4 double matrix in jsonlab's loadnifti
             convention (rows = world R/A/S, columns = voxel axes
             with last column = origin).
  - models:  char (one path) or cellstr / cell array of paths;
             logits are averaged across folds. Single-digit
             shortcuts ("0".."9") are expanded to
             "fold_<d>_fp16.onnx".
  - opts:    optional struct with any of `.device`, `.threads`,
             `.patch`, `.spacing`, `.classes`, `.tpm`, `.tpm_t`,
             `.trt_cache`, `.gpu`, `.arena`, `.lowmem`, `.verbose`,
             `.parcel`, `.parcel_merge`, `.parcel_weights`.
             See read_opts() in this file for parsing details.
             The `.arena` toggle mirrors the CLI's `--no-arena` flag:
             pass `'arena', false` to keep peak RSS small at the
             cost of ~1.5x wall time. The `.lowmem` toggle mirrors
             the CLI's `--lowmem` flag: pass `'lowmem', true` to
             force the safe-defaults preset (smaller patch + no
             arena + smaller thread cap + tight VRAM knobs) on
             otherwise-large hosts. The same preset auto-applies
             when available RAM is < 14 GB or VRAM < 12 GB.

Output:

  - labels:  uint8 3D array of the SAME shape as `img`, in input
             axis order (suitable for round-trip via savenifti),
             OR float32 4D (X, Y, Z, C) when `opts.tpm` is true.
             With `opts.parcel_merge` (CLI --parcel-merge) the cortical GM
             carries 100 + its Desikan-Killiany index (101..134 left,
             135..168 right; still uint8).
  - affine:  (2nd) the output grid's 4x4 affine: the upsampled grid's with
             `opts.upsample`, else the input's.
  - dk:      (3rd) with `opts.parcel = 'dk'` (CLI --parcel dk, not merged):
             the DK map on the labels' grid, uint8, the DK index 1..68 on
             the cortical GM, 0 elsewhere; [] when not asked for.

MEX and CLI share the same `siamize_core` static library, so MEX
predictions are bit-identical to `siamize -i ... -o ...` when run
with matching options.
*******************************************************************************/

#include "mex.h"

#include "siam.h"
#include "siam_log.h"
#include "orient.h"
#include "preprocess.h"
#include "sliding.h"
#include "engine.h"      // siam::backend_name() for the 'backend' query
#include "weights.h"
#include "dkatlas.h"
#include "dkatlas_labels.h"
#include "segment.h"

#ifdef _WIN32
    #define WIN32_LEAN_AND_MEAN
    #include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

/*******************************************************************************/
/*! \fn    void die(const char* id, const std::string& msg)
    \brief Raise a MATLAB error and never return

    Thin wrapper around `mexErrMsgIdAndTxt` that lets us throw with a
    std::string message. The MEX runtime longjmps out of the calling
    function, so callers should not assume control returns.

    \param  id   MATLAB error identifier (`"siamize:..."`)
    \param  msg  human-readable message
*/
void die(const char* id, const std::string& msg) {
    mexErrMsgIdAndTxt(id, "%s", msg.c_str());
}

/*******************************************************************************/
/*! \fn    std::string mx_to_string(const mxArray* a)
    \brief Convert a MATLAB char array to a std::string
    \param  a  mxArray that must be of class `char` or `string`
    \return    its contents as a UTF-8 std::string
*/
std::string mx_to_string(const mxArray* a) {
    if (!mxIsChar(a)) {
        die("siamize:type", "expected a char array");
    }

    mwSize n = mxGetNumberOfElements(a) + 1;
    // Octave's mex.h declares mxGetString with a non-const char*; use a
    // std::vector buffer rather than std::string::data() to avoid a
    // const-correctness mismatch on older mex.h variants.
    std::vector<char> buf(n, '\0');

    if (mxGetString(a, buf.data(), n) != 0) {
        die("siamize:string", "failed to read string argument");
    }

    return std::string(buf.data());
}

/*******************************************************************************/
/*! \fn    std::array<float, 16> read_affine(const mxArray* a)
    \brief Read a 3x4 or 4x4 MATLAB affine into siamize's row-major std::array

    MATLAB stores matrices column-major, so this routine transposes
    on the fly: `M(r, c)` from MATLAB ends up at `affine[r*4 + c]`
    in the returned array. Accepts both 3x4 (jsonlab loadnifti
    convention) and 4x4 (jnifti annotated form expanded) input;
    when 3x4, the missing fourth row is filled with `(0, 0, 0, 1)`.

    \param  a  the mxArray (must be class `double` or `single`)
    \return    row-major 4x4 affine as a 16-float std::array
*/
std::array<float, 16> read_affine(const mxArray* a) {
    if (mxIsComplex(a)) {
        die("siamize:affine", "affine must be real");
    }

    if (mxGetNumberOfDimensions(a) != 2) {
        die("siamize:affine", "affine must be a 2D matrix");
    }

    const mwSize* d = mxGetDimensions(a);

    // Read the (row, col) element from a column-major MATLAB matrix as float,
    // accepting either single or double storage. jsonlab's
    // nii.NIFTIHeader.Affine is single-precision; many other tools use double.
    auto get = [&](mwSize r, mwSize c, mwSize nrows) -> float {
        const size_t off = r + c * nrows;

        switch (mxGetClassID(a)) {
            case mxDOUBLE_CLASS:
                return static_cast<float>(static_cast<const double*>(mxGetData(a))[off]);

            case mxSINGLE_CLASS:
                return static_cast<const float*>(mxGetData(a))[off];

            default:
                die("siamize:affine", "affine must be single or double");
        }

        return 0.0f;
    };

    std::array<float, 16> aff{};
    aff[15] = 1.0f;

    if (d[0] == 3 && d[1] == 4) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j) {
                aff[i * 4 + j] = get(i, j, 3);
            }
    } else if (d[0] == 4 && d[1] == 4) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                aff[i * 4 + j] = get(i, j, 4);
            }
    } else {
        die("siamize:affine",
            "affine must be 3x4 or 4x4 (got " + std::to_string(d[0]) +
            "x" + std::to_string(d[1]) + ")");
    }

    return aff;
}

/*******************************************************************************/
/*! \fn    std::vector<std::string> read_models(const mxArray* a)
    \brief Parse the `models` argument into a list of resolved fold paths

    Accepts a single char path, a cell array of char paths, or a
    cell array mixing paths and single-digit fold shortcuts. Each
    token is run through weights::resolve_model_path so missing
    weights auto-download from NeuroJSON.

    \param  a  the mxArray (char | cell-of-char | numeric scalar)
    \return    list of absolute .onnx paths
*/
/**
 * \brief Rewrite ORT-style basenames to the MNN equivalent when the
 *        MEX was built against the MNN backend.
 *
 * The shipped MATLAB wrapper (matlab/siamize.m) expands digit
 * shortcuts to `fold_<N>_fp16.onnx` regardless of which backend the
 * MEX was compiled against -- the .m file is backend-agnostic. When
 * SIAMIZE_HAS_MNN is defined, the MNN runtime can't consume .onnx
 * files, so rewrite any incoming `fold_<N>_fp16.onnx` basename to
 * the MNN equivalent `fold_<N>_fp16.mnn` and let resolve_model_path
 * fetch the right thing from doc=mnn_f16. Anything else (absolute
 * paths, custom basenames) passes through unchanged.
 *
 * Inert when SIAMIZE_HAS_MNN is not defined.
 */
std::string rewrite_for_backend(const std::string& m) {
#ifdef SIAMIZE_HAS_MNN
    static const std::string kOrtSuffix = "_fp16.onnx";
    static const std::string kMnnSuffix = "_fp16.mnn";

    if (m.size() >= kOrtSuffix.size()
            && m.compare(m.size() - kOrtSuffix.size(),
                         kOrtSuffix.size(), kOrtSuffix) == 0) {
        // Only rewrite the basename form. Absolute paths
        // (containing '/' or '\\') were explicitly chosen by the
        // caller and we shouldn't second-guess them.
        if (m.find('/') == std::string::npos
                && m.find('\\') == std::string::npos) {
            return m.substr(0, m.size() - kOrtSuffix.size()) + kMnnSuffix;
        }
    }

#endif
    return m;
}

std::vector<std::string> read_models(const mxArray* a) {
    std::vector<std::string> out;

    if (mxIsEmpty(a)) {
        // empty -> caller wants the default single-fold
        return out;
    }

    if (mxIsChar(a)) {
        out.push_back(rewrite_for_backend(mx_to_string(a)));
    } else if (mxIsCell(a)) {
        mwSize n = mxGetNumberOfElements(a);
        out.reserve(n);

        for (mwSize i = 0; i < n; ++i) {
            const mxArray* c = mxGetCell(a, i);
            out.push_back(rewrite_for_backend(mx_to_string(c)));
        }
    } else {
        die("siamize:models", "models must be a char array, cellstr, or [] for default");
    }

    return out;
}

/** \brief The MEX options: those of siam::segment() (segment.h) */
using Opts = siam::SegmentOptions;

/*******************************************************************************/
/*! \fn    double opt_double(const mxArray* s, const char* name, double fallback)
    \brief Read an optional numeric scalar field from a MATLAB struct

    Convenience helper used by read_opts to pull `.threads`, `.spacing`,
    etc. out of the user-supplied opts struct without verbosely
    typing `mxGetField` + `mxGetScalar` everywhere.

    \param  s         pointer to the opts struct mxArray
    \param  name      field name to look up
    \param  fallback  value returned when the field is absent
    \return           field's numeric scalar, or \a fallback
*/
double opt_double(const mxArray* s, const char* name, double fallback) {
    const mxArray* f = mxGetField(s, 0, name);
    return (f && mxIsDouble(f) && !mxIsEmpty(f)) ? mxGetScalar(f) : fallback;
}

/*******************************************************************************/
/*! \fn    void read_opts(const mxArray* a, Opts& o)
    \brief Parse the optional `opts` struct argument into the Opts state object

    Walks every supported field in the input struct (device, threads,
    patch, spacing, classes, tpm, tpm_t, trt_cache, gpu, verbose),
    coercing each to its native C++ type and falling back to the
    defaults already initialized in \a o for any missing fields.
    Unknown fields are silently ignored so newer MATLAB-side
    wrappers can pass forward-compatible options.

    \param  a  the opts struct mxArray (must be class `struct`)
    \param  o  output: parsed options
*/
void read_opts(const mxArray* a, Opts& o) {
    if (!mxIsStruct(a)) {
        die("siamize:opts", "opts must be a struct");
    }

    const mxArray* f;

    if ((f = mxGetField(a, 0, "compute"))  && !mxIsEmpty(f)) {
        o.device = mx_to_string(f);

        if (o.device == "trt") {
            o.device = "tensorrt";
        }
    }

    if ((f = mxGetField(a, 0, "thread"))   && !mxIsEmpty(f)) {
        o.threads = static_cast<int>(mxGetScalar(f));
        o.threads_set = true;
    }

    if ((f = mxGetField(a, 0, "spacing"))  && !mxIsEmpty(f)) {
        o.spacing = static_cast<float>(mxGetScalar(f));
        o.spacing_set = true;
    }

    if ((f = mxGetField(a, 0, "siam")) && !mxIsEmpty(f)) {
        double v = mxIsChar(f) ? std::atof(mx_to_string(f).c_str() + (mx_to_string(f)[0] == 'v')) : mxGetScalar(f);
        if (std::fabs(v - 0.3) < 1e-6 || v == 3) {
            o.siam = 3;
        } else if (std::fabs(v - 0.4) < 1e-6 || v == 4) {
            o.siam = 4;
        } else {
            die("siamize:opts", "opts.siam must be 0.3 or 0.4");
        }
    }

    if ((f = mxGetField(a, 0, "lowres")) && !mxIsEmpty(f)) {
        o.lowres = mxGetScalar(f) != 0.0;
    }

    if ((f = mxGetField(a, 0, "models_lowres")) && !mxIsEmpty(f)) {
        o.models_lowres = read_models(f);
    }

    if ((f = mxGetField(a, 0, "classes"))  && !mxIsEmpty(f)) {
        o.classes_set = true;
        // Accept either a numeric scalar (e.g. opts.classes = 18) or
        // the string 'spm' (opts.classes = 'spm') for the SIAM 18 ->
        // SPM 6 remap. Mirrors the CLI's --classes N|spm.
        if (mxIsChar(f)) {
            std::string s = mx_to_string(f);

            if (s == "spm" || s == "SPM") {
                o.class_set   = siam::ClassSet::SPM;
                o.classes     = 18;                          // still infer all 18 SIAM channels
                o.classes_out = siam::SPM6_NUM_CLASSES;      // merge to 6 SPM bins on output
            } else {
                die("siamize:opts",
                    "opts.classes string must be 'spm' (got '" + s + "')");
            }
        } else {
            o.classes     = static_cast<int64_t>(mxGetScalar(f));
            o.classes_out = o.classes;
        }
    }

    if ((f = mxGetField(a, 0, "trt_cache")) && !mxIsEmpty(f)) {
        o.trt_cache = mx_to_string(f);
    }

    if ((f = mxGetField(a, 0, "verbose"))  && !mxIsEmpty(f)) {
        o.verbose = mxGetScalar(f) != 0.0;
    }

    if ((f = mxGetField(a, 0, "patch")) && !mxIsEmpty(f)) {
        if (!mxIsDouble(f) || mxGetNumberOfElements(f) != 3) {
            die("siamize:patch", "opts.patch must be a [pz, py, px] double vector");
        }

        const double* p = mxGetPr(f);
        o.patch = {(int64_t)p[0], (int64_t)p[1], (int64_t)p[2]};
        o.patch_set = true;
    }

    // CUDA EP tuning knobs. All optional; absent fields keep EngineTuning
    // defaults (which are ORT defaults).
    if ((f = mxGetField(a, 0, "cudnn_max_workspace")) && !mxIsEmpty(f)) {
        o.engine_tuning.cudnn_max_workspace = static_cast<int>(mxGetScalar(f));
        o.cudnn_max_workspace_set = true;
    }

    if ((f = mxGetField(a, 0, "arena_extend")) && !mxIsEmpty(f)) {
        // Accept either the string ('same'/'power') or numeric (0/1).
        if (mxIsChar(f)) {
            std::string s = mx_to_string(f);
            o.engine_tuning.arena_same_as_req =
                (s == "same" || s == "kSameAsRequested") ? 1 : 0;
        } else {
            o.engine_tuning.arena_same_as_req = static_cast<int>(mxGetScalar(f)) ? 1 : 0;
        }
    }

    if ((f = mxGetField(a, 0, "cudnn_algo")) && !mxIsEmpty(f)) {
        std::string s = mx_to_string(f);

        // Canonicalize to ORT's uppercase string form.
        for (auto& c : s) {
            c = static_cast<char>(::toupper(static_cast<unsigned char>(c)));
        }

        if (s == "DEFAULT" || s == "HEURISTIC" || s == "EXHAUSTIVE") {
            o.engine_tuning.algo_search = s;
        } else {
            die("siamize:cudnn_algo",
                "opts.cudnn_algo must be 'default' | 'heuristic' | 'exhaustive'");
        }
    }

    if ((f = mxGetField(a, 0, "gpu_mem_limit")) && !mxIsEmpty(f)) {
        // Pass through as raw byte count. The .m wrapper is responsible for
        // K/M/G suffix interpretation if it wants -- here we just take a number.
        o.engine_tuning.gpu_mem_limit_bytes =
            static_cast<size_t>(mxGetScalar(f));
        o.gpu_mem_limit_set = true;
    }

    if ((f = mxGetField(a, 0, "gpu")) && !mxIsEmpty(f)) {
        // Accept either a scalar deviceId (legacy / CUDA / single-ICD
        // path) or a "P:D" string (MNN OpenCL platform P device D, for
        // multi-ICD hosts -- mirrors the CLI's -G P:D form).
        if (mxIsChar(f)) {
            std::string s = mx_to_string(f);
            size_t colon = s.find(':');

            if (s.size() > 1 && s.find_first_not_of("01") == std::string::npos
                    && s.find('1') != std::string::npos) {
                // a device mask as the CLI's -G 0101: character i = GPU i (0-based)
                for (size_t i = 0; i < s.size(); ++i) {
                    if (s[i] == '1') {
                        siam::EngineTuning t = o.engine_tuning;
                        t.gpuid = static_cast<int>(i);
                        t.gpu_explicit = true;
                        o.device_tunings.push_back(t);
                    }
                }

                o.engine_tuning.gpuid = o.device_tunings[0].gpuid;
                o.engine_tuning.gpu_explicit = true;

                if (o.device_tunings.size() == 1) {
                    o.device_tunings.clear();
                }
            } else if (colon == std::string::npos) {
                o.engine_tuning.gpuid = std::stoi(s);
            } else {
                o.engine_tuning.gpu_platform = std::stoi(s.substr(0, colon));
                o.engine_tuning.gpuid = std::stoi(s.substr(colon + 1));
            }
        } else {
            o.engine_tuning.gpuid = static_cast<int>(mxGetScalar(f));
        }
    }

    if ((f = mxGetField(a, 0, "workload")) && !mxIsEmpty(f)) {
        const double* w = mxGetPr(f);

        for (size_t i = 0; i < mxGetNumberOfElements(f); ++i) {
            if (!std::isfinite(w[i]) || w[i] < 0) {
                mexErrMsgIdAndTxt("siamize:opts", "opts.workload must be finite and non-negative");
            }

            o.workload.push_back(static_cast<float>(w[i]));
        }
    }

    if ((f = mxGetField(a, 0, "step")) && !mxIsEmpty(f)) {
        o.step = static_cast<float>(mxGetScalar(f));

        if (!(o.step > 0.f && o.step <= 1.f)) {
            mexErrMsgIdAndTxt("siamize:opts", "opts.step must be in (0, 1]");
        }
    }

    if ((f = mxGetField(a, 0, "gpu_platform")) && !mxIsEmpty(f)) {
        // MNN OpenCL/Vulkan platform index (inert for ORT). Same field
        // semantics as the P-half of "P:D" on opts.gpu, but settable
        // independently for callers that prefer a struct-shaped opts.
        o.engine_tuning.gpu_platform = static_cast<int>(mxGetScalar(f));

        for (auto& t : o.device_tunings) {
            t.gpu_platform = o.engine_tuning.gpu_platform;
        }
    }

    if (o.device_tunings.empty()) {
        o.workload.clear();                 // one device: nothing to split
    } else if (!o.workload.empty()) {
        float wsum = 0.f;

        for (float w : o.workload) {
            wsum += w;
        }

        if (o.workload.size() < o.device_tunings.size() || !(wsum > 0.f)) {
            mexErrMsgIdAndTxt("siamize:opts", "opts.workload needs one value per opts.gpu device, with a positive sum");
        }

        o.workload.resize(o.device_tunings.size());
    }

    if ((f = mxGetField(a, 0, "mnn_fp16")) && !mxIsEmpty(f)) {
        // MNN BackendConfig::Precision_Low. Mirrors CLI --mnn-fp16.
        // Inert for ORT EPs; silently no-op on devices reporting
        // fp16:0 in MNN's CPU/OpenCL capability probe.
        o.engine_tuning.mnn_fp16 = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "mnn_buffer")) && !mxIsEmpty(f)) {
        // MNN_GPU_MEMORY_BUFFER. Mirrors CLI --mnn-buffer. Default
        // off because the BUFFER-variant `conv_2d_buf` kernel
        // source can fail to JIT-compile on NVIDIA OpenCL drivers
        // (CL build error -9999).
        o.engine_tuning.mnn_buffer = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "arena")) && !mxIsEmpty(f)) {
        // Toggle for ORT's CPU memory arena + memory-pattern optimizer.
        // Default true (fast path). Pass false to match the CLI's
        // --no-arena flag when peak RSS matters more than wall time.
        o.engine_tuning.cpu_arena = (mxGetScalar(f) != 0.0);
        o.cpu_arena_set = true;
    }

    if ((f = mxGetField(a, 0, "lowmem")) && !mxIsEmpty(f)) {
        // Force the lowmem preset (mirrors CLI --lowmem). Same preset
        // is auto-applied when host RAM / GPU VRAM is tight; this
        // field opts in regardless of detection.
        o.lowmem = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "tpm")) && !mxIsEmpty(f)) {
        // Accept numeric (0/1) or logical scalar; nonzero -> true.
        o.tpm = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "upsample")) && !mxIsEmpty(f)) {
        // Mirrors CLI --upsample: return output at internal
        // inference resolution (canonical RAS, no back-resample to
        // input grid). When set, the MEX populates plhs[1] with the
        // 4x4 affine of the upsampled grid; the wrapper writes it
        // into nii.NIFTIHeader.Affine so downstream tools see the
        // correct spatial metadata.
        o.upsample = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "parcel")) && !mxIsEmpty(f)) {
        o.parcel = mx_to_string(f);

        if (o.parcel != "dk") {
            die("siamize:parcel", "opts.parcel must be 'dk'");
        }
    }

    if ((f = mxGetField(a, 0, "parcel_merge")) && !mxIsEmpty(f)) {
        o.parcel_merge = (mxGetScalar(f) != 0.0);
    }

    if ((f = mxGetField(a, 0, "parcel_weights")) && !mxIsEmpty(f)) {
        o.parcel_weights = mx_to_string(f);
    }

    if ((f = mxGetField(a, 0, "tpm_t")) && !mxIsEmpty(f)) {
        o.tpm_temperature = static_cast<float>(mxGetScalar(f));

        if (o.tpm_temperature <= 0.0f) {
            die("siamize:tpm_t",
                "opts.tpm_t must be > 0");
        }
    }
}

}  // namespace

/*******************************************************************************/
/*! \fn    void mexFunction(int nlhs, mxArray* plhs[],
                            int nrhs, const mxArray* prhs[])
    \brief Entry point invoked by the MATLAB / Octave MEX runtime

    Parses the positional arguments (img, affine, models[, opts])
    through the helpers above, dispatches the input voxel buffer on
    mxClassID to load_volume<SrcT>(), runs the inference pipeline
    (preprocess -> sliding_window -> postprocess), and constructs
    either a 3D uint8 labelmap or a 4D float32 TPM mxArray
    depending on `opts.tpm`. Errors are surfaced to MATLAB via
    die() / mexErrMsgIdAndTxt.

    \param  nlhs  number of expected output mxArrays
    \param  plhs  output mxArray vector (length = nlhs)
    \param  nrhs  number of input mxArrays
    \param  prhs  input mxArray vector (length = nrhs)
*/
void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    // See siamize.cpp's main() for the rationale -- align CUDA's GPU
    // enumeration with what `nvidia-smi -L` prints so that opts.gpu/-G N
    // selects the same card the user sees in nvidia-smi. Default
    // FASTEST_FIRST silently routes the request to whichever card CUDA
    // ranked highest, which on heterogeneous boxes (e.g. RTX 2080 +
    // A100) doesn't match nvidia-smi's PCI ordering. overwrite=0 keeps
    // an explicit user setting in the launching shell.
#ifndef _WIN32
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
#else

    // Windows: setenv doesn't exist; use _putenv_s which UNCONDITIONALLY
    // overwrites, so check first.
    if (std::getenv("CUDA_DEVICE_ORDER") == nullptr) {
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }

#endif

    // Query mode: siamex('backend') returns the compiled-in backend
    // name ('ort' or 'mnn') as a MATLAB char array. The MATLAB
    // dispatcher (matlab/siamize.m) calls this once at startup so it
    // can build the right fold filename (_fp16.onnx vs _fp16.mnn) and
    // pick the right WeightVariant for download.
    if (nrhs == 1 && mxIsChar(prhs[0])) {
        std::string q = mx_to_string(prhs[0]);

        if (q == "backend") {
            plhs[0] = mxCreateString(siam::backend_name());
            return;
        }

        // siamex('dklabels'): the 68 Desikan-Killiany regions (DK index 1..68), a
        // 68x1 struct array of Label, Name, RGBA (0..1) and FreeSurferID -- the
        // LabelTable siamize.m attaches with opts.parcel_merge
        if (q == "dklabels") {
            const char* fields[] = {"Label", "Name", "RGBA", "FreeSurferID", "DKIndex"};
            plhs[0] = mxCreateStructMatrix(68, 1, 5, fields);

            for (int id = 1; id <= 68; ++id) {
                const std::string tok = siam::kDKNames[id];
                const std::string name = std::string(tok.compare(0, 7, "ctx-lh-") == 0 ? "Left " : "Right ") +
                                         tok.substr(7);
                mxArray* rgba = mxCreateNumericMatrix(1, 4, mxSINGLE_CLASS, mxREAL);
                float* c = static_cast<float*>(mxGetData(rgba));

                for (int k = 0; k < 3; ++k) {
                    c[k] = siam::kDKRGB[id][k] / 255.0f;
                }

                c[3] = 1.0f;
                mxSetField(plhs[0], id - 1, "Label", mxCreateString(tok.c_str()));
                mxSetField(plhs[0], id - 1, "Name", mxCreateString(name.c_str()));
                mxSetField(plhs[0], id - 1, "RGBA", rgba);
                mxSetField(plhs[0], id - 1, "FreeSurferID", mxCreateDoubleScalar(siam::kDKFreeSurfer[id]));
                mxSetField(plhs[0], id - 1, "DKIndex", mxCreateDoubleScalar(id));
            }

            return;
        }
    }

    if (nrhs < 3) {
        die("siamize:nrhs",
            "Usage: labels = siamize(img, affine, models, [opts])\n"
            "       backend = siamize('backend')\n"
            "       dk      = siamize('dklabels')\n"
            "See `help siamize` for details.");
    }

    try {
        // ---- parse inputs ------------------------------------------------
        const mxArray* a_img    = prhs[0];
        const mxArray* a_aff    = prhs[1];
        const mxArray* a_models = prhs[2];

        if (mxGetNumberOfDimensions(a_img) != 3) {
            die("siamize:img", "img must be a 3D array");
        }

        const mwSize* dims = mxGetDimensions(a_img);
        const int64_t X = static_cast<int64_t>(dims[0]);
        const int64_t Y = static_cast<int64_t>(dims[1]);
        const int64_t Z = static_cast<int64_t>(dims[2]);

        std::array<float, 16> affine = read_affine(a_aff);
        std::vector<std::string> models = read_models(a_models);

        Opts opts;

        if (nrhs >= 4) {
            read_opts(prhs[3], opts);
        }

        // Mirror the CLI: hoist opts.verbose into the siam_log global so
        // shared modules (sliding/weights/etc.) emit their tagged log
        // lines via mexPrintf without each call site checking a flag.
        siam::set_verbose(opts.verbose);

        // the pipeline (segment.cpp, shared with the Python module): the outputs are
        // allocated here as MATLAB arrays and filled in place
        mxArray* out_main = nullptr;
        mxArray* out_dk = nullptr;
        auto alloc = [&](int kind, const std::array<int64_t, 4>& d) -> void* {
            const mwSize odims[4] = {static_cast<mwSize>(d[0]), static_cast<mwSize>(d[1]),
                                     static_cast<mwSize>(d[2]), static_cast<mwSize>(d[3])
                                    };
            mxArray* a = kind == 1 ? mxCreateNumericArray(4, odims, mxSINGLE_CLASS, mxREAL)
                         : mxCreateNumericArray(3, odims, mxUINT8_CLASS, mxREAL);
            (kind == 2 ? out_dk : out_main) = a;
            return mxGetData(a);
        };
        const siam::VoxelType type = [&] {
            switch (mxGetClassID(a_img)) {
                case mxDOUBLE_CLASS: return siam::VoxelType::F64;
                case mxSINGLE_CLASS: return siam::VoxelType::F32;
                case mxUINT8_CLASS:  return siam::VoxelType::U8;
                case mxINT8_CLASS:   return siam::VoxelType::I8;
                case mxINT16_CLASS:  return siam::VoxelType::I16;
                case mxUINT16_CLASS: return siam::VoxelType::U16;
                case mxINT32_CLASS:  return siam::VoxelType::I32;
                case mxUINT32_CLASS: return siam::VoxelType::U32;
                default:
                    die("siamize:dtype", "img dtype not supported (try double, single, int16, etc.)");
            }

            return siam::VoxelType::F64;
        }();
        const siam::SegmentInfo info = siam::segment(mxGetData(a_img), type, X, Y, Z, affine, models, opts, alloc);
        plhs[0] = out_main;

        // the 2nd output: the upsampled grid's 4x4 affine (MATLAB column-major), else the input's
        if (nlhs >= 2) {
            if (info.upsampled) {
                plhs[1] = mxCreateDoubleMatrix(4, 4, mxREAL);
                double* a_ptr = mxGetPr(plhs[1]);

                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        a_ptr[c * 4 + r] = static_cast<double>(info.affine[r * 4 + c]);
                    }
                }
            } else {
                plhs[1] = mxDuplicateArray(a_aff);
            }
        }

        // the 3rd: the DK map (parcel 'dk', not merged), else []
        if (nlhs >= 3) {
            plhs[2] = out_dk ? out_dk : mxCreateDoubleMatrix(0, 0, mxREAL);
        } else if (out_dk) {
            mxDestroyArray(out_dk);
        }

    } catch (const std::exception& e) {
        die("siamize:runtime", e.what());
    }
}
