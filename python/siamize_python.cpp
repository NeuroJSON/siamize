/***************************************************************************//**
**  \file    siamize_python.cpp
**  \brief   siamize for Python (pybind11): the `siamize._siamize` extension
**
**  The pipeline is segment.cpp's, shared with the MATLAB / Octave MEX, so a
**  Python run gives the MEX's (and the CLI's) labels. The user-facing API is
**  python/siamize/__init__.py:
**
**    import siamize
**    labels = siamize.segment(img, affine)                    # SIAM v0.3, fold 0
**    labels = siamize.segment(img, affine, siam=0.4)          # the v0.4 cascade
**    tpm    = siamize.segment(img, affine, models=range(5), tpm=True)
**
**  This module holds the native parts: _segment() (a column-major numpy volume
**  in, numpy arrays out; the GIL is released while it runs), _cli() (the
**  `siamize` command line program, run in-process), backend(), fold_name().
**
**  \copyright Qianqian Fang, 2026; Apache License 2.0, see LICENSE
*******************************************************************************/

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.h"
#include "jnifti_io.h"
#include "segment.h"

#ifndef SIAMIZE_VERSION_STR
#define SIAMIZE_VERSION_STR "0.0.0"
#endif

/* siamize.cpp's main(), compiled into this module under this name */
int siamize_cli_main(int argc, char** argv);

namespace py = pybind11;

namespace {

bool has(const py::dict& d, const char* k) {
    return d.contains(k) && !d[k].is_none();
}

template <typename T>
T get(const py::dict& d, const char* k) {
    return d[k].cast<T>();
}

std::array<int64_t, 3> get3(const py::dict& d, const char* k) {
    const std::vector<int64_t> v = get<std::vector<int64_t>>(d, k);

    if (v.size() != 3) {
        throw std::invalid_argument(std::string(k) + " must have 3 values (Z, Y, X)");
    }

    return {v[0], v[1], v[2]};
}

/* the options of siamize.segment() (the MEX's opts fields, see siamize_mex.cpp) */
siam::SegmentOptions read_opts(const py::dict& d) {
    siam::SegmentOptions o;
    static const char* known[] = {"compute", "device", "thread", "threads", "spacing", "siam", "lowres",
                                  "models_lowres", "classes", "trt_cache", "verbose", "patch", "patch1",
                                  "cudnn_max_workspace", "gpu_mem_limit", "gpu", "workload", "step",
                                  "gpu_platform", "mnn_fp16", "mnn_buffer", "arena", "lowmem", "tpm", "tpm_t",
                                  "upsample", "parcel", "parcel_merge", "parcel_weights"
                                 };

    for (auto item : d) {
        const std::string k = py::str(item.first);
        bool ok = false;

        for (const char* n : known) {
            ok = ok || k == n;
        }

        if (!ok) {
            throw std::invalid_argument("unknown option '" + k + "'");
        }
    }

    for (const char* k : {"compute", "device"}) {
        if (has(d, k)) {
            o.device = get<std::string>(d, k);
            o.device = o.device == "trt" ? "tensorrt" : o.device;
        }
    }

    for (const char* k : {"thread", "threads"}) {
        if (has(d, k)) {
            o.threads = get<int>(d, k);
            o.threads_set = true;
        }
    }

    if (has(d, "spacing")) {
        o.spacing = get<float>(d, "spacing");
        o.spacing_set = true;
    }

    if (has(d, "siam")) {
        py::object s = d["siam"];
        double v = py::isinstance<py::str>(s) ? std::stod(s.cast<std::string>().substr(s.cast<std::string>()[0] == 'v'))
                   : s.cast<double>();

        if (std::fabs(v - 0.3) < 1e-6 || v == 3) {
            o.siam = 3;
        } else if (std::fabs(v - 0.4) < 1e-6 || v == 4) {
            o.siam = 4;
        } else {
            throw std::invalid_argument("siam must be 0.3 or 0.4");
        }
    }

    if (has(d, "lowres")) {
        o.lowres = get<bool>(d, "lowres");
    }

    if (has(d, "models_lowres")) {
        o.models_lowres = get<std::vector<std::string>>(d, "models_lowres");
    }

    if (has(d, "classes")) {
        o.classes_set = true;

        if (py::isinstance<py::str>(d["classes"])) {
            std::string s = get<std::string>(d, "classes");

            for (auto& c : s) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }

            if (s != "spm") {
                throw std::invalid_argument("classes must be a number or 'spm'");
            }

            o.class_set = siam::ClassSet::SPM;
            o.classes = 18;
            o.classes_out = siam::SPM6_NUM_CLASSES;
        } else {
            o.classes = o.classes_out = get<int64_t>(d, "classes");
        }
    }

    if (has(d, "trt_cache")) {
        o.trt_cache = get<std::string>(d, "trt_cache");
    }

    if (has(d, "verbose")) {
        o.verbose = get<bool>(d, "verbose");
    }

    if (has(d, "patch")) {
        o.patch = get3(d, "patch");
        o.patch_set = true;
    }

    if (has(d, "patch1")) {
        o.patch1 = get3(d, "patch1");
    }

    if (has(d, "cudnn_max_workspace")) {
        o.engine_tuning.cudnn_max_workspace = get<int>(d, "cudnn_max_workspace");
        o.cudnn_max_workspace_set = true;
    }

    if (has(d, "gpu_mem_limit")) {
        o.engine_tuning.gpu_mem_limit_bytes = get<size_t>(d, "gpu_mem_limit");
        o.gpu_mem_limit_set = true;
    }

    if (has(d, "mnn_fp16")) {
        o.engine_tuning.mnn_fp16 = get<bool>(d, "mnn_fp16");
    }

    if (has(d, "mnn_buffer")) {
        o.engine_tuning.mnn_buffer = get<bool>(d, "mnn_buffer");
    }

    if (has(d, "arena")) {
        o.engine_tuning.cpu_arena = get<bool>(d, "arena");
        o.cpu_arena_set = true;
    }

    if (has(d, "gpu_platform")) {
        o.engine_tuning.gpu_platform = get<int>(d, "gpu_platform");
    }

    // gpu: a 0-based device index, "P:D" (OpenCL platform P, device D) or a mask
    // "0101" (character i = device i) to split the tiles over several devices
    if (has(d, "gpu")) {
        o.engine_tuning.gpu_explicit = true;

        if (py::isinstance<py::str>(d["gpu"])) {
            const std::string s = get<std::string>(d, "gpu");
            const size_t colon = s.find(':');

            if (s.size() > 1 && s.find_first_not_of("01") == std::string::npos && s.find('1') != std::string::npos) {
                for (size_t i = 0; i < s.size(); ++i) {
                    if (s[i] == '1') {
                        siam::EngineTuning t = o.engine_tuning;
                        t.gpuid = static_cast<int>(i);
                        o.device_tunings.push_back(t);
                    }
                }

                o.engine_tuning.gpuid = o.device_tunings[0].gpuid;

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
            o.engine_tuning.gpuid = get<int>(d, "gpu");
        }

        for (auto& t : o.device_tunings) {
            t.gpu_platform = o.engine_tuning.gpu_platform;
        }
    }

    if (has(d, "workload")) {
        o.workload = get<std::vector<float>>(d, "workload");
    }

    if (o.device_tunings.empty()) {
        o.workload.clear();
    } else if (!o.workload.empty()) {
        float wsum = 0.f;

        for (float w : o.workload) {
            if (!std::isfinite(w) || w < 0) {
                throw std::invalid_argument("workload must be finite and non-negative");
            }

            wsum += w;
        }

        if (o.workload.size() < o.device_tunings.size() || !(wsum > 0.f)) {
            throw std::invalid_argument("workload needs one value per gpu device, with a positive sum");
        }

        o.workload.resize(o.device_tunings.size());
    }

    if (has(d, "step")) {
        o.step = get<float>(d, "step");

        if (!(o.step > 0.f && o.step <= 1.f)) {
            throw std::invalid_argument("step must be in (0, 1]");
        }
    }

    if (has(d, "lowmem")) {
        o.lowmem = get<bool>(d, "lowmem");
    }

    if (has(d, "tpm")) {
        o.tpm = get<bool>(d, "tpm");
    }

    if (has(d, "tpm_t")) {
        o.tpm_temperature = get<float>(d, "tpm_t");

        if (!(o.tpm_temperature > 0.f)) {
            throw std::invalid_argument("tpm_t must be > 0");
        }
    }

    if (has(d, "upsample")) {
        o.upsample = get<bool>(d, "upsample");
    }

    if (has(d, "parcel")) {
        o.parcel = get<std::string>(d, "parcel");

        if (o.parcel != "dk") {
            throw std::invalid_argument("parcel must be 'dk'");
        }
    }

    if (has(d, "parcel_merge")) {
        o.parcel_merge = get<bool>(d, "parcel_merge");
    }

    if (has(d, "parcel_weights")) {
        o.parcel_weights = get<std::string>(d, "parcel_weights");
    }

    return o;
}

siam::VoxelType voxel_type(const py::dtype& dt) {
    const char k = dt.kind();
    const py::ssize_t n = dt.itemsize();

    if (k == 'f' && n == 8) {
        return siam::VoxelType::F64;
    } else if (k == 'f' && n == 4) {
        return siam::VoxelType::F32;
    } else if (k == 'u' && n == 1) {
        return siam::VoxelType::U8;
    } else if (k == 'i' && n == 1) {
        return siam::VoxelType::I8;
    } else if (k == 'i' && n == 2) {
        return siam::VoxelType::I16;
    } else if (k == 'u' && n == 2) {
        return siam::VoxelType::U16;
    } else if (k == 'i' && n == 4) {
        return siam::VoxelType::I32;
    } else if (k == 'u' && n == 4) {
        return siam::VoxelType::U32;
    }

    throw std::invalid_argument("img dtype not supported (float64/32, (u)int8/16/32)");
}

/* the volume (X, Y, Z), column-major (Fortran order), and its 4x4 affine */
py::dict segment(py::array img, py::array_t<double, py::array::c_style | py::array::forcecast> affine,
                 std::vector<std::string> models, py::dict opts_in) {
    if (img.ndim() != 3) {
        throw std::invalid_argument("img must be a 3D array");
    }

    if (!(img.flags() & py::array::f_style)) {
        throw std::invalid_argument("img must be column-major (numpy.asfortranarray)");
    }

    if (!((affine.ndim() == 2 && affine.shape(1) == 4 && (affine.shape(0) == 3 || affine.shape(0) == 4)))) {
        throw std::invalid_argument("affine must be 3x4 or 4x4");
    }

    std::array<float, 16> aff{};
    aff[15] = 1.0f;

    for (py::ssize_t r = 0; r < affine.shape(0); ++r) {
        for (int c = 0; c < 4; ++c) {
            aff[r * 4 + c] = static_cast<float>(affine.at(r, c));
        }
    }

    const siam::SegmentOptions opts = read_opts(opts_in);
    const siam::VoxelType type = voxel_type(img.dtype());
    const int64_t X = img.shape(0), Y = img.shape(1), Z = img.shape(2);
    const void* data = img.data();

    py::object out_main = py::none(), out_dk = py::none();
    // the outputs, made while segment() runs (the GIL taken back for that)
    auto alloc = [&](int kind, const std::array<int64_t, 4>& d) -> void* {
        py::gil_scoped_acquire gil;
        std::vector<py::ssize_t> shape = {d[0], d[1], d[2]};
        void* p = nullptr;

        if (kind == 1) {
            shape.push_back(d[3]);
            py::array_t<float, py::array::f_style> a(shape);
            p = a.mutable_data();
            out_main = std::move(a);
        } else {
            py::array_t<uint8_t, py::array::f_style> a(shape);
            p = a.mutable_data();
            (kind == 2 ? out_dk : out_main) = std::move(a);
        }

        return p;
    };

    siam::SegmentInfo info;
    {
        py::gil_scoped_release nogil;
        info = siam::segment(data, type, X, Y, Z, aff, std::move(models), opts, alloc);
    }

    py::array_t<double> A({4, 4});

    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            A.mutable_at(r, c) = info.affine[r * 4 + c];
        }
    }

    py::dict res;
    res[opts.tpm ? "tpm" : "labels"] = out_main;
    res["affine"] = A;
    res["dk"] = out_dk;
    res["upsampled"] = info.upsampled;
    // the LabelTables siamize writes (JSON text, {"LabelTable": {...}}; "" if none)
    res["label_table"] = siam::label_table_json(info.class_set, info.classes_out,
                                                opts.parcel_merge && !opts.tpm, opts.tpm);
    res["dk_label_table"] = info.has_dk ? siam::label_table_json(siam::ClassSet::DK, 69) : std::string();
    return res;
}

/* the siamize command line program, in-process: _cli(sys.argv) */
int cli(const std::vector<std::string>& args) {
    std::vector<std::string> a = args;

    if (a.empty()) {
        a.push_back("siamize");
    }

    std::vector<char*> argv;

    for (auto& s : a) {
        argv.push_back(&s[0]);
    }

    argv.push_back(nullptr);
    py::gil_scoped_release nogil;
    return siamize_cli_main(static_cast<int>(a.size()), argv.data());
}

}  // namespace

PYBIND11_MODULE(_siamize, m) {
    m.doc() = "siamize native extension: SIAM full-head MRI/CT segmentation (see the siamize package)";
    m.attr("__version__") = SIAMIZE_VERSION_STR;
    m.def("backend", [] {
        return std::string(siam::backend_name());
    }, "the inference backend this build uses: 'mnn' or 'ort'");
    m.def("fold_name", &siam::default_fold_name, py::arg("k"),
          "the default weight file name of fold k for this backend");
    m.def("_segment", &segment, py::arg("img"), py::arg("affine"), py::arg("models"), py::arg("opts"));
    m.def("_cli", &cli, py::arg("argv"), "run the siamize command line program; returns its exit code");
}
