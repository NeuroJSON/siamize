# siamize - native C++ port of SIAM full-head MRI/CT segmentation

[![ci](https://github.com/NeuroJSON/siamize/actions/workflows/ci.yml/badge.svg)](https://github.com/NeuroJSON/siamize/actions/workflows/ci.yml)

* **Copyright**: (C) Qianqian Fang (2026) \<q.fang at neu.edu>
* **License**: Apache License, Version 2.0
* **Version**: 0.4.0 (Beryl)
* **GitHub**: [https://github.com/NeuroJSON/siamize](https://github.com/NeuroJSON/siamize)
* **Docker**: [https://hub.docker.com/r/openjdata/siamize](https://hub.docker.com/r/openjdata/siamize)
* **Upstream**: [https://github.com/romainVala/SIAM](https://github.com/romainVala/SIAM) — SIAM by Valabregue, Khemir, Bardinet, Rousseau, Auzias & Dorent (2026), [arXiv:2605.02737](https://arxiv.org/abs/2605.02737)

**Acknowledgement:** This project uses resources and data formats developed as part of the [NeuroJSON project](https://neurojson.org) supported by US National Institute of Health (NIH) grant [U24-NS124027](https://reporter.nih.gov/project-details/10308329).

---

## What's new

### v0.4.0 (Beryl)

- **SIAM v0.4** (`--siam 0.4`): a 1 mm stage followed by a 0.5 mm stage, 9 tissue
  classes. SIAM v0.3 (18 classes) is still the default. [More](#siam-v04---siam-04)
- **Python module**: `pip install siamize`, then `siamize.segment("t1.nii.gz")`.
  [More](#python-module)
- **Cortical parcellation** (`--parcel dk`): the 68 Desikan-Killiany regions, in
  about 2 s on a GPU. [More](#cortical-parcellation---parcel-dk)
- **Several GPUs at once** (`-G 0101`). [More](#several-gpus)
- **Faster on GPUs**: SIAM v0.3, one fold, takes 1.3 s on an RTX 5090 and 1.8 s on an
  RTX 4090. [More](#mnn-opencl-v040)
- **Smaller files**: 16-bit probability maps (about 15 times smaller), `slabelac` label
  maps in JNIfTI (about 3 times smaller than zlib), and half-size MNN weights.
- **Label names and colors** are stored in NIfTI label maps too.

**Check your scripts when upgrading from v0.2.0:**

- `-C spm` label maps are now 0 Air, 1 GM, 2 WM, 3 CSF, 4 Bone, 5 Soft tissue; GM used
  to be 0. The channel order of `--tpm -C spm` has not changed.
- `--tpm` files are 16-bit integers with a scale factor (NIfTI `scl_slope`, JNIfTI
  `ScaleSlope`). `--tpm-bits 32` writes float32, as before.
- JNIfTI label maps need jsonlab 2.9.9 or later, or jdai. `--jdata zip=zlib` writes
  them for older readers.
- MNN builds need the current MNN fork: run `scripts/fetch_mnn.sh` again.

All changes: [v0.4.0](RELEASE-v0.4.0.md), [v0.2.0](RELEASE-v0.2.0.md).

---

## Table of Contents

- [What's new](#whats-new)
- [Overview](#overview)
- [Quickstart](#quickstart)
  - [MNN / OpenCL backend (recommended for GPUs)](#mnn--opencl-backend-recommended-for-gpus)
  - [Run](#3-run)
  - [Cortical parcellation](#cortical-parcellation---parcel-dk)
  - [Several GPUs](#several-gpus)
  - [SIAM v0.4](#siam-v04---siam-04)
- [Docker](#docker)
- [MATLAB / GNU Octave bindings](#matlab--gnu-octave-bindings)
- [Python module](#python-module)
- [Layers, in dependency order](#layers-in-dependency-order)
- [Footprint](#footprint)
- [Platforms](#platforms)
- [Performance](#performance)
- [Engine choice / GPU portability](#engine-choice--gpu-portability)
- [Known precision gap (~0.3% vs Python)](#known-precision-gap-03-vs-python)
- [Citation](#citation)
- [Credits](#credits)

---

## Overview

A native, vendor-neutral port of [SIAM](https://github.com/romainVala/SIAM)
— the *Segment It All Model* for full-head tissue segmentation — that runs
without PyTorch, nnU-Net, or torchio at deployment time. It is a command line program,
a [MATLAB / Octave function](#matlab--gnu-octave-bindings) and a [Python module](#python-module).

**Input images.** SIAM does not depend on the contrast: the same model takes T1w, T2w,
FLAIR and UTE MRI, and CT. In the [SIAM paper](https://arxiv.org/abs/2605.02737), CT was
tested for the skull only: a Dice score of 91.6 % on 9 subjects, against 88.7 to 92.2 %
on their MRI scans. Check the soft-tissue labels of a CT scan before you rely on them.

`siamize` ships:

1. A **slim Python reference** (`py/siam_ref.py`) that reproduces SIAM's
   inference using only PyTorch + numpy + nibabel + scipy +
   `dynamic_network_architectures`. No nnU-Net, no torchio, no SimpleITK.
2. An **ONNX export pipeline** (`tools/onnx_export/`) that converts each fold
   of the SIAM ResEnc-UNets to fp16 `.onnx`, validating against (1).
3. A **C++ standalone binary** (`src/`), a drop-in for `siam-pred` with no Python
   at runtime. It is built with one of two backends:
   - **OpenCL**, through [MNN](https://github.com/NeuroJSON/MNN) (`make opencl`): the
     most optimized one, for GPUs of any vendor (NVIDIA, AMD, Intel) and the CPU.
     The Python module uses it too. See [the MNN section](#mnn--opencl-backend-recommended-for-gpus).
   - **ONNX Runtime** (`make`, `make cuda`): the CPU, NVIDIA CUDA / TensorRT and
     Apple Core ML.

Accuracy of SIAM v0.3 vs the original on the bundled `sub-01_T1w.nii.gz`
(5-fold ensemble, 18 classes):

| Pipeline | Voxel agreement | Worst per-class Dice |
|---|---|---|
| `py/siam_ref.py`                    | 99.989%  | 0.9990 |
| `tools/onnx_export/siam_ort.py`     | 99.989%  | 0.9990 |
| C++ binary, ORT backend (`build/siamize`)              | 99.715%  | 0.9697 (Anomalies, 17 voxels) |
| C++ binary, MNN backend, native-Conv3D fp32 (`make opencl`) | 99.704%  | 0.9697 (Anomalies) |

## Quickstart

### 1. Fetch dependencies

```bash
scripts/fetch_deps.sh        # downloads ORT prebuilt + clones nifti_clib into third_party/
git submodule update --init  # pulls the bundled jsonlab under matlab/jsonlab (only needed for the MATLAB/Octave wrapper; see below)
```

The fetch script auto-detects the host (Linux x64, Linux aarch64, macOS
x86_64, macOS arm64, Windows x64) and pulls the right ORT prebuilt. On
Windows, run it from Git Bash (or any POSIX shell — Git for Windows ships
bash, curl, and tar with `.zip` support out of the box). For native
Windows users without a POSIX shell, the equivalent PowerShell script is
also provided:

```powershell
scripts\fetch_deps.ps1
```

The fp16 ONNX fold weights are **not** fetched up-front: `siamize` and
its MATLAB/Octave wrapper auto-download any missing fold from
NeuroJSON (URL prefix
`https://neurojson.org/io/stat.cgi?action=get&db=siam_v03&doc=dynshape&file=`,
overridable via `SIAMIZE_WEIGHTS_BASE_URL`) into a shared cache (`$SIAMIZE_CACHE_DIR`,
default `$HOME/.cache/siamize/models/` on POSIX or
`%LOCALAPPDATA%/siamize/models/` on Windows). One download serves both
the CLI binary and the MEX. The default `doc=dynshape` variant has
dynamic spatial axes (any patch size); `doc=coreml` ships an
InstanceNorm-rewritten variant for Apple's Core ML EP (see the CoreML
section below), and the resolver auto-picks the right one based on
`-c`. If you want all five folds pre-staged before going offline, run:

```bash
scripts/fetch_weights.sh     # downloads the 5 fp16 .onnx folds (~1.35 GB) into models/
```

### 2. Build the C++ binary

For a GPU, `make opencl` is the recommended build: see
[MNN / OpenCL backend](#mnn--opencl-backend-recommended-for-gpus).

CPU-only, with ONNX Runtime (the default of plain `make`):

```bash
make            # convenience target -- wraps cmake configure + build
# or, equivalently:
cmake -S . -B build && cmake --build build -j
```

This produces `build/siamize`. `libonnxruntime.so.1` is located by RPATH:
the binary looks first in `$ORIGIN` (next to itself) and then in
`third_party/onnxruntime/lib/` (the development tree), so you can either
drop the .so next to the binary for distribution or run from a fresh
checkout without setting `LD_LIBRARY_PATH`.

#### Optional: NVIDIA GPU build (CUDA Execution Provider)

```bash
make cuda       # re-fetches GPU ORT prebuilt (only if needed) + configures + builds
```

That's the convenience shortcut. `scripts/fetch_deps.sh` takes ONNX Runtime
from Microsoft's NuGet packages (`Microsoft.ML.OnnxRuntime`, and
`.Gpu.Linux` / `.Gpu.Windows` for CUDA 12; Linux x64/arm64, macOS arm64,
Windows x64): the GitHub release tarballs it used before are no longer
available. The equivalent explicit form:

```bash
rm -rf third_party/onnxruntime build
ORT_BUILD=gpu scripts/fetch_deps.sh                  # CUDA 12.x build
cmake -S . -B build -DSIAMIZE_GPU=cuda
cmake --build build -j
```

The binary accepts `-c {auto,cpu,cuda,tensorrt,coreml}` (default
`auto`). On `auto` siamize prefers (in order): TensorRT EP (if
compiled in), CUDA EP (if compiled in), Apple Core ML EP (if compiled
in on macOS), then CPU. The EP probe is graceful — if the runtime
libraries (`libcudart`, `libcudnn`, `libcublasLt`, ...) can't be
loaded, siamize falls back to CPU with a `[cuda] unavailable`-style
log line. Pass `-c cuda` / `-c tensorrt` / `-c coreml` to force a
specific EP and fail loudly if it isn't available; `-c cpu` skips
GPU even when the build includes it.

On a multi-GPU host, `-G N` selects the device; the index matches
`nvidia-smi -L`.

CUDA runtime libraries are loaded via `dlopen`, so you may need to set
`LD_LIBRARY_PATH` to include their location. With PyTorch-managed CUDA
(pip's `nvidia-*` packages):

```bash
NV=$(python3 -c "import nvidia; print(nvidia.__path__[0])")
export LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cuda_runtime/lib:$NV/cudnn/lib:$NV/cufft/lib:$NV/curand/lib:$NV/cuda_nvrtc/lib:$NV/nvjitlink/lib:$LD_LIBRARY_PATH"
build/siamize -i ... -c cuda ...
```

With a system CUDA install, point at it via the standard `CUDA_HOME` env
var (set by the NVIDIA installer on most distros, otherwise default
`/usr/local/cuda`):

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
build/siamize -i ... -c cuda ...
```

ORT 1.26 requires **cuDNN 9** with a kernel image for your GPU's compute
capability — older GPUs (e.g., Volta sm_70) may need a cuDNN build that
explicitly includes those kernels. If cuDNN was installed separately (the
typical NVIDIA flow), make sure its `lib64/` is on `LD_LIBRARY_PATH` too;
the official installer drops it next to `$CUDA_HOME/lib64/` so the line
above usually covers it.

##### What the prebuilt CUDA bundle ships vs. what you must supply

The `siamize-*-cuda.zip` artifact produced by CI / `make package-cuda`
contains only what's redistributable: the `siamize` binary, ORT 1.26
core, and ORT's CUDA EP plugin DLLs. CUDA/cuDNN themselves are *not*
bundled — they're large (~1 GB combined for cuDNN 9 + cuBLAS + cuFFT),
and cuDNN's license forbids third-party redistribution.

| Component | In the zip | You install |
|---|---|---|
| `siamize` / `siamize.exe` | ✅ | — |
| `libonnxruntime.so.1` / `onnxruntime.dll` | ✅ | — |
| `libonnxruntime_providers_shared.so` / `.dll` | ✅ | — |
| `libonnxruntime_providers_cuda.so` / `.dll` | ✅ | — |
| `libcudart` (CUDA runtime) | ❌ | CUDA Toolkit, or `pip install nvidia-cuda-runtime-cu12` |
| `libcublas` + `libcublasLt` | ❌ | CUDA Toolkit, or `pip install nvidia-cublas-cu12` |
| `libcudnn` (cuDNN 9 for ORT 1.26) | ❌ | NVIDIA cuDNN 9 installer, or `pip install "nvidia-cudnn-cu12==9.*"` |
| `libcufft`, `libcurand`, `cuda_nvrtc`, `nvjitlink` | ❌ | CUDA Toolkit, or matching `nvidia-*-cu12` pip wheels |

##### Required shared libraries by exact filename

ORT 1.26's CUDA EP plugin (`libonnxruntime_providers_cuda.so`) is
dlopen'd at runtime. It in turn pulls in the following dependencies
*at the exact major version*:

| Library (Linux) | Library (Windows) | Provided by |
|---|---|---|
| `libcudart.so.12` | `cudart64_12.dll` | CUDA 12 runtime |
| `libcublas.so.12` | `cublas64_12.dll` | CUDA 12 |
| `libcublasLt.so.12` | `cublasLt64_12.dll` | CUDA 12 |
| `libcufft.so.11` | `cufft64_11.dll` | CUDA 12 (cuFFT is independently versioned) |
| `libcurand.so.10` | `curand64_10.dll` | CUDA 12 (cuRAND ditto) |
| `libcudnn.so.9` | `cudnn64_9.dll` | cuDNN 9 |
| `libcudnn_ops.so.9` | `cudnn_ops64_9.dll` | cuDNN 9 |
| `libcudnn_cnn.so.9` | `cudnn_cnn64_9.dll` | cuDNN 9 |
| `libcudnn_engines_precompiled.so.9` | `cudnn_engines_precompiled64_9.dll` | cuDNN 9 |
| `libnvrtc.so.12` | `nvrtc64_120_0.dll` | CUDA 12 nvrtc |
| `libnvJitLink.so.12` | `nvJitLink_120_0.dll` | CUDA 12 nvjitlink |

If any one of these is missing or its loader path is wrong, siamize's
`-c auto` probe falls back to CPU and the `[warn] ORT:` line names
the *first* missing file — e.g.:

```
[warn]     ORT: Failed to load library .../libonnxruntime_providers_cuda.so
           with error: libcublasLt.so.12: cannot open shared object file
[cuda]     unavailable (...); using CPU
```

This means cuBLAS isn't on `LD_LIBRARY_PATH`. The CUDA EP plugin loaded;
the *transitive* cuBLAS dependency didn't. Add cuBLAS's directory to
`LD_LIBRARY_PATH` (per the pip-wheels or `CUDA_HOME` one-liners
above) and re-run. The probe will then surface the *next* missing
library, if any — fix iteratively until `-c auto` reports
`[cuda]     enabled (gpuid=0)`.

To preflight before running siamize, `ldd` the CUDA EP plugin:

```bash
ldd third_party/onnxruntime/lib/libonnxruntime_providers_cuda.so | grep -E "not found|=>"
# every line should resolve; any "not found" entry names a missing lib
```

On Windows, use `dumpbin /dependents` (Visual Studio Developer Prompt):

```cmd
dumpbin /dependents third_party\onnxruntime\lib\onnxruntime_providers_cuda.dll
```

##### Windows: pointing siamize.exe at the CUDA runtime DLLs

On Windows the loader uses `PATH` (not `LD_LIBRARY_PATH`) to find DLLs.
The CUDA Toolkit installer sets the `CUDA_PATH` env var (e.g.
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x`) and usually
prepends `%CUDA_PATH%\bin` to `PATH` itself. If `siamize.exe` reports
"cannot find cudart64_12.dll" after unzipping the bundle, force-add it:

```powershell
# PowerShell
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH

# cmd.exe equivalent:
# set PATH=%CUDA_PATH%\bin;%PATH%

.\siamize.exe -i input.nii.gz -o pred.nii.gz -M 0 -c cuda
```

cuDNN's Windows installer copies its DLLs into `%CUDA_PATH%\bin` (the
default checkbox in the cuDNN MSI), so the same one-liner usually
covers cuDNN too.

For a lighter-weight install via pip wheels (no CUDA Toolkit needed):

```powershell
pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 `
            "nvidia-cudnn-cu12==9.*"   `
            nvidia-cufft-cu12 nvidia-curand-cu12 `
            nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12

# Prepend the wheel DLL dirs to PATH (Windows equivalent of the
# LD_LIBRARY_PATH one-liner shown above for Linux).
$NV = (python -c "import nvidia; print(nvidia.__path__[0])")
$env:PATH = "$NV\cublas\bin;$NV\cuda_runtime\bin;$NV\cudnn\bin;" `
          + "$NV\cufft\bin;$NV\curand\bin;$NV\cuda_nvrtc\bin;" `
          + "$NV\nvjitlink\bin;" + $env:PATH

.\siamize.exe -i input.nii.gz -o pred.nii.gz -M 0 -c cuda
```

Note: the pip wheels put their DLLs under `bin\` on Windows (vs. `lib\`
on Linux). Hardware-compatibility caveat is the same as Linux — the pip
cuDNN/cuBLAS wheels target sm_75+; older GPUs need the official NVIDIA
installer.

#### Optional: TensorRT EP (advanced, batch-processing workloads only)

For workloads that process hundreds of volumes with the same model/GPU
combo, the TensorRT Execution Provider can shave ~35% off CUDA EP wall
time. It's an opt-in build:

```bash
# Build with TRT enabled (gpu ORT prebuilt also has the TRT provider plugin).
make tensorrt
# equivalent explicit form:
# cmake -S . -B build -DSIAMIZE_GPU=tensorrt && cmake --build build -j

# Install the matching TensorRT Python wheel (ships libnvinfer + per-SM
# builder resources). Pin it to your CUDA runtime version.
pip install --user "tensorrt~=10.0"

# Make TRT libs visible alongside the CUDA libs.
TRT=$(python3 -c "import os, tensorrt_libs; print(os.path.dirname(tensorrt_libs.__file__))")
export LD_LIBRARY_PATH="$TRT:$LD_LIBRARY_PATH"

build/siamize -i input.nii.gz -o output.nii.gz \
    -M models/fold_0_fp16.onnx \
    -c tensorrt \
    --trt-cache-dir $HOME/.cache/siamize/trt
```

**Cost model on a Turing RTX 2080 SUPER (single fold):**

| Mode | Wall time | Notes |
|---|---|---|
| CUDA EP | 13.3 s | warm |
| TRT EP, first run | **962 s** | one-time engine build per fold/GPU/TRT-version |
| TRT EP, cached | **8.7 s** | ~35 % faster than CUDA, every subsequent run |

Correctness: TRT vs CUDA output → 99.97 % voxel agreement, worst per-class
Dice 0.997 (fused-kernel rounding only).

**Breakeven**: amortizing one cold engine build (962 s) against the per-run
savings (13.3 − 8.7 = 4.6 s) takes **~209 inferences per fold**. For a
5-fold ensemble that's ~209 full-volume runs end-to-end.

**Hidden costs:**

- TensorRT Python wheel: ~1 GB on disk (libnvinfer + per-arch builder
  resources for sm_75…sm_120).
- Engine cache: 274 MB per fold (1.37 GB for the 5-fold ensemble).
- Cache invalidation: any change to the ONNX model, the GPU compute
  capability, or the TRT minor version forces a fresh ~16 min/fold rebuild.

If you're not deploying to a batch server, **stick with the default CUDA
EP**. The TRT path stays available for the lab that needs it.

#### Optional: Core ML EP (Apple Silicon)

On macOS / Apple Silicon, siamize can run inference through Apple's
Core ML stack — CPU + Metal GPU + Neural Engine (ANE), selectable
via `MLComputeUnits`. Core ML is statically linked into ORT 1.26's
macOS dylib, so no separate provider plugin to fetch:

```bash
make coreml             # builds with -DSIAMIZE_GPU=coreml
build/siamize -i input.nii.gz -o pred.nii.gz -M 0 -c coreml
# or just:
build/siamize -i input.nii.gz -o pred.nii.gz -M 0       # -c auto picks CoreML on macOS
```

CoreML-relevant flags:

| Flag | Default | Effect |
|---|---|---|
| `--coreml-units {all\|cpune\|cpugpu\|cpu}` | `all` | Which hardware Core ML can route ops to. `all` = CPU + Metal GPU + ANE. |
| `--coreml-cache-dir P` | `~/.cache/siamize/coreml` | Per-host `.mlmodelc` compile cache. First run takes ~10-30 s to compile; subsequent runs hit the cache. |
| `--coreml-static-shapes 0\|1` | `1` | `RequireStaticInputShapes` knob. Default `1` pairs with the `doc=coreml` fixed-shape ONNX. |

**Important**: SIAM v0.3's encoder/decoder uses 3D `InstanceNorm`,
which Core ML's MLProgram format rejects (rank-5 input; spec
supports only rank 3-4). siamize ships under `doc=coreml` an
InstanceNorm-rewritten ONNX where each rank-5 IN is replaced with
`Reshape → InstanceNorm-rank-3 → Reshape`. The math is bit-exact
to the original. The siamize weight resolver auto-fetches the
`doc=coreml` variant when CoreML EP is active.

Compile-time RAM peaks roughly:

| `--coreml-units` | mlcompilerd peak (estimated) |
|---|---|
| `all` (CPU + GPU + ANE) | 6-8 GB |
| `cpugpu` | 4-6 GB |
| `cpu` | 1-2 GB |

If your host is RAM-tight (< 14 GB free), siamize's auto-lowmem
heuristic drops to `--coreml-units cpu` automatically. To
benchmark real ANE acceleration, run on a host with ≥ 14 GB free
RAM and pass `--coreml-units all` explicitly.

The `tools/onnx_export/rewrite_for_coreml.py` script applies the
InstanceNorm rewrite to any fp16/fp32 SIAM ONNX; it's how the
`doc=coreml` bundle was produced from the same trained weights as
`doc=dynshape`. Useful if you want to re-export with different
fold or quantization choices.

### MNN / OpenCL backend (recommended for GPUs)

siamize can also build against [Alibaba's MNN](https://github.com/alibaba/MNN)
runtime instead of ONNX Runtime. Pick this when you want GPU acceleration
on hardware that ORT doesn't cover (AMD via OpenCL, Intel iGPU, Apple
Silicon via Metal, embedded ARM via Vulkan/OpenCL) or when you want a
single small `libMNN.so` (~7 MB) instead of the ~23 MB ORT shared
library plus per-EP runtime stacks.

```bash
# Fast path -- native-Conv3D OpenCL (recommended for production):
make opencl
build/siamize -i input.nii.gz -o pred.nii.gz -M 0 -c opencl --mnn-buffer

# MNN MEX variants (same flag plumbing as cudamex / coremlmex):
make opencloct                # Octave MEX
make openclmex                # MATLAB MEX
```

`make opencl` is shorthand for the explicit two-step:

```bash
scripts/fetch_mnn.sh                            # fetches + builds patched MNN
cmake -S . -B build -DSIAMIZE_BACKEND=mnn       # build against MNN instead of ORT
cmake --build build -j
```

What `scripts/fetch_mnn.sh` does:

1. Downloads source archive from
   [NeuroJSON/MNN](https://github.com/NeuroJSON/MNN). Relevant refs:
   - **`v3.5-gpu-opt6` (default)** — `v3.5-gpu-opt5` plus the operators
     that siamize's load-time graph optimization uses, and a tensor-core
     Conv3D that shares its halo between work-groups.
   - `v3.5-gpu-opt5` — `v3.5-gpu-opt4` plus a native
     InstanceNorm (CPU and OpenCL; converter flag
     `MNN_INSTANCENORM_NATIVE=1`, with a fused LeakyReLU) and tensor-core
     Conv3D for 9 input channels and for the NCHW network input, which the
     SIAM v0.4 `v04_*_fp16.mnn` weights need; also the 1x1 / sparse
     convolution and attention work of the fork's `pz-fast-weight-pack`
     branch. v0.3 output is unchanged (0 voxels).
   - **`v3.5-gpu-opt4`** — `v3.5-gpu-opt3` plus fp16-stored
     Conv3D / ConvTranspose3D weights (`Convolution3D.quanParameter`,
     read by every backend), which the default `fold_<N>_fp16.mnn`
     weights need; older refs can only load `fold_<N>_fp32.mnn`.
   - **`v3.5-gpu-opt3`** — `v3.5-gpu-opt2` plus an OpenCL
     Conv3D on NVIDIA tensor cores (sm_70+, through inline PTX: wmma on
     sm_70, `mma.sync` on sm_75 / sm_80+), fp16 operands with fp32
     accumulation. Conv3D time drops 3.4x on a TITAN V; one fold end to
     end: TITAN V 10.1 -> 6.5 s, RTX 4090 12.0 -> 9.1 s, RTX 5090
     11.4 -> 9.0 s, 2080 SUPER 26.4 -> 14.3 s; 0.001-0.002 % of voxels
     change label. `MNN_CONV3D_TC=0` turns it off.
   - **`v3.5-gpu-opt2`** — `v3.5-gpu-opt` plus an OpenCL
     context per device, so several GPUs (`-G 0101`) each run on their own
     GPU (`v3.5-gpu-opt` shares one context, so a second GPU fails with
     `CL_INVALID_DEVICE` and falls back to the CPU).
   - **`v3.5-gpu-opt`** — `v3.5-vulkan-conv3d` plus faster GPU
     kernels for both backends: a vectorized, register-blocked OpenCL
     Conv3D (NVIDIA's OpenCL compiler split the old kernels' `vload4` into
     32-bit loads), a Vulkan Conv3D whose work-groups span output-channel
     blocks, and InstanceNorm (`LayerNorm`) kernels that split long rows
     across work-groups. See [the fork notes](tools/mnn_probe/patches/README.md).
   - **`v3.5-vulkan-conv3d`** — `v3.5-opencl-conv3d` plus the
     native-Conv3D / native-Deconv3D Vulkan path and the Vulkan
     buffer-backend fixes SIAM needs (head of the `siam-vulkan-conv3d`
     branch; see [Vulkan](#vulkan)). Only the Vulkan backend differs, so
     OpenCL / CPU builds behave exactly as with `v3.5-opencl-conv3d`.
   - **`v3.5-opencl-conv3d`** — the previous production ref:
     `v3.5-int64fix` plus a native-Conv3D / native-Deconv3D OpenCL
     BUFFER path, output tiling, a MatMul LWS fix, and the
     `siam_mnn_*_cl_error` diagnostics. Roughly **17× faster** Conv3D
     than the geometry-decomposed path on SIAM patches. (Tagged at the
     head of the `siam-opencl-conv3d` branch.)
   - **`v3.5-int64fix`** — a 12-file `int64`-overflow audit on top of
     upstream `master`. Without it, upstream MNN overflows `int32` byte
     offsets on tensors larger than 2 GB, which happens routinely after
     Conv3D decomposes into 2D ops (`Convolution3DTurn2D`); the network
     then silently produces garbage logits. This is the safe baseline
     but uses the slow decomposed Conv3D path — pin it only if you
     specifically need the minimal patch set.
2. Configures with `-DMNN_OPENCL=ON -DMNN_SEP_BUILD=OFF` so the
   OpenCL backend folds into a single `libMNN.{so,a}`.
3. Stages headers + library at `third_party/mnn/{include,lib}/`.

First run takes ~15-20 min for the MNN compile; subsequent runs are
cached at `third_party/mnn-build/`. Override the ref by passing
`MNN_REF=<branch|tag|sha>` (default `v3.5-gpu-opt6`); e.g.
`MNN_REF=v3.5-int64fix` for the minimal int64-only subset.

For a self-contained binary with no `libMNN.so` to ship next to it,
pass `MNN_STATIC=1` on the make line:

```bash
MNN_STATIC=1 make opencl
```

#### Vulkan

The same MNN build can also carry MNN's Vulkan backend, which runs on any
Vulkan 1.1 GPU (NVIDIA, AMD via Mesa RADV or AMDVLK, Intel, ARM Mali /
Adreno) through the system Vulkan loader -- no CUDA, cuDNN or OpenCL ICD:

```bash
MNN_VULKAN=1 scripts/fetch_mnn.sh               # OpenCL + Vulkan in one libMNN
cmake -S . -B build -DSIAMIZE_BACKEND=mnn && cmake --build build -j
build/siamize -i input.nii.gz -o pred.nii.gz -M 0 -c vulkan            # first Vulkan GPU
build/siamize -i input.nii.gz -o pred.nii.gz -M 0 -c vulkan -G 3       # GPU2 in vulkaninfo
build/siamize -i input.nii.gz -o pred.nii.gz -M 0 -c vulkan --mnn-fp16 # fp16 storage
```

`MNN_VULKAN=1` builds MNN's buffer-based Vulkan backend
(`-DMNN_VULKAN=ON -DMNN_VULKAN_IMAGE=OFF`) from the default
`v3.5-gpu-opt` ref, which adds a native Vulkan Conv3D /
ConvTranspose3D executor (the Vulkan counterpart of the OpenCL native-Conv3D
path) and the buffer-backend fixes SIAM needs: device-local tensor memory,
copies on the GPU's dedicated transfer queue, 5D Scale / PRelu, clean
out-of-memory errors -- see [the fork notes](tools/mnn_probe/patches/README.md).
Stock MNN Vulkan has no Conv3D kernel at all: every Conv3D falls back to the
CPU (~30 min per fold).
Vulkan output matches MNN-OpenCL on 99.9999 % of voxels and ORT-CUDA on
99.99 %; see [Performance](#mnn-gpu-fold-0-192x192x128-patch) for timings.

The siamize CMakeLists.txt auto-detects `.a` vs `.so/.dylib` under
`third_party/mnn/lib/` and switches the link line accordingly. The
static binary is ~8.4 MB unstripped / **~7.2 MB stripped** on Linux
x86_64 (vs ~3 MB exe + ~7 MB `libMNN.so` for the shared build) and
links only against `libm` / `libc` / `ld-linux` — `libpthread` /
`libdl` are absorbed into glibc, `libstdc++` is statically linked
via the existing `static link: ON` config. The OpenCL ICD is still
dlopened at runtime (MNN is built with `MNN_USE_SYSTEM_LIB=OFF`),
so the binary works on any host with a working `libOpenCL.so.1`
without baking in an OpenCL link dep.

MNN-relevant CLI flags:

| Flag | Default | Effect |
|---|---|---|
| `-c {auto\|cpu\|opencl\|vulkan\|metal}` | `auto` | MNN forward type. `auto` picks OpenCL when MNN was built with `MNN_OPENCL=ON`, else CPU. `vulkan` needs `MNN_VULKAN=1 scripts/fetch_mnn.sh` (see [Vulkan](#vulkan)); `metal` needs `MNN_METAL`. |
| `-G N` / `-G P:D` | `0` | OpenCL/Vulkan device. `-G N` is a **1-based flat index** over every OpenCL device across all platforms in `clinfo -l` order (CPU-OpenCL / PoCL included), so `-G 1` reaches a GPU on a non-zero platform without the `P:D` form; `-G 0` = auto (first GPU). Run `--list-gpu` to see the index→device table. Selecting a non-GPU device routes to the (multithreaded) CPU backend with a warning. `-G P:D` is a raw MNN platform/device escape hatch (P is MNN's post-swap order — NVIDIA/AMD first — not `clinfo`). MNN's `MNNDeviceContext` device selection is wired up correctly (it honors the chosen platform+device, including platform 0). With `-c vulkan`, `-G N` is a 1-based index over Vulkan devices in `vulkaninfo --summary` order (`-G 1` = `GPU0`) and `-G P:D` uses `D`; it is forwarded as `MNN_VULKAN_DEVICE`. |
| `--list-gpu` | — | List all OpenCL devices with their (1-based) `-G` index, then exit. |
| `--mnn-buffer` | **on (BUFFER)** | MNN OpenCL memory layout: `cl_mem` BUFFER (default) vs `image2d_t`. BUFFER is required for the shipped native-Conv3D weights (`mnn_f16`, `mnn_n3d`); without it OpenCL falls through to a slow ~3300-op geometry decomposition. Use `--mnn-image` to force IMAGE mode (only needed for the legacy int8 `mnn_i8a` weights on drivers whose `conv_2d_buf` int kernel fails to JIT-compile). |
| `--mnn-fp16` | off | Maps to MNN's `Precision_Low`: fp16 storage and compute, with a small accuracy cost. No effect on devices that report `fp16:0`. Meant for AMD, Intel and mobile GPUs: on NVIDIA OpenCL the default (fp32) already uses the tensor cores, and only the default does the post-processing on the GPU. On Vulkan it stores activations and weights in fp16 (the native Conv3D still accumulates in fp32): ~9 % faster end-to-end on RTX 4090 / 5090, 99.995 % voxel agreement with fp32. |

MNN-relevant environment variables:

| Env var | Values | Effect |
|---|---|---|
| `SIAMIZE_TUNE` | `FAST` (default) / `WIDE` / `NORMAL` / `HEAVY` / `NONE` | OpenCL kernel auto-tuning level. `FAST` is the production default — ~5 s cold cache on 5090, ~13 s on Titan V, ~26 s on 2080 SUPER. `WIDE` can pick faster LWS on Mali / Adreno but has been observed to choose **180 s** kernels on small patches with NVIDIA drivers. Tuned LWS values cache per device + model under `~/.cache/siamize/mnn-tune/opencl-fp32-<MB>m-p<plat>g<dev>.cache`. |
| `MNN_VULKAN_DEVICE` | integer | Vulkan physical-device index (`vulkaninfo --summary` order); set by `-G` for `-c vulkan`. |
| `MNN_VULKAN_NO_TRANSFER_QUEUE` | `1` | Keep host<->device copies on the compute queue instead of the GPU's dedicated transfer (copy-engine) queue. |
| `MNN_VULKAN_HOST_IMPORT` | `1` | Opt-in `VK_EXT_external_memory_host` copies straight into the caller's buffer. Off by default: pinning the pages per copy costs more than the staging memcpy it saves. |
| `MNN_VK_CONV3D_WTILE` / `_HTILE` / `_OCTILE` / `_LX` / `_LY` / `_LZ` | per layer size | Vulkan Conv3D tiling: output voxels along W and H and output-channel blocks per invocation, and the work-group shape (`MNN_VK_CONV3D_LOCAL` is an alias of `_LX`). Defaults, tuned on an RTX 5090: 2x1 voxels in 16x1x8 groups for >= 64k output voxels, 2x2 in 8x2x8 down to 8k, 1x1 in 8x4x4 below. Setting a variable overrides it for every layer; `tools/mnn_probe/layercheck.cpp` times alternatives. |
| `MNN_CONV3D_TC` | `0` | OpenCL: don't use the NVIDIA tensor-core Conv3D (`conv_3d_tc_buf.cl`, sm_70+, default on); use the fp32 kernels. |
| `MNN_CONV3D_HALO` | `1` / `0` | OpenCL, NVIDIA, with MNN `v3.5-gpu-opt6` or later: force the shared-halo tensor-core Conv3D (`conv_3d_tc_halo_buf.cl`) on or off. Default: on where it was measured faster (Volta, RTX 30 / 40 / 50: sm_70, sm_80+); off on sm_75 (Turing, no gain). |
| `SIAMIZE_GPU_FOLDS` | `0` | MNN OpenCL, several folds: copy each fold's logits back and sum them on the CPU, instead of summing all folds on the GPU (default). |
| `SIAMIZE_GRAPH_OPT` | `0` | MNN OpenCL, with MNN `v3.5-gpu-opt6` or later: run the graph as it is in the `.mnn` file instead of rewriting it at load time (`src/mnn_graph.cpp`). |
| `SIAMIZE_GPU_POST` | `0` | MNN OpenCL: keep the label post-processing (normalize, back-resample, argmax) on the CPU. By default, for label output from one fold on one GPU, it runs on the GPU from the device-side logits accumulator and only one byte per voxel is read back (RTX 5090: 8.9 -> 5.7 s, peak RAM 3.1 -> 1.4 GB, identical labels). |
| `SIAMIZE_ENGINE_PREFETCH` | `0` | MNN: don't build the engines ahead. By default the first engine is built in the background while the input loads, and with >= 20 GB of VRAM each later one (other folds, the v0.4 cascade's second stage) while the previous one runs; `0` keeps only the model-parse prefetch. |
| `SIAMIZE_PHASE` | `1` | Print per-phase timings (input load, preprocessing, model load, tiles, post-processing, save) and the engine's setup times. |
| `MNN_CONV3D_LEGACY` | `1` | OpenCL: use the original `conv_3d_buf_nc4dhw4` / `_t22` Conv3D kernels instead of `conv_3d_buf_opt` (A/B comparison). |
| `MNN_LAYERNORM_NOSPLIT` | `1` | OpenCL and Vulkan: keep the one-work-group-per-row LayerNorm kernels instead of the split-row path used for rows of >= 64k values. |
| `SIAMIZE_PRECISION` | `high` (default) / `normal` / `low` | Maps to `BackendConfig::PrecisionMode`. `low` is the same as `--mnn-fp16`. `normal` stores in fp16 and accumulates in fp32. |

Weights are served as pre-converted `.mnn` binaries from
`doc=mnn_f16` on NeuroJSON. Files are dynamic-shape and run on the
native-Conv3D path; their Conv3D / ConvTranspose3D weights are stored
in fp16 (`Convolution3D.quanParameter`, NeuroJSON/MNN `v3.5-gpu-opt4`
or later), which is lossless for SIAM: the weights come from the fp16
ONNX export, so none of the 141M values changes. The `-M 0` shortcut
expands to `fold_0_fp16.mnn` on this build and the resolver caches
under `~/.cache/siamize/models/mnn_f16/`. Each fold is ~283 MB
uncompressed (93-104 MB gzipped on the wire); the full 5-fold
ensemble is ~1.4 GB on disk. Labels are identical to the fp32 files
(OpenCL on four NVIDIA GPUs, CPU); with the tensor-core Conv3D the
session setup is also shorter (RTX 5090: 4.5 -> 3.6 s per run).

The previous fp32 files (`fold_<N>_fp32.mnn`, ~566 MB, `doc=mnn_n3d`,
cached under `mnn_n3d/`) stay on the server for older builds and are
still resolved when named explicitly (`-M fold_0_fp32.mnn`).
`tools/cpp/conv3dToFp16` in the NeuroJSON/MNN fork re-stores any
`.mnn`'s 3D-convolution weights in fp16 (and reports what the rounding
changed); `MNNConvert --fp16` now does the same for Conv3D.

Accuracy vs the fp16 ONNX reference on `tests/sub-01_T1w.nii.gz`:

| Backend | Argmax match | Mean foreground Dice |
|---|---|---|
| MNN-CPU (fp32 weights `.mnn`) | 99.39% | 0.9862 |
| MNN-OpenCL (native Conv3D, fp32, `--mnn-buffer`) | 99.39% | 0.9862 |
| MNN-OpenCL (native Conv3D, IMAGE) | 99.39% | 0.9862 |

Trade-offs vs the ORT path:

- **+** Single-vendor-free build. The same `libMNN.{so,a}` runs on
  NVIDIA, AMD, Intel, Apple Silicon, and ARM SBCs without per-EP
  prebuilt bundles.
- **+** Native-Conv3D fast path is competitive with ORT-CUDA on
  modern NVIDIA hardware (see [Performance](#mnn-opencl-v040)) and runs across vendors that ORT-CUDA doesn't cover.
- **+** MATLAB / Octave MEX targets: `make openclmex`,
  `make opencloct` (see `matlab/README.md`).
- **~** Weights are the same size as the fp16 ONNX bundle (~283 MB /
  fold): the Conv3D weights are stored fp16 and expanded at load.
- **~** CPU runs are multithreaded — `-t 0` auto-selects up to 32
  (MNN's thread-pool cap; the ORT path caps at 16). The native
  Conv3D / Deconv3D executors bypass `CPURaster`, retiring the old
  `numThread >= 4` segfault. MNN-CPU is ~2× slower and lighter than
  ORT's MLAS CPU EP, and matches it to within a voxel.
- **-** Pre-built int8 `mnn_i8a` weights (the older 2D-decomposed
  bundle) are reachable via `-M /path/to/fold_X_int8.mnn` for
  reference, but on NVIDIA OpenCL the BUFFER int kernels silently
  produce zero output; only the IMAGE backend (no `--mnn-buffer`)
  is correct, at ~9 minutes / fold on 5090.

The MNN backend is an exclusive build-time alternative to ORT — you
pick one with `-DSIAMIZE_BACKEND={ort,mnn}` and the binary ships
only that runtime. To keep both around for comparison, use separate
build directories (`build/` for ORT, `build-mnn/` for MNN).

### 3. Run

```bash
# Full 5-fold ensemble (the digit shortcut expands to fold_<N>_fp16.onnx or .mnn;
# any missing weight auto-downloads into the shared cache).
build/siamize -i input.nii.gz -o output.nii.gz -M 0,1,2,3,4 -v

# Single-fold prediction is also supported:
build/siamize -i input.nii.gz -o output.nii.gz -M 0 -v

# Explicit paths still work alongside shortcuts:
build/siamize -i input.nii.gz -o output.nii.gz \
    -M models/fold_0_fp16.onnx,models/fold_1_fp16.onnx
```

`-t/--thread` defaults to `0` = auto. The ORT build caps the auto value
at `min(hardware_concurrency, 16)` (empirical — see the "CPU thread
tuning" section below for the Threadripper measurements that motivated
it); the MNN build caps at `min(hardware_concurrency, 32)` (MNN's
thread-pool ceiling). Pass an explicit `-t N` to override.

#### Useful flags (CLI quick reference)

The most-used options beyond `-i / -o / -M / -c`:

| Flag | Effect |
|---|---|
| `-v / --verbose` | progress messages (default ON since 0.1.0). Pair with `-q / --quiet` to silence. |
| `-G N` or `-G P:D` | GPU device. `-G N` = CUDA / TensorRT device id (matches `nvidia-smi -L`; siamize sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`); for the MNN backend it is a 1-based flat OpenCL device index across all platforms (run `--list-gpu` for the mapping). `-G P:D` = raw MNN OpenCL/Vulkan platform `P` + device `D`. |
| `-G 0101` + `-W a,b` | Run on [several GPUs](#several-gpus) at once; `-W` sets their shares. |
| `--siam 0.3\|0.4` + `--lowres` | SIAM version, default `0.3`; see [SIAM v0.4](#siam-v04---siam-04). `--lowres` runs only v0.4's 1 mm stage. |
| `--parcel dk`, `--parcel-merge` | [Cortical parcellation](#cortical-parcellation---parcel-dk), as a second file or merged into the labels. |
| `--step r` | Stride of the sliding window as a fraction of the patch, default `0.5`. `0.75` or `1` is faster, with slightly more error at the seams. |
| `--list-gpu` | (MNN build) list all OpenCL devices with their 1-based `-G` index, then exit. |
| `-t N` | CPU worker threads. Default auto = `min(hc, 16)` (ORT) / `min(hc, 32)` (MNN). |
| `-P ZxYxX` | Sliding-window patch size, default `256x256x192` (v0.4: `192x192x192`). Smaller patches → lower peak memory, more tiles. Requires dynamic-axes ONNX. |
| `-u S` | Target isotropic spacing in mm, default `0.75` (v0.4: `0.5`, or `1.0` with `--lowres`). |
| `-C N\|spm` | Output classes. Default: `18` (SIAM v0.3) or `9` (v0.4). `-C spm` merges them into SPM12's 6 tissues: labels 0 Air, 1 GM, 2 WM, 3 CSF, 4 Bone, 5 Soft; `--tpm` channels GM, WM, CSF, Bone, Soft, Air. |
| `--tpm [0\|1]` + `--tpm-t T` | Write a 4D tissue probability map (per-voxel softmax over classes) instead of a uint8 labelmap. `--tpm-t > 1` softens the softmax. |
| `--tpm-bits 16\|8\|32` | TPM storage. `16` (default): uint16 `round(p*65535)`, max error 7.7e-6, the argmax labels unchanged, ~14-17× smaller than float32 (kwong scan: 334 MB → 24 MB `.bnii`, 327 MB → 19 MB `.nii.gz`). `8`: uint8, error 2e-3 (~5 MB). `32`: exact float32. The scale is stored as NIfTI `scl_slope` / JNIfTI `ScaleSlope` (`ScaleOffset` 0), so readers that apply it get probabilities in [0, 1]. |
| `--upsample` | Save at the network's internal canonical-RAS grid (0.75 mm, or 0.5 mm with v0.4) instead of resampling back to the input grid. |
| `--shuffle` | Apply the JData `_ArrayShuffle_` byte-shuffle (element size: 4 for float32, 2 for uint16) before zlib on TPM `.jnii`/`.bnii` output. 1.5-2.5× smaller float32 payload, ~10% smaller uint16, for spec-compliant readers. |
| `--lowmem` | Force the full low-memory preset (smaller patch + tighter EP knobs). Auto-applied on hosts with < 14 GB free RAM / < 12 GB free VRAM. |
| `--no-arena` | Disable ORT's CPU memory arena (saves ~16 GB peak RSS on the 18-class model at ~1.5× wall cost). |
| `--cudnn-max-workspace 0` + `--arena-extend same` + `--cudnn-algo heuristic` | Tight-VRAM GPU recipe (8 GB consumer cards). |
| `--gpu-mem-limit N[K\|M\|G]` | Cap the CUDA EP arena. |

Run `build/siamize --help` for the full list with longer descriptions.

#### JNIfTI containers (`.jnii` / `.bnii`)

In addition to NIfTI-1, `siamize` reads and writes
[JNIfTI](https://neurojson.org/jnifti) — the JData/BJData wrapping
of NIfTI metadata + voxel data used by the NeuroJSON ecosystem.
Input format is inferred from the file extension; output format is
selected via `-F/--format`:

```bash
# Text-JSON JNIfTI labelmap (human-readable; slabelac + base64 payload)
build/siamize -i input.nii.gz -o labels.jnii -M 0 -F jnii

# BJData binary JNIfTI labelmap (compact binary; slabelac raw bytes)
build/siamize -i input.nii.gz -o labels.bnii -M 0 -F bnii

# the same, zlib-compressed for jsonlab 2.9.8 and other readers without slabelac
build/siamize -i input.nii.gz -o labels.bnii -M 0 -F bnii --jdata zip=zlib

# JNIfTI input (e.g. produced by jsonlab's savejd):
build/siamize -i preproc.bnii -o labels.bnii -M 0 -F bnii
```

| `-F` | Output container | Payload | Notes |
|---|---|---|---|
| `nii` (default) | NIfTI-1 (`.nii`, gzipped if `.gz`) | raw bytes | Smallest for sparse uint8 labelmaps. |
| `jnii` | JSON-text JNIfTI | labels: slabelac, TPM: zlib; base64 | Human-readable; pairs with `loadjd` / `jsonlab`. |
| `bnii` | BJData binary JNIfTI | labels: slabelac, TPM: zlib (raw bytes) | Compact binary; pairs with the NeuroJSON ecosystem. |

Label maps are compressed with **slabelac**, jdai's lossless coder for
label volumes (3-D neighbour contexts and rANS): on `sub-01_T1w` the
`.bnii` labelmap is 119 KB, against 354 KB with zlib and 288 KB as
`.nii.gz`. A label map is stored in 64 × 64 × 64 tiles (`_ArrayChunks_`,
`--jdata chunk=auto`, the default with slabelac; ~3 % larger than one
stream), which readers decode on several threads (5 ms instead of 32 ms
on 8 threads; `--jdata chunk=0` writes one stream). Reading slabelac
needs jsonlab 2.9.9 or later, or
[jdai](https://github.com/NeuroJSON/jdai) (C++, Python, MATLAB/Octave);
`--jdata zip=zlib` writes zlib payloads, which jsonlab 2.9.8 reads.

`--jdata 'key=val,...'` sets the JData encoding of the JNIfTI output:
`zip=` (zlib, gzip, lz4, lz4hc, slabelac, labelac, base64, none),
`level=`, `thread=`, `chunk=` (`auto` or a tile shape such as
`64x64x64`: N-D tiles, read region by region), `index=1` (the tiles'
byte offsets), `const=1`, `shuffle=`, `min=` and `align=`; see
`siamize --help`. Voxel-identical
round-tripping has been verified for `.nii.gz` ↔ `.jnii` ↔ `.bnii`
inputs on the bundled `sub-01_T1w.nii.gz` (100 % agreement, 5-fold
ensemble).

`.jnii` / `.bnii` labelmap and TPM outputs additionally carry a
JGIFTI-style `LabelTable` at
`NIFTIHeader._DataInfo_.LabelTable` — anatomical names + per-tissue
RGBA colors keyed by label ID: SIAM v0.3's 18 classes, v0.4's 9 classes, or
SPM12's 6 tissues when `--classes spm` is set. The `--classes spm`
label map is 0 Air (the background), 1 GM, 2 WM, 3 CSF, 4 Bone,
5 Soft; its `--tpm` map keeps spm12/tpm/TPM.nii's channel order (GM,
WM, CSF, Bone, Soft, Air). Viewers that honour the
[JGIFTI spec](https://github.com/NeuroJSON/jgifti) render tissue
names and colors instead of an unlabeled colormap. NIfTI-1 label
output (`.nii` / `.nii.gz`) carries the same LabelTable as JSON in a
header extension (ecode 6), with intent NIFTI_INTENT_LABEL.

For TPM output (`--tpm`) on the `.jnii` / `.bnii` path, opt into
byte-shuffle compression with `--shuffle`. The flag wraps the
payload with a JData `_ArrayShuffle_` annotation (the element size:
4 for fp32, 2 for uint16; blosc2-style per-byte plane regrouping
before zlib), giving 1.5-2.5× smaller fp32 files at no decode cost on
JData-spec-compliant readers (siamize itself, jsonlab 2.9.9+, jdai).
Default OFF for interop with jsonlab 2.9.8, which doesn't implement
the unshuffle.

### Cortical parcellation (`--parcel dk`)

`--parcel dk` also divides the cerebral gray matter into the 68 Desikan-Killiany
regions, with brainchop's DKatlas network. It takes about 2 s on an OpenCL GPU, or
about 30 s on the CPU. Its weights are built into siamize.

```bash
# labels.nii.gz and labels_dk.nii.gz (1..34 left, 35..68 right, 0 elsewhere)
siamize -i T1w.nii.gz -o labels.nii.gz --parcel dk

# one file: cortical GM becomes 100 + the region (101..134 left, 135..168 right)
siamize -i T1w.nii.gz -o labels.nii.gz --parcel-merge
```

It applies to label maps, not to `--tpm`. `--parcel-weights FILE` uses other DKatlas
weights.

### Several GPUs

A mask of 0s and 1s after `-G` runs one scan on several GPUs. Digit *i* stands for the
device `-G i` (from `--list-gpu`); in the ONNX Runtime builds it is CUDA device *i* - 1.

```bash
siamize -i T1w.nii.gz -o labels.nii.gz -G 11          # devices 1 and 2
siamize -i T1w.nii.gz -o labels.nii.gz -G 0101        # devices 2 and 4
siamize -i T1w.nii.gz -o labels.nii.gz -G 11 -W 2,1   # device 1 takes 2/3 of the tiles
```

Without `-W`, the devices take tiles from one queue, so a faster one does more of them.

### SIAM v0.4 (`--siam 0.4`)

[SIAM v0.4](https://huggingface.co/RomainValabregue/siam-model-v04) replaces
v0.3's single 0.75 mm network with an nnU-Net cascade of the tissue model
(`Dataset782_Ano4DS_vAllen_nolesP2`): a **1 mm first stage** (`3d_lowres`, patch
224x192x160) and a **0.5 mm second stage** (`3d_cascade_fullres`, patch
192x192x192) whose input is the image plus the first stage's labels, one-hot.
Both are 6-stage ResEnc U-Nets (features 32..320, 102M parameters per fold).
v0.4 has **9 tissue classes** instead of 18:

| v0.4 label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| class | background | GM | Thal | deep_nuclei | WM | Cereb | CSF | Skull | Head |

Compared with v0.3: amygdala and hippocampus are part of GM, the basal
ganglia (pallidum, putamen, caudate, accumbens) are one deep_nuclei class,
the cerebellum class holds the whole cerebellum, and dura and vessels go to
CSF / Head. (The finer regions are separate v0.4 region models, not ported.)

```bash
siamize -i T1w.nii.gz -o labels.nii.gz --siam 0.4             # cascade, fold 0
siamize -i T1w.nii.gz -o labels.nii.gz --siam 0.4 -M 0,1,2,3,4 # 5-fold ensemble
siamize -i T1w.nii.gz -o labels.nii.gz --siam 0.4 --lowres    # 1 mm stage only
siamize -i T1w.nii.gz -o tpm.nii.gz --siam 0.4 --tpm 1        # 9-channel TPM
siamize -i T1w.nii.gz -o spm.nii.gz --siam 0.4 -C spm         # SPM 6 tissues
```

MATLAB / Octave: `siamize(img, 0, struct('siam', 0.4))` (`'lowres', 1` for the
first stage only).

The weight files are `v04_lowres_fold_<N>_fp16.{mnn,onnx}` and
`v04_cascade_fold_<N>_fp16.{mnn,onnx}`, downloaded from `db=siam_v04` on
NeuroJSON (docs `mnn_f16` / `dynshape`, as v0.3's) into the usual cache;
`tools/onnx_export/export_v04.py` exports them from the Hugging Face
`.safetensors` checkpoints. The `.mnn` files need NeuroJSON/MNN with the
native InstanceNorm (`MNN_INSTANCENORM_NATIVE=1` at conversion; see
`tools/mnn_probe/patches/README.md`).

**Accuracy** (kwong scan, against nnU-Net 2.8.1's own predictor on the same
weights, `tools/onnx_export/ref_v04.py`): fold 0, 99.69 % of voxels agree
(Dice GM 0.994, WM 0.996, Thal 0.997, deep_nuclei 0.992, Cereb 0.993, CSF
0.987, Skull 0.989, Head 0.993); 5 folds, 99.76 %. MNN OpenCL on four GPUs,
the MNN CPU backend and ONNX Runtime CUDA agree with each other to within
~0.01 % of voxels. As for v0.3, the remaining gap is mostly the cubic
resampling of the input (the 1 mm stage alone: 99.75 %). Smaller patches
cost more accuracy than with v0.3 (160x160x128: 98.9 %), so siamize keeps
the plans' patches on any GPU with >= 7 GB.

**Speed** (kwong, 256x256x128 at 1x1x1.33 mm, end to end, warm runs; MNN
OpenCL with fp16 weights unless noted; the TITAN V is on a PCIe x1 link).
These were measured before the last optimizations of v0.4.0, which make one MNN fold
1.4 to 2.4 times faster ([current times](#mnn-opencl-v040)):

| GPU | v0.3 fold 0 | v0.4 `--lowres` fold 0 | v0.4 cascade fold 0 | v0.4 cascade 5 folds |
|---|---|---|---|---|
| RTX 5090 | 3.2 s | 2.1 s | 6.3 s | 37.4 s |
| RTX 4090 | 4.6 s | 2.6 s | 8.8 s | 51.3 s |
| TITAN V | 7.7 s | 3.2 s | 19.7 s | 140.2 s |
| RTX 2080 SUPER (8 GB) | 8.1 s | 7.3 s | 33.2 s | 158.0 s |
| ONNX Runtime CUDA, RTX 5090 | 6.1 s | 2.9 s | 11.7 s | |
| ONNX Runtime CUDA, RTX 4090 | 5.6 s | 2.4 s | 13.8 s | |
| nnU-Net 2.8.1 (PyTorch), RTX 5090 | | 12.8 s | 96.5 s | 106.7 s |

(nnU-Net: prediction time only, after a few seconds of model loading.)
ONNX Runtime on an 8 GB GPU needs `--lowmem` or `-P 160x160x128` for v0.4.
Most of the cascade's time is its 0.5 mm stage (36 tiles of 192^3 on this
head); `--lowres` is the 1 mm tissue segmentation alone.

### 4. Regression test (optional)

```bash
tests/run_regression.sh
```

Runs the bundled sample through `build/siamize` and reports voxel
agreement vs `tests/pred_ref_allfolds.nii.gz`.

## Docker

Published on Docker Hub as
**[`openjdata/siamize`](https://hub.docker.com/r/openjdata/siamize)** — a single
CUDA 12 + cuDNN 9 image bundling **both** backends, ready to run with no host
build:

| Binary (entrypoint) | Backend | Use |
|---|---|---|
| `siamize` (default) | ONNX Runtime / CUDA EP | NVIDIA GPUs |
| `siamize-opencl` | MNN / OpenCL (+ CPU) | NVIDIA / AMD / Intel GPUs, or CPU |

The MNN/OpenCL binary is statically linked (~9 MB, no `libMNN.so`) and dlopens
the OpenCL ICD at runtime; the ORT binary ships alongside its CUDA EP libs.

### Pull (prebuilt)

```bash
docker pull openjdata/siamize:v2026.6     # https://hub.docker.com/r/openjdata/siamize
```

`v2026.6` contains siamize v0.2.0. For the options added in v0.4.0 (`--siam 0.4`,
`--parcel`, several GPUs), build the image from source as below.

The Run examples below use `openjdata/siamize:v2026.6`; if you build locally
(next section) the image is just `siamize:v2026.6` — substitute accordingly.

### Build (from source)

The two binaries are compiled in a throwaway builder stage, so the first build
takes ~15-20 min (the MNN compile) but the final image stays slim.

```bash
make dockerimg                       # builds siamize:v2026.6 (calendar-version tag)
# override the tag / CUDA base on the make line:
make dockerimg DOCKER_IMG=openjdata/siamize:v2026.6 DOCKER_CUDA=12.4.1
# or call docker directly (build context is the repo root):
docker build -f docker/Dockerfile -t siamize:v2026.6 .
```

The tag is a calendar version `vYYYY.M`; bump `DOCKER_IMG` per release.

### Run

`--gpus all` is **required** for any GPU path — it exposes the GPU *and*
injects the NVIDIA OpenCL driver. Mount your data at `/data` and a named
volume at `/cache` to persist auto-downloaded fold weights (and the OpenCL
kernel-tuning cache) across runs.

```bash
# ONNX Runtime / CUDA (default entrypoint) -- 5-fold ensemble:
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.nii.gz -M 0,1,2,3,4 -c cuda

# Single fold (faster, lighter):
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.nii.gz -M 0 -c cuda

# MNN / OpenCL (vendor-neutral GPU; override the entrypoint):
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    --entrypoint siamize-opencl openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.nii.gz -M 0 -c opencl

# List the OpenCL devices the container sees (then pick one with -G N):
docker run --rm --gpus all --entrypoint siamize-opencl openjdata/siamize:v2026.6 --list-gpu

# CPU (no --gpus needed) — either binary, pass -c cpu:
docker run --rm -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.nii.gz -M 0 -c cpu              # ORT CPU
docker run --rm -v "$PWD":/data -v siamize-cache:/cache \
    --entrypoint siamize-opencl openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.nii.gz -M 0 -c cpu              # MNN CPU

# 4D tissue-probability map instead of a labelmap:
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/tpm.nii.gz -M 0,1,2,3,4 -c cuda --tpm

# SPM12's 6 tissues:
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/spm.nii.gz -M 0 -c cuda -C spm

# JNIfTI output (.jnii / .bnii for the NeuroJSON ecosystem):
docker run --rm --gpus all -v "$PWD":/data -v siamize-cache:/cache \
    openjdata/siamize:v2026.6 \
    -i /data/in.nii.gz -o /data/labels.jnii -M 0 -c cuda -F jnii
```

To confirm an OpenCL run is on the GPU (not a silent CPU fallback), the log
shows `device=opencl` with no `OpenCL init error` line, and `nvidia-smi` shows
GPU activity during the run. CPU-only hosts work too: drop `--gpus all` and
pass `-c cpu` (the CUDA EP reports unavailable and falls back; MNN likewise
falls back to its CPU backend).

### Push to Docker Hub

```bash
docker login
docker tag siamize:v2026.6 openjdata/siamize:v2026.6
docker push openjdata/siamize:v2026.6   # -> https://hub.docker.com/r/openjdata/siamize
```

## MATLAB / GNU Octave bindings

The same inference pipeline is callable from MATLAB and Octave through a
thin MEX (`siamex.mex*`) wrapped by a pure-MATLAB dispatcher
(`matlab/siamize.m`). MEX and CLI predictions are bit-identical (they
share the `siamize_core` C++ sources; the in-memory pipeline is
`src/segment.cpp`, shared with the Python module).

### Build

CPU-only MEX (works on every host):

```bash
# Octave (Linux/macOS):
make mex-octave              # -> matlab/siamex.mex

# MATLAB (Linux/macOS/Windows):
make mex-matlab              # -> matlab/siamex.mexa64 / .mexmaca64 / .mexw64
```

GPU-enabled MEX variants (same CLI capabilities as the corresponding
`siamize` binary build):

```bash
# CUDA EP (NVIDIA, Linux/Windows):
make cudaoct                 # Octave MEX,  -DSIAMIZE_GPU=cuda
make cudamex                 # MATLAB MEX,  -DSIAMIZE_GPU=cuda

# CoreML EP (Apple Silicon, macOS):
make coremloct               # Octave MEX,  -DSIAMIZE_GPU=coreml
make coremlmex               # MATLAB MEX,  -DSIAMIZE_GPU=coreml
```

All targets drop the `.mex*` next to `matlab/siamize.m` so the
wrapper finds it via its `addpath` auto-detection. Equivalent
explicit CMake forms (any of the above translates to):

```bash
cmake -S . -B build -DSIAMIZE_BUILD_OCTAVE_MEX=ON  [-DSIAMIZE_GPU=cuda|coreml]
# or:
cmake -S . -B build -DSIAMIZE_BUILD_MATLAB_MEX=ON  [-DSIAMIZE_GPU=cuda|coreml]
cmake --build build -j
```

The bundled jsonlab submodule (`matlab/jsonlab/`) provides
`loadjd` / `savejd` / `loadnifti` / `jnii2nii` / `savejnifti` / etc.;
`siamize.m` adds it to the path automatically if it isn't already
visible.

### Calling format

`siamize.m` accepts flexible inputs and returns a single jnifti
struct (`nii.NIFTIHeader` + `nii.NIFTIData`). The same struct is
written to disk when an outputfile is supplied.

```matlab
% one-shot file -> file (defaults: single-fold fold_0, auto-downloaded)
siamize('input.nii.gz', 'labels.nii.gz');

% cross-format: read .nii.gz, write binary JNIfTI, full 5-fold ensemble
siamize('input.nii.gz', 'labels.bnii', 0:4);

% struct input (jnifti or readnifti-style), in-memory labels
nii_in  = loadnifti('input.nii.gz');
nii_out = siamize(nii_in);        % nii_out.NIFTIData is uint8 3D labels

% bare 3D array, default centered affine inferred
nii_out = siamize(my_volume);
nii_out = siamize(my_volume, 0);                       % single fold by shortcut
nii_out = siamize(my_volume, '0,2,4', 'verbose', true);

% explicit affine + output file + ensemble + opts
siamize(my_volume, A, 'labels.nii.gz', 0:4, 'compute', 'cuda');

% multi-GPU box, pick the GPU 1 of N (matches `nvidia-smi -L` index):
siamize('in.nii.gz', 'lab.nii.gz', 0:4, 'compute', 'cuda', 'gpu', 1);

% CoreML EP (Apple Silicon; needs MEX built via `make coremlmex` / coremloct):
siamize('in.nii.gz', 'lab.nii.gz', 0, 'compute', 'coreml');

% SIAM v0.4 (add 'lowres', 1 for its 1 mm stage only):
siamize('input.nii.gz', 'labels.nii.gz', 0, 'siam', 0.4);

% Desikan-Killiany cortical regions, as a second output:
[nii_out, dk] = siamize('input.nii.gz', 0, 'parcel', 'dk');

% TPM mode: nii_out.NIFTIData becomes 4D single (float32) [X, Y, Z, 18]:
nii_tpm = siamize('input.nii.gz', 0:4, 'tpm', true, 'tpm_t', 1.5);
siamize('input.nii.gz', 'tpm.nii.gz', 0:4, 'tpm', true);  % save TPM to disk

% SPM12's 6 tissues (0 Air, 1 GM, 2 WM, 3 CSF, 4 Bone, 5 Soft):
siamize('input.nii.gz', 'spm.nii.gz', 0, 'classes', 'spm');

% Upsample mode: save at the network's own grid (0.75 mm for v0.3) instead of the input grid.
siamize('input.nii.gz', 'pred_hires.nii.gz', 0, 'upsample', true);
```

| First arg | Interpretation |
|---|---|
| `'file.{nii,nii.gz,jnii,bnii}'` | read via `loadjd`; affine taken from header |
| jnifti struct (`.NIFTIData` + `.NIFTIHeader.Affine`) | passthrough |
| readnifti struct (`.img` + `.hdr.srow_*`) | passthrough; affine from sform |
| 3D numeric array | identity rotation + centered translation synthesized when no affine follows |

The `models` argument accepts numeric indices, char shortcuts, full
paths, or mixes thereof: `0`, `0:4`, `'0,2,4'`, `{'0','fold_3_fp16.onnx'}`.
Output extension picks the writer (`.nii[.gz]` → `jnii2nii`,
`.jnii`/`.bnii` → `savejnifti`). The shared weight cache
(`$SIAMIZE_CACHE_DIR`) is reused so a single download serves both the
MEX and the CLI binary. Full reference: [`matlab/README.md`](matlab/README.md).

### Tests

```bash
make mex-test
# equivalent: octave-cli --no-gui --eval "cd matlab/tests; run_tests('--exit')"
```

37 unit tests that stub the underlying MEX so they run in under a
second and require no ORT or weight files. They cover argument-form
dispatch, default-affine math, model-spec parsing, file-in/file-out
across the four extensions, source-header preservation, and the error
paths. CI runs the same suite on both Octave and MATLAB legs.

## Python module

`pip install siamize` gives the same pipeline as the MEX (`src/segment.cpp`) on MNN, with OpenCL
(any GPU vendor) and the CPU. It also installs the `siamize` command line program. See
[python/README.md](python/README.md).

```python
import siamize
nii = siamize.segment("t1.nii.gz", "seg.nii.gz", siam=0.4)   # a jnifti dict; also saved
labels = nii["NIFTIData"]                                      # uint8 (X, Y, Z) on the input grid
tpm = siamize.segment("t1.bnii", range(5), tpm=True)["NIFTIData"]   # float32 (X, Y, Z, C)
```

`siamize.segment()` follows `matlab/siamize.m`: the same inputs (a file, a jnifti, or an array and
its affine), `outputfile` and models arguments, options (`compute`, `gpu` 0-based, `classes='spm'`,
`tpm`, `upsample`, `parcel`, ..., case-insensitive), and outputs (a jnifti with the input's header
and the LabelTable, plus `dk` with `parcel='dk'`). Files go through jdata. It returns the CLI's labels exactly, at the CLI's speed.

To build it from a checkout, run `pip install .`. A missing `third_party/mnn` is built first with
`scripts/fetch_mnn.sh`, which takes about 15-20 minutes. The wheels are built by
`.github/workflows/wheels.yml` (cibuildwheel: Linux x86_64 manylinux_2_28, macOS arm64, Windows
x64, CPython 3.9-3.14). The workflow uploads them to PyPI for `v*` tags.

## Layers, in dependency order

```
py/siam_ref.py          # slim PyTorch reference, used to validate (2)
                              │
                              v
tools/onnx_export/      # PyTorch → fp16 .onnx; uses py/siam_ref to verify
                              │
                              v
src/  +  CMakeLists.txt # C++ standalone with ONNX Runtime, uses .onnx from (2)
        │       │
        │       └───>  build/siamize          # CLI binary
        │
        └─────────>    build/siamex.mex*      # MATLAB / Octave MEX
                              │               (shares siamize_core sources)
                              v
                       matlab/siamize.m       # pure-MATLAB dispatcher
                       matlab/jsonlab/        # bundled NeuroJSON jsonlab (submodule)
                       matlab/tests/          # Octave + MATLAB unit tests
```

## Footprint

| Artifact | Size |
|---|---|
| `build/siamize` binary (static-linked C++/zlib/OpenMP) | ~2-3 MB |
| `matlab/siamex.mex` (Octave MEX, dynamic libstdc++) | ~200 KB |
| `matlab/siamex.mexa64` (MATLAB MEX, static libstdc++) | ~3-4 MB |
| `libonnxruntime.so.1.26.0` | 23 MB |
| One SIAM v0.3 fold, `.onnx` or `.mnn` (fp16) | 270-283 MB |
| Five folds | 1.35 GB |
| **Single-fold deployable bundle** | **≈295 MB** |

vs. the original SIAM stack: multi-GB PyTorch + nnU-Net + torchio
install, plus 5.7 GB checkpoints (5 × 1.14 GB `checkpoint_final.pth`).
The .pth files are ~4× larger per fold than siamize's .onnx not just
because of fp32-vs-fp16 (~2×) but also because nnUNet's
`dynamic_network_architectures` wrapper exposes every conv weight
under multiple Python attribute paths (`module.conv` AND
`module.all_modules[0]`, plus a `decoder.encoder.*` mirror), and
PyTorch's pickle serialization doesn't fully dedup the shared
storage across those paths. ONNX export traces the computation
graph instead of the module tree, so the resulting `.onnx`
references each underlying tensor exactly once.

### Runtime shared-library dependencies of `siamize`

```
libonnxruntime.so.1    # the only non-glibc dep; bundled with the binary
libm.so.6              # glibc
libc.so.6              # glibc
ld-linux-x86-64.so.2   # glibc
```

`libstdc++`, `libgcc`, `libgomp`, `libz` and `nifti_clib` are all statically
linked into the binary (CMake option `SIAMIZE_STATIC_LINK=ON`, the default).
The `libstdc++` / `libgcc` / `libpthread` etc. that show up in `ldd` output
are transitive deps of `libonnxruntime.so.1`, not of `siamize` itself —
verifiable via `readelf -d build/siamize | grep NEEDED`. ONNX Runtime
ships only as a `.so` (Microsoft does not provide a static `.a`); building
ORT from source statically is possible but a substantial undertaking and
not done by default here.

To toggle the static linking, pass `-DSIAMIZE_STATIC_LINK=OFF` to CMake.

## Platforms

The C++ code is portable C++17 and the build is CMake-driven. CI builds
the binary on all three:

| Host | Toolchain | Static-linked C/C++ runtime? |
|---|---|---|
| Linux x86_64 / aarch64 | GCC (Apt) | yes (`-static-libstdc++ -static-libgcc`, static `libgomp.a`, static `libz.a`) |
| macOS x86_64 / arm64   | Apple clang | partial: relies on libc++ (ABI-stable on macOS); OpenMP via Homebrew `libomp` |
| Windows x64            | MSVC | yes (`/MT` static CRT); `onnxruntime.dll` copied next to `siamize.exe` |

On every platform the binary ships with `libonnxruntime` (`.so` / `.dylib` /
`.dll`) sitting next to it; everything else statically linkable is statically
linked by default. Set `-DSIAMIZE_STATIC_LINK=OFF` to keep things dynamic.

The MATLAB / Octave MEX (`siamex.mex*`) is exercised by CI on
`linux-octave`, `linux-matlab`, and `windows-matlab` matrix legs; on
Linux the MATLAB MEX statically embeds libstdc++ (to escape MATLAB's
older bundled `libstdc++.so.6`) while the Octave MEX stays dynamic
(static-linking would conflict with Octave's already-loaded C++
runtime).

Locally tested: Linux x86_64. macOS / Windows are exercised by CI (see
`.github/workflows/ci.yml`); please open an issue if a host setup breaks.

## Performance

### MNN OpenCL, v0.4.0

One scan (256x256x128), one fold, end to end. "Before" is the development version just
before the last optimizations of v0.4.0:

| GPU | SIAM v0.3, before | SIAM v0.3 | SIAM v0.4, before | SIAM v0.4 |
|---|---|---|---|---|
| RTX 5090 | 3.1 s | **1.3 s** | 6.1 s | **4.3 s** |
| RTX 4090 | 2.9 s | **1.8 s** | 7.2 s | **5.1 s** |
| RTX 3090 | 4.4 s | **2.4 s** | 11.9 s | **7.5 s** |
| RTX 2080 SUPER | 7.7 s | **4.2 s** | 24.7 s | **15.5 s** |

All five SIAM v0.3 folds take 10.6 s on a TITAN V (30 s before). Windows (MSVC) builds
gain less: they do not have the graph optimization or the sum over folds on the GPU.

The sections below were measured with earlier versions, on another scan.

All measurements use the bundled `tests/sub-01_T1w.nii.gz` (160×192×192,
1.0/1.333/1.333 mm) running siamize's 5-fold ensemble with `models/fold_*_fp16.onnx`.

### CPU (TITAN V workstation, x86, 8 threads)

| Run | Time |
|---|---|
| C++ 5-fold ensemble (`siamize -c cpu`) | 634 s (10.5 min) |
| C++ single fold | 126 s |
| Python ORT 5-fold | 781 s (13 min) |
| Original `siam-pred` 5-fold CPU (per upstream README) | ~25 min |

#### CPU thread tuning on many-core hosts (Zen2 / EPYC / Threadripper)

ORT's CPU Execution Provider does **not** scale linearly past ~16
threads on this workload. Profiling on an AMD Threadripper 3990X
(Zen2, 64C/128T, single NUMA node) gives a clear shape:

| `-t` | Wall (s) | CPU% | Avg cores busy |
|---|---|---|---|
| 4 (no auto) | 300.2 | 331 % | 3.3 |
| 8 | 206.4 | 540 % | 5.4 |
| 12 | 171.6 | 694 % | 6.9 |
| **16** | **158.9** | 840 % | **8.4** ← optimum |
| 32 | 160.4 | 1098 % | 11.0 |
| 48 | 162.2 | 1372 % | 13.7 |
| 64 | 165.1 | 1632 % | 16.3 |
| 0 (=128) | 178.4 | 2674 % | 26.7 |

Zen2's 16-cores-per-CCD topology is the reason: `-t 16` keeps the
active hot set inside one CCD's 64 MB L3 and one memory controller.
At 32+ threads the active set spills across CCDs through the I/O
die, which costs roughly what the extra parallelism gains. At 128
the contention wins outright.

To match this, `siamize -t 0` (the default) now resolves to
`min(hardware_concurrency, 16)` rather than full
`hardware_concurrency`. On laptops / small workstations (≤16 cores)
this is a no-op; on big servers it stops siamize from oversubscribing
ORT's thread pool. Pass `-t N` explicitly to override.

#### Memory-arena trade-off

`siamize -c cpu` keeps ORT's CPU memory arena + memory-pattern
optimizer **on** by default. On the same Threadripper run this
buys 1.5× wall-time (273.6 → 178.3 s on `-t 0`) at the cost of
peak RSS growing from 12.4 GB → 28.3 GB for the 18-class network.
Profiling traced the off-arena path's slowdown to 75 M minor page
faults and a 43 % dTLB miss rate from per-op `mmap`/`munmap` churn.

If you'd rather trade speed for memory, pass `--no-arena` on the
CLI (or `engine_tuning.cpu_arena = false` from the MEX). The
`-v` header surfaces the choice (`--no-arena` is appended when
the arena is disabled).

### MNN GPU (fold 0, 192x192x128 patch)

Wall time of one fold (`-M 0`) on the bundled `sub-01_T1w.nii.gz`,
27 tiles, including preprocessing, weight load and output writing; all
three backends forced to `-P 192x192x128`. ORT uses the fp16 `.onnx`
weights, MNN the fp32 `.mnn` weights.

| GPU | MNN Vulkan fp32 | MNN Vulkan `--mnn-fp16` | MNN OpenCL fp32 | ORT CUDA EP (warm) |
|---|---|---|---|---|
| RTX 5090 (driver 580) | 13.2 s | 12.6 s | 10.7 s | 7.4 s |
| RTX 4090 (driver 535) | 15.2 s | 13.7 s | 13.5 s | 8.7 s |
| TITAN V (driver 580) | 29.6 s | 31.0 s | 26.9 s | n/a (pip cuDNN 9 has no sm_70 kernels) |

With `v3.5-vulkan-conv3d` (before the kernel optimizations in
`v3.5-gpu-opt`) the same runs took 14.6 / 13.2 / 13.6 s (RTX 5090),
15.8 / 14.4 / 28.7 s (RTX 4090) and 28.7 / 26.3 / 40.3 s (TITAN V). The
Vulkan Conv3D tiles were tuned on the RTX 5090; on the TITAN V they are
faster in fp32 (0.93 -> 0.87 s per tile) but slower with `--mnn-fp16`
(0.76 -> 0.90 s per tile), where the previous flat 1D work mapping suited
Volta better.

ORT times are warm runs: the first ORT run on a host took ~14 s, most likely
because the pip cuDNN JIT-compiles kernels into `~/.nv/ComputeCache`.
Per tile on the RTX 5090, ORT spends 114 ms in `run_tile` against ~190 ms
for MNN OpenCL and ~240 ms (fp32) / ~220 ms (fp16) for MNN Vulkan (GPU
compute + readback); cuDNN runs the fp16 convolutions on Tensor Cores,
while the MNN Conv3D kernels use plain fp32-accumulating FMA. A
`VK_KHR_cooperative_matrix` Conv3D would be the route to closing that gap.
MNN session setup also costs ~2.6 s vs ~0.7 s for ORT (540 MB fp32 `.mnn`; the fp16 `.mnn` and model prefetch have since cut this, see above).

The AMD Raphael iGPU (Mesa RADV) in the TITAN V host runs the Vulkan path
correctly (99.97 % argmax agreement with CPU on a random 128^3 input) but,
with 2 compute units, slower than the CPU. Output readback (340 MB per tile)
runs on the GPU's dedicated transfer queue when it has one: 24 ms on the
RTX 5090 (79 ms on the graphics/compute queue); the TITAN V (40 ms) and this
RTX 4090 host (70 ms) are PCIe-link-bound either way.

### NVIDIA GPU (siamize built with `-DSIAMIZE_GPU=cuda`)

| Run | GPU | Time | vs CPU C++ |
|---|---|---|---|
| Single fold | RTX 2080 Super (Turing sm_75, 8 GB) | 13.3 s (±0.04 s, n=3) | **9.5×** |
| 5-fold ensemble | RTX 2080 Super (Turing sm_75, 8 GB) | 58.5 s | **~11×** |
| Single fold | A100-PCIE-40GB (Ampere sm_80, 40 GB) | **9.8 s** | **~13×** |

Correctness: the Turing 5-fold output matches the Phase-1 PyTorch reference
at 99.7167% voxel agreement — identical to the CPU C++ result. Switching to
the CUDA Execution Provider does not introduce additional numerical drift on
top of fp16 ONNX + cubic-Hermite resampling.

GPU memory: the full 5-fold run fits on the 8 GB RTX 2080 Super with no OOM.
Estimated peak total ≈ 4–6 GB (model weights + held activations + cuDNN
workspace + output). For low-VRAM cards a `gpu_mem_limit` knob can be wired
in; in practice 8 GB has been sufficient.

## Engine choice / GPU portability

The C++ binary ships with two mutually-exclusive runtime backends,
picked at configure time via `-DSIAMIZE_BACKEND={ort,mnn}` (default
`ort`). The ORT backend itself supports four execution providers
selected by `-DSIAMIZE_GPU=<ep>` + `-c <ep>`. All paths below are
wired in and CI-tested for the ORT backend; the MNN backend is
covered by a separate smoke-test job.

| `-DSIAMIZE_BACKEND=` | `-DSIAMIZE_GPU=` | `-c` | Hardware | Status |
|---|---|---|---|---|
| `ort` (default) | `none` (default) | `cpu` | any CPU | always available |
| `ort` | `cuda` | `cuda` | NVIDIA via ORT CUDA EP | CI: Linux + Windows builds |
| `ort` | `tensorrt` | `tensorrt` | NVIDIA via ORT TensorRT EP (+ CUDA fallback) | opt-in build |
| `ort` | `coreml` | `coreml` | Apple Silicon CPU + Metal GPU + ANE via ORT CoreML EP | CI: macos-15 build |
| `mnn` | (n/a — picked at runtime) | `cpu` | any CPU | vendor-neutral path |
| `mnn` | | `opencl` | any OpenCL 1.2+ GPU (NVIDIA, AMD, Intel, Mali, Adreno) | shipped, see [MNN section](#mnn--opencl-backend-recommended-for-gpus) |
| `mnn` | | `vulkan` | any Vulkan 1.1 GPU (NVIDIA, AMD, Intel, Mali, Adreno) | `MNN_VULKAN=1 scripts/fetch_mnn.sh`, see [Vulkan](#vulkan) |
| `mnn` | | `metal` | Apple Metal GPU (if MNN was built with `MNN_METAL=ON`) | build-flag opt-in |

On a given host you build with the backend(s) you want; siamize's `-c
auto` then picks the best available one at run time (TRT > CUDA >
CoreML > CPU for ORT; OpenCL > CPU for MNN). MEX builds currently
only target the ORT backend (matching `cudamex` / `cudaoct` /
`coremlmex` / `coremloct` targets); MNN-MEX is a TODO.

ORT does also offer DirectML (any DX12 GPU on Windows), OpenVINO
(Intel CPU/GPU), and ROCm (AMD) EPs — siamize doesn't wire them up
today, but adding any of them is a CMake + `engine_ort.cpp`
probe-block change rather than a code-change. The CoreML wiring
(`engine_ort.cpp`'s `#ifdef SIAMIZE_HAS_COREML` block +
`CMakeLists.txt` GPU-backend switch) is the cleanest template if
you want to send a PR for one of these.

When to pick MNN over ORT:

- The host has no NVIDIA GPU and isn't Apple Silicon (i.e. ORT's
  GPU EPs don't help). ORT-CPU is fast but a single `libMNN.so` can
  still talk to AMD / Intel / Mali / Adreno GPUs.
- You want a smaller deployable artifact. `libMNN.so` is ~7 MB vs
  ~23 MB for `libonnxruntime.so` + per-EP runtime DLLs.
- You're packaging for an embedded ARM SBC where the OpenCL or
  Vulkan ICD is the only acceleration path available.

When to stay on ORT:

- NVIDIA GPU (CUDA / TensorRT EP) — MNN's OpenCL backend is real
  but slower than ORT-CUDA, because MNN decomposes Conv3D into 2D.
- Apple Silicon — ORT-CoreML routes through ANE; MNN-Metal would
  fall back to GPU only.
- MATLAB / Octave deployment — MEX is ORT-only today.

[TVM](https://tvm.apache.org/) is another candidate for a
vendor-neutral GPU path (Vulkan / OpenCL / SPIR-V) but has not
been wired up. Initial exploration of [ncnn](https://github.com/Tencent/ncnn)
found its Vulkan backend lacks 3D conv kernels for this model.

## Known precision gap (~0.3% vs Python)

The C++ pipeline uses cubic Catmull-Rom (3rd-order Hermite) for the forward
image resample. scipy/skimage use cubic B-spline (also 3rd-order, different
basis with a pre-filter step). The two give visually identical output but
differ at fp32-noise level on the network input, which propagates into
~0.27% boundary voxel disagreements after argmax. If sub-percent precision
matters, a scipy-compatible cubic B-spline resampler is the obvious next
upgrade (~150 lines of standard code).

## Citation

If you use `siamize` in your work, **please cite the original SIAM paper**:

> Valabregue, R., Khemir, I., Bardinet, E., Rousseau, F., Auzias, G., & Dorent, R. (2026).
> *SIAM: Head and Brain MRI Segmentation from Few High-Quality Templates via Synthetic Training.*
> arXiv:2605.02737. https://arxiv.org/abs/2605.02737

BibTeX:

```bibtex
@article{valabregue2026siam,
  title   = {SIAM: Head and Brain MRI Segmentation from Few High-Quality Templates via Synthetic Training},
  author  = {Valabregue, Romain and Khemir, Ikram and Bardinet, Eric and Rousseau, Francois and Auzias, Guillaume and Dorent, Reuben},
  year    = {2026},
  journal = {arXiv preprint arXiv:2605.02737},
  url     = {https://arxiv.org/abs/2605.02737}
}
```

### Optional: citing this port

If you are required to also cite the specific software port (e.g., a
journal that asks for the inference tool you used), you may additionally
reference `siamize`:

```bibtex
@software{siamize,
  title  = {siamize: native C++ port of SIAM full-head MRI/CT segmentation},
  author = {Fang, Qianqian},
  year   = {2026},
  url    = {https://github.com/NeuroJSON/siamize}
}
```

This is **secondary** — please always cite the SIAM paper above first.

## Credits

`siamize` is a port of [**SIAM**](https://github.com/romainVala/SIAM)
by Valabregue, Khemir, Bardinet, Rousseau, Auzias & Dorent (2026), and reuses
the published SIAM weights, converted to fp16. `--parcel dk` uses the DKatlas network of
[brainchop](https://github.com/neuroneural/brainchop).

### Bundled third-party code

- **[jdai](https://github.com/NeuroJSON/jdai)** by Qianqian Fang — the
  single header `src/jdai/jdai.hpp` (BSD-3-Clause; generated by jdai's
  `tools/amalgamate.py --codecs lz4,labelac`, compiled once in
  `src/jdai/jdai_impl.cpp`) reads and writes JSON and BJData, encodes and
  decodes the JData annotations (N-D arrays, compression, byte shuffle,
  chunks) and provides every codec: zlib and gzip (its own block-parallel
  deflate and inflate: one standard stream any reader inflates, its bytes
  independent of the thread count), lz4 / lz4hc, labelac / slabelac and
  base64 — for `.nii.gz`, the downloaded weights and the JNIfTI payloads.
  `src/jdai_opt.h` maps `--jdata` to its settings; `ZLIBMT_THREADS` and
  `ZLIBMT_LEVEL` still set the default thread count and level. It replaced
  nlohmann/json and mimamo's zlib / base64 (which had replaced zmat / miniz).
  The header carries Ryu (Apache-2.0 / Boost), fast_float (Apache-2.0 / MIT /
  Boost), DLPack (Apache-2.0) and LZ4 (BSD-2-Clause); their notices are at
  the top of the header.

### Standards implemented

- **[JNIfTI specification](https://neurojson.org/jnifti)** by Qianqian
  Fang — defines the JSON / BJData wrapping of NIfTI-1/2 metadata and
  voxel data used by siamize for `.jnii` / `.bnii` containers. JNIfTI
  is part of the [NeuroJSON project](https://neurojson.org); the
  underlying [JData](https://neurojson.org/jdata) annotated-array
  encoding (`_ArrayType_`, `_ArraySize_`, `_ArrayZipData_`, …) and
  [BJData](https://neurojson.org/bjdata) binary container are
  implemented by the bundled jdai library described above
  (`src/jnifti_io.cpp` builds the JNIfTI objects).

- **[JGIFTI specification](https://github.com/NeuroJSON/jgifti)** by
  Qianqian Fang — defines the JSON encoding of GIFTI surface and
  segmentation metadata, also part of the NeuroJSON project. siamize
  borrows JGIFTI's `LabelTable` schema (object form keyed by
  stringified integer label IDs, each entry holding `Label` +
  `RGBA`) to attach anatomical names + per-tissue colors to the
  `.jnii` / `.bnii` labelmap output at
  `NIFTIHeader._DataInfo_.LabelTable`, for SIAM v0.3's 18 classes,
  v0.4's 9 classes, or SPM12's 6 tissues when `--classes spm` is set.

### Test data

The bundled test image `tests/sub-01_T1w.nii.gz` is the `sub-01` anatomical
T1-weighted scan from [OpenNeuro ds000001 v1.0.0](https://openneuro.org/datasets/ds000001/versions/1.0.0),
redistributed here under its original **CC0** public-domain dedication.
See `tests/README.md` for details.
