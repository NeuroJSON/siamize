# MNN int32→int64 patches for SIAM-class 3D models

This patch makes MNN's CPU backend correctly run nnUNet-style 3D
segmentation models (e.g. SIAM v0.3 with input shape `(1, 1, 256, 256,
192)`) that produce intermediate tensors larger than ~2 GB during the
Convolution3DTurn2D rewrite.

**Tested against MNN master `39be21c5` (post-3.5.0)** — applies cleanly,
no upstream changes since 3.5.0 touch these files.

## What's in the patch (`mnn-int64-fixes-for-siam.patch`)

12 files, +113/-67 lines. Each file fixes a distinct int32-overflow site
in MNN's CPU runtime that triggers on tensors larger than 2 GB:

| File | Bug class |
|---|---|
| `include/MNN/Tensor.hpp` | `elementSize()` returns `int` → truncates for tensors > ~537M fp32 elements. Promoted to `size_t`. |
| `source/shape/ShapeReshape.cpp` | `totalSizeInput * totalSizeOutput` accumulators were `int`. Promoted to `int64_t`. Reshape's `-1` dim now computes correctly. |
| `source/backend/cpu/CPURaster.cpp` | Pointer-offset arithmetic in `_blit`, `_zero`, and the lambdas in `executeFaster` / `onResize` used `int * int32 * int` for byte offsets. Cast each to `size_t`. |
| `source/backend/cpu/CPUTensorConvert.cpp` | `v * pack * bitLength * area` and `v * channel * bitLength * area` overflowed for batched NC4HW4 conversions. Cast to `size_t`. |
| `source/backend/cpu/CPULayerNorm.cpp` | `tId * mInnerSize * bytes` byte-offset overflowed when `mInnerSize ~ 12.5M` and tId ≥ 43. Cast to `size_t`. |
| `source/backend/cpu/CPUScale.cpp` | `depthStride * i * bytes` overflowed for depthStride ~ 100M, i ≥ 6. Hoisted to `size_t byteOffset`. |
| `source/backend/cpu/CPUDeconvolution.cpp` | `outputSize = batch*src_w*src_h*ocC4*pack*bytes` and multiple inner pointer offsets overflowed. Cast to `size_t`. |
| `source/backend/cpu/compute/DenseConvolutionTiledExecutor.cpp` | `hw4Stride` and `t_ic * hw4Stride` overflowed at icC4 ≥ 11 with iw\*ih\*batch = 12.5M. Promoted `hw4Stride` to `size_t`. |
| `source/backend/cpu/compute/ConvolutionPackWinograd.cpp` | `int sourceZStep`, `int dstZStep`, and `srcStartY` offsets overflowed for full-spatial decoder layers with batch=256 and full H\*W. Promoted to `size_t`. |
| `source/backend/cpu/x86_x64/avx/GemmCommon.cpp` | `int eReal = info[1]` (= iw\*ih\*batch) plus subsequent `x * unit * eReal` overflowed. Declared `int64_t eReal`. |
| `source/geometry/GeometryDet.cpp` | `auto` deduction broken by elementSize() return-type change. Fixed locally with explicit casts. |
| `source/geometry/GeometryGather.cpp` | Same `auto` deduction fix. |

## Effect on SIAM v0.3

Single-threaded CPU inference now produces correct logits at every input
shape. Synthetic-Gaussian input (the worst case — every voxel is a
boundary):

| Input shape | argmax agreement vs ORT |
|---|---|
| `(1, 1, 64, 64, 64)` | 91.5% |
| `(1, 1, 128, 128, 128)` | 91.9% |
| `(1, 1, 256, 256, 64)` | 92.6% |
| `(1, 1, 256, 256, 128)` | 93.5% |
| `(1, 1, 256, 256, 192)` (native) | **93.5%** |

The residual ~6% disagreement is fp16-precision noise cascading through
SIAM's 76 conv layers — the same noise floor seen at small scales,
*not* a correctness bug. ORT and MNN agree on logit ranges
(`[-52.9, 69.3]` vs `[-52.5, 71.6]`) and on the location of
classifications.

**End-to-end on a real T1 brain volume** (`tests/sub-01_T1w.nii.gz`,
full siamize sliding-window pipeline, single fold), MNN vs ORT:

- **Voxel-level argmax agreement: 99.67 %**
- **Mean foreground Dice: 0.992**
- Per-class Dice ranges from 0.972 (vascular) to 1.000 (anomalies)
- MNN-vs-PyTorch-reference Dice (0.928) is within 0.001 of
  ORT-vs-PyTorch-reference Dice (0.929) — MNN adds essentially no
  error beyond what ORT already adds.

The synthetic-Gaussian 93.5 % was a worst-case diagnostic; real brain
anatomy is dominated by easy interior voxels and only the <0.4 %
boundary fringe sees fp16 drift.

**OpenCL backend** (NVIDIA OpenCL ICD on A100, no additional patches
needed — the CPU patches in this directory are sufficient):

- Correctness: 93.5 % argmax / matches ORT logit range, GPU sm-util
  actually hits 100 % (no silent CPU fallback).
- Performance: 65 s warm wall vs ORT-CPU 27 s — *slower* than CPU on
  this many-core host. The Conv3D-to-Conv2D decomposition produces a
  3382-op graph whose OpenCL kernel-launch overhead dominates wall
  time. ORT CUDA on the same A100 is ~6× faster than MNN OpenCL.

Per-host verification reports are in `tools/mnn_probe/reports/`
(gitignored).

Before the patch, the same model produced `[-13.2, 30.0]` with only
26.7% argmax agreement — a scale-dependent collapse triggered by any
intermediate tensor crossing 2^31 bytes (~537M fp32 elements), which
happens routinely in 3D-segmentation decoder layers operating at native
resolution.

## How to apply

```bash
cd <your MNN checkout>
git apply /path/to/mnn-int64-fixes-for-siam.patch

# Rebuild Python bindings
cd pymnn/pip_package
rm -rf build/lib.linux-x86_64-*/  # force fresh link
python3 build_deps.py opencl
python3 setup.py --deps opencl install --user
```

## Known remaining issues

- **Multi-threaded CPU** (`numThread > 1`) still segfaults on SIAM-class
  workloads. The patch includes a defensive workaround in
  `CPURaster::onResize` that demotes any Raster op with a per-stride
  byte step > 16 MB to single-thread, but this does not fully eliminate
  the crash; the failing call stack is consistently
  `_blit → memmove` inside `CPURaster::onResize::lambda#4`, even with
  `mUseThreads` forcibly cleared. The root cause is therefore not in
  the lambda's per-thread offset arithmetic (extensively audited and
  patched) but somewhere else triggered by `numThread > 1` in the
  parent backend's setup. **Workaround: pass `numThread=1` or `2`** in
  `createSession`. Both values produce correct output and complete
  inference; `numThread=2` is also ~1.5× faster than `numThread=1`.

  Investigation summary of MT crash (for upstream MNN maintainers):
  - The crash reproduces on the minimal `dec_272` truncated SIAM
    (`/decoder/stages.5` Conv at full spatial 256×256×192).
  - `numThread=1, 2`: no crash, output correct.
  - `numThread=4, 8`: SIGSEGV in `_blit`'s inner `memcpy`, *even when*
    the workaround forces every Raster op in this op-chain to
    single-thread via `mUseThreads=false`. The lambda's captured
    `threadNum=1` was verified with instrumentation.
  - Audit-and-patch passes on every visible int32 byte-offset
    arithmetic site (CPURaster offsets, AVX pack `eReal`, Winograd
    zSteps, CPULayerNorm `tId * mInnerSize`, CPUScale `depthStride*i`,
    CPUDeconvolution `outputSize`, CPUTensorConvert offsets) did *not*
    eliminate the multi-thread failure.
  - The most likely remaining cause is in a path that isn't reached
    when `threadNumber == 1` from the start, but is reached when
    `threadNumber == 4` even after every per-op lambda capture is
    demoted — possibly thread-pool initialization, or a static state
    in a shared kernel.

- **OpenCL backend** not tested. Likely has similar int32 overflows
  given the systemic nature of the issue across MNN's CPU backend.

## Upstream filing recommendation

This patch bundle is the basis of the upstream issue draft in
`tools/mnn_probe/reports/mnn_issue_draft.md`. The single-line
`Tensor::elementSize()` fix is the most impactful change and would
benefit any model with > 2 GB intermediate tensors (3D segmentation,
high-resolution detection, video).

# Vulkan native Conv3D in the NeuroJSON/MNN fork

Branch `siam-vulkan-conv3d`, tag `v3.5-vulkan-conv3d`, six commits on top of
`v3.5-opencl-conv3d` (siamize's default `MNN_REF` is now `v3.5-gpu-opt`, below). Only the Vulkan
backend changes; build it with `MNN_VULKAN=1 scripts/fetch_mnn.sh`
(`-DMNN_VULKAN=ON -DMNN_VULKAN_IMAGE=OFF`).

| Commit | Change |
|---|---|
| `[Vulkan:Perf] allocate device memory from a DEVICE_LOCAL type` | `VulkanMemoryPool` took the first allowed memory type; on NVIDIA's driver that is a flag-less type on the system-RAM heap, so every tensor lived across PCIe (~40x slower end-to-end). |
| `[Vulkan:Bugfix] Scale / PRelu: cover every spatial dim of 5D tensors` | Plane size was `width() * height() * batch()`, which drops W for (N, C, D, H, W) -- wrong InstanceNorm affine in every block. |
| `[Vulkan:Bugfix] report device out-of-memory instead of crashing` | Failed `vkAllocateMemory` now propagates as `OUT_OF_MEMORY` from resize (it used to bind a null allocation and segfault in the driver); `VulkanRaster` temp sizes `int` -> `size_t` (3.2 GB concat at 256x256x192). |
| `[Vulkan:Feature] MNN_VULKAN_DEVICE selects the physical device` | `sharedContext` is read as a full `MNNVulkanContext`, so it cannot carry an index. |
| `[Vulkan:Feature] native Conv3D / ConvTranspose3D for the buffer backend` | `VulkanConvolution3D.cpp` + `glsl/conv3d.comp`: one shader for conv and gather-form transposed conv; kernel / stride / pad / NC4HW4-vs-NCHW layouts / tiling are specialization constants; `OC_TILE` x 4 channels x `W_TILE` interleaved voxels per invocation, fp32 accumulation; weights in device-local memory. `compiler/splice_shader.py` adds one shader to the generated tables without regenerating all 8 MB (rerun `python3 splice_shader.py conv3d.comp` after editing the shader). |
| `[Vulkan:Perf] fast host<->device copies: transfer queue, cached staging` | `HOST_CACHED` staging (CPU reads of write-combined memory ran at ~0.65 GB/s), threaded memcpy / fp16 conversion for copies >= 16 MB, copies on a dedicated transfer queue (RTX 5090: 5.7 GB/s on the graphics/compute queue vs 28.4 GB/s on the copy engines; readback 79 -> 24 ms per 340 MB tile), `CONCURRENT` buffer sharing across the two families, and an opt-in `VK_EXT_external_memory_host` path (`MNN_VULKAN_HOST_IMPORT=1`; per-copy page pinning makes it slower than staging on the GPUs tested). |

Every commit builds on its own. Validation (`tools/mnn_probe/layercheck.cpp`,
fold 0, random N(0,1) input, 128^3, fp32): all 529 op outputs within 2e-3
relative of MNN CPU, final argmax agreement 99.975 % on TITAN V and on the AMD
Raphael iGPU (RADV). End-to-end on `sub-01_T1w`: 99.9999 % voxel agreement
with MNN-OpenCL, 99.99 % with ORT-CUDA, bit-identical across TITAN V and
RTX 5090. `VK_LAYER_KHRONOS_validation` (errors, warnings, perf,
synchronization validation) reports nothing, with and without host import.

# GPU kernel optimizations (`v3.5-gpu-opt`)

Four more commits on `siam-vulkan-conv3d`, from profiling one SIAM v0.3 tile
(192x192x128) on an RTX 5090. `tools/mnn_probe/clbench.cpp` benchmarks OpenCL
Conv3D kernels on every SIAM layer shape and dumps their PTX.

| Commit | Change |
|---|---|
| `[OpenCL:Perf] Conv3D: FLOAT4-typed, register-blocked kernel (1.9x)` | The `conv_3d_buf` kernels read `FLOAT*` through `vload4`; NVIDIA's compiler can only assume 4-byte alignment and emits four 32-bit loads per vector (no `ld.global.v4` in the PTX), capping the inner loop at ~18 TFLOP/s. `conv_3d_buf_opt` types the buffers `FLOAT4` + `restrict` and register-blocks 4x2 / 2x2 / 1x1 output voxels per work-item by layer size (~43 TFLOP/s on the large layers). Conv3D 211 -> 111 ms per tile. `MNN_CONV3D_LEGACY=1` keeps the old kernels. |
| `[OpenCL:Perf] LayerNorm: split few very long rows across work-groups` | One work-group per row meant 32 work-groups for InstanceNorm at full resolution. Rows >= 64k values now run as per-chunk statistics, a per-row Chan merge and a parallel normalize: 16.4 -> 7.5 ms per tile. `MNN_LAYERNORM_NOSPLIT=1` keeps the old kernel. |
| `[Vulkan:Perf] Conv3D: 3D work-groups spanning OC blocks, H tile` | The flat 1D launch shared one output-channel block per work-group, so each input voxel was re-fetched per block. 3D launch with host-chosen group shape (groups span 8 OC blocks) and an H tile: 0.272 -> 0.230 s per tile (fp32). Slower on a TITAN V with fp16 (0.76 -> 0.90 s), where the flat mapping suited Volta better. |
| `[Vulkan:Perf] LayerNorm: split few very long rows across work-groups` | Same split for `norm_opt` (one 64-invocation group per row): `glsl/norm_split.comp`, three dispatches with buffer barriers. 0.231 -> 0.218 s per tile. |

Every commit builds on its own. All 529 op outputs stay within 2e-3 of the CPU
backend on both GPU backends; end-to-end on `sub-01_T1w` the labels match the
previous kernels on 99.9999 % (fp32) of voxels. One fold on the RTX 5090:
OpenCL 13.6 -> 10.7 s, Vulkan 14.6 -> 13.2 s (fp32) / 13.2 -> 12.6 s (fp16).

# OpenCL context per device (`v3.5-gpu-opt2`)

One commit on `siam-vulkan-conv3d` (`7431aef`), for siamize's multi-GPU `-G 0101`.

| Commit | Change |
|---|---|
| `[OpenCL:Bugfix] reuse the global cl::Context only on its own device` | `OpenCLRuntime` reused one process-wide `cl::Context` for every runtime, whatever device `MNNDeviceContext` chose; a context holds only the device it was made for, so a runtime on another GPU made its command queue on the wrong context: `CL_INVALID_DEVICE` (-33), and the session silently ran on the CPU (`-G 2`: 565 s instead of ~15 s on two TITAN Vs). `getGlobalContext` now returns the shared context only for its own device (under the mutex the setter already used); otherwise a new context is made. One-GPU runs are unchanged. |

Two TITAN Vs, kwong scan, `-P 192x192x128`, 12 tiles: `-G 2` 15.7 s on the GPU, labels identical to
`-G 1`; `-G 11` 7.5 s (`-G 1`: 10.2 s), labels identical.

# Tensor-core Conv3D (`v3.5-gpu-opt3`)

One commit on `siam-vulkan-conv3d` (`9e67691`).

| Commit | Change |
|---|---|
| `[OpenCL:Perf] Conv3D on NVIDIA tensor cores via inline PTX (2-12x per layer)` | NVIDIA's OpenCL compiler (NVVM) passes `asm()` PTX to ptxas, so tensor-core instructions work from OpenCL C without `cl_khr_fp16`. New `conv_3d_tc_buf.cl`: implicit-GEMM Conv3D, fp16 operands (input rounded in local memory, weights pre-packed) with fp32 accumulation, double-buffered tiles; wmma m16n16k16 on sm_70, `ldmatrix` + `mma.sync` m16n8k8 on sm_75 and m16n8k16 on sm_80+. `OpenCLRuntime::getNvComputeCapability()` selects it (sm_70+, fp32, Cin and Cout multiples of 32; fp32 kernels otherwise or if the build fails; `MNN_CONV3D_TC=0` disables). Weight packing multithreaded. `opencl_codegen.py` escapes `"` for the asm strings. |

Per layer vs the fp32 `conv_3d_buf_opt`: 2.2-12.9x on a TITAN V (up to 35 TFLOP/s), up to 6.5x on an
RTX 5090 (158 TFLOP/s on 128-channel 48x48x32). The three MMA paths are within ~10 % of each other: the
input gather, not the MMA rate, is the limit. One fold on kwong, end to end: TITAN V 10.1 -> 6.5 s,
2080 SUPER 26.4 -> 14.3 s, RTX 4090 12.0 -> 9.1 s, RTX 5090 11.4 -> 9.0 s; 88-142 of 8.4M voxels change
label, per-label Dice >= 0.9998.

# fp16 Conv3D weights (`v3.5-gpu-opt4`)

| Change | Detail |
|---|---|
| schema | `Convolution3D` gains `quanParameter:IDSTQuan` (appended, so older files load unchanged); type 3 = fp16 bit patterns in `buffer`, used when `weight` is empty. `schema/current/CaffeOp_generated.h` regenerated with the bundled flatc (which reproduces the old headers byte for byte). |
| readers | `source/core/Conv3DWeight.hpp`: `conv3dWeight()` returns fp32 weights from either storage (fp16 expanded once, multithreaded); OpenCL `Conv3DBufExecution` / `Deconv3DBufExecution`, CPU `CPUConvolution3D` / `CPUDeconvolution3D`, `VulkanConvolution3D` and `GeometryConv3D` all read through it. The tensor-core Conv3D packs the stored fp16 bits directly. |
| converter | `MNNConvert --fp16` (`SaveHalfFloat.cpp`) also stores Conv3D / ConvTranspose3D weights in fp16. |
| tool | `tools/cpp/conv3dToFp16 in.mnn out.mnn`: re-store an existing model's 3D-convolution weights in fp16, reporting how many values the rounding changed. |

SIAM folds 0-4: 566 -> 283 MB each, 0 of 141M weights changed (the `.mnn` came from the fp16 ONNX);
gzipped 120-134 -> 93-104 MB. Labels identical to the fp32 files on OpenCL (TITAN V, RTX 5090) and the CPU
backend. RTX 5090 end to end 4.5 -> 3.6 s (session setup 1.40 -> 0.66 s).

# Native InstanceNorm and the SIAM v0.4 cascade (`v3.5-gpu-opt5`, siamize's default `MNN_REF`)

Two commits on top of the fork's `pz-fast-weight-pack` branch (branch `siam-v04`, tag `v3.5-gpu-opt5`).

| Change | Detail |
|---|---|
| converter | `MNN_INSTANCENORM_NATIVE=1`: ONNX `InstanceNormalization` becomes one `InstanceNorm` op (one input, statistics computed at run time; gamma / beta in its `BatchNorm` parameter) on the NC4HW4 layout, instead of Reshape -> LayerNorm -> Reshape -> Scale. The two reshapes were layout copies (Raster) to NCHW and back around every normalization: 62 % of the non-convolution GPU time of SIAM. A ReLU / LeakyReLU that is the norm's only consumer is folded in (`BatchNorm.Adata = {slope}`, new `FuseInstanceNormReLU` merge). |
| CPU | `CPUInstanceNorm`: the one-input form (two-pass mean / variance in double, fused slope); always built (was `MNN_SUPPORT_DEPRECATED_OP` only). |
| OpenCL | `InstanceNormBufExecution` + `instancenorm_buf.cl`: per-channel-block chunk statistics (Welford merge), then one fused normalize-scale-shift(-LeakyReLU) pass, NC4HW4 in and out. |
| Conv3D (tensor cores) | Cin not a multiple of 32 (>= 8) zero-padded (`TC_PAD_CIN`, compiled only for those layers: the guard slows the others 2x); an NCHW-input variant (`TC_NCHW_IN`) for a network's first convolution, which reads the planar input in place. The v0.4 cascade's 9-channel stem: 12.2 -> 3.1 ms per 192^3 tile on an RTX 5090. |

Not done: Vulkan has no native InstanceNorm yet, so a model converted with
`MNN_INSTANCENORM_NATIVE=1` runs those ops on the CPU backend under `-c vulkan`;
convert without it for Vulkan.

SIAM v0.4 cascade, fold 0, kwong, RTX 5090 (MNN OpenCL, fp16 weights), warm runs:

| Step | Time |
|---|---|
| first working port | 10.7 s |
| parallel one-hot gather, second-stage model parsed ahead (siamize) | 10.5 s |
| native InstanceNorm | 8.7 s |
| tensor cores for the 9-channel NCHW stem | 8.4 s |
| fused LeakyReLU | 8.2 s |
| one-hot cascade input expanded on the GPU (siamize) | 7.5 s |
| engines built ahead in the background (siamize) | 6.3 s |
| no copy of unpadded volumes, parallel coverage (siamize) | 6.0 s |

Labels: identical at every step except the tensor-core stem (1 voxel of 8.4M).
SIAM v0.3 reconverted with the native InstanceNorm: 3.0 -> 2.6 s (71 of 8.4M
voxels change).

# Load-time graph optimization and shared-halo Conv3D (`mnn-v3.5-gpu-opt6.patch`, on top of `v3.5-gpu-opt5`)

Not a tag of the fork yet, and not siamize's default `MNN_REF`. To build with it:

```bash
git clone -b v3.5-gpu-opt5 https://github.com/NeuroJSON/MNN MNN-opt6 && cd MNN-opt6
git apply <siamize>/tools/mnn_probe/patches/mnn-v3.5-gpu-opt6.patch
```

then build it as `scripts/fetch_mnn.sh` does (or push it as a branch / tag and set `MNN_REF`), stage its library and
`include/` under `third_party/mnn`, and point `-DSIAMIZE_MNN_SRC` at the tree (CMake stops if the staged
library is an older one). siamize sees `MNN_SIAM_GRAPH_OPS` in `MNNDefine.h` and compiles
`src/mnn_graph.cpp` in; with an older MNN it builds and runs as before.

| Change | Detail |
|---|---|
| siamize `src/mnn_graph.cpp` | Rewrites the graph in memory (~1 ms) when an OpenCL engine loads a `.mnn`; no reconversion. v0.3's seven-op normalizations become the native InstanceNorm; Add + LeakyReLU of the residual blocks fold into it as a second input; ConvTranspose3D stays on NC4HW4; the decoder's Concat becomes a second input of the Conv3D behind it; the logits stay NC4HW4. v0.3: 743 -> 165 ops, v0.4: 210 -> 137. |
| Conv3D | `conv_3d_tc_halo_buf.cl`: one gather of the input tile plus halo per 32 channels instead of one per kernel position, no barrier between positions, weights read from global memory into the fragments; a padded-slab form for layers of a few hundred voxels, where any 16 consecutive padded positions are a fragment (0.41 -> 0.14 ms each, 22 per tile). On by default for sm_70 and sm_80+. |
| Conv3D | Two inputs concatenated along the channels; dense packing of K for few-channel NCHW inputs (`TC_FLAT_CIN`: the first layer, 9.3 -> 1.25 ms); no fp32 copy of the weights when the tensor-core kernels are used. |
| ConvTranspose3D | kernel == stride on the tensor cores (`TC_DECONV_OC4`): 24.5 -> 3.8 ms per tile. |
| InstanceNorm | input read once for the statistics, chunks merged in parallel, optional residual input (OpenCL, CPU). |
| OpenCL runtime | the live context is remembered per device, not only the last one. siamize sums all folds in one device accumulator (`Engine::gpu_accum_detach` / `gpu_accum_adopt`), which needs the folds' engines on one context; labels are computed on the GPU after the last fold. Labels unchanged. |
| Session setup | weights packed in memory order by up to 16 threads (~200 -> 16-60 ms on TITAN V's host); `Interpreter::createFromOwnedBuffer` takes the model without copying it. siamize reads the file with several threads into huge pages (model load ~165 -> 16 ms) and starts OpenCL meanwhile. Labels unchanged. |
| Pooling3D | native average pooling for kernel == stride (`pool3d_buf.cl`) instead of layout copies and 2D poolings. |

TITAN V, kwong, fold 0, warm runs (kernel time per 192x192x128 tile: 325 -> 132 ms):

| | `v3.5-gpu-opt5` | with the patch | peak VRAM |
|---|---|---|---|
| v0.3 | 5.0 s | 2.4 s | 6.2 -> 4.0 GB |
| v0.3, `-P 256x256x192` | out of memory | 2.3 s | 7.4 GB |
| v0.4 `--lowres` | 2.3 s | 1.5 s | |
| v0.4 cascade | 16.9 s | 10.0 s | 8.0 -> 5.8 GB |

Labels, of 8.4M voxels: with `MNN_CONV3D_TC=0` (fp32) the rewritten graph changes none. With tensor cores
224 differ from `v3.5-gpu-opt5` (v0.4 `--lowres` 249, cascade 302); against the fp32 result, 249 differ where
`v3.5-gpu-opt5` had 139: the first convolution and the transposed ones now round their input to fp16 too.

Other GPUs, same scan, warm runs; GPU time per tile (default patch: 256x256x192, on the 8 GB card 192x192x128)
and total time. "halo" is `MNN_CONV3D_HALO=1`; its labels are identical to `MNN_CONV3D_HALO=0` everywhere:

| | v0.3: opt5 | no halo | halo | total | v0.4 cascade: opt5 | no halo | halo |
|---|---|---|---|---|---|---|---|
| RTX 5090 (sm_120) | 267 ms | 129 ms | 118 ms | 3.1 -> 2.0 s | 6.1 s | 4.6 s | 4.3 s |
| RTX 4090 (sm_89) | 374 ms | 183 ms | 163 ms | 2.9 -> 1.8 s | 7.2 s | 5.5 s | 5.1 s |
| RTX 3090 (sm_86) | 592 ms | 294 ms | 243 ms | 4.4 -> 2.4 s | 11.9 s | 8.5 s | 7.5 s |
| RTX 2080 SUPER (sm_75) | 463 ms | 211 ms | 208 ms | 7.7 -> 4.2 s | 24.7 s | 15.5 s | 15.9 s |

197-321 voxels differ from `v3.5-gpu-opt5`, as on TITAN V.
