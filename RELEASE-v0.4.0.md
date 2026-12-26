# siamize v0.4.0

*native C++ port of SIAM v0.3 and v0.4 brain/head MRI segmentation*

* **Copyright**: (C) Qianqian Fang (2026) \<q.fang at neu.edu>
* **License**: Apache License, Version 2.0
* **GitHub**: https://github.com/NeuroJSON/siamize
* **Upstream**: [SIAM](https://github.com/romainVala/SIAM) by Valabregue, Khemir, Bardinet, Rousseau, Auzias & Dorent (2026), [arXiv:2605.02737](https://arxiv.org/abs/2605.02737)

---

This release adds the **SIAM v0.4** model, a **Python module**, **cortical
parcellation** and **multi-GPU** runs, and is much faster on GPUs. siamize 0.4.0
runs both models: SIAM v0.3 (18 classes) is still the default, and `--siam 0.4`
selects SIAM v0.4 (9 classes).

## Changes that may affect your scripts

- **`-C spm` label values changed.** They are now 0 Air, 1 GM, 2 WM, 3 CSF,
  4 Bone, 5 Soft tissue. GM used to be 0, which viewers show as background. The
  channel order of `--tpm` with `-C spm` is unchanged.
- **`--tpm` files are now 16-bit integers with a scale factor**, about 15 times
  smaller. Readers that apply the NIfTI `scl_slope` see probabilities as before
  (largest error 7.7e-6). `--tpm-bits 32` writes float32 as v0.2.0 did.
- **The MNN / OpenCL build uses new weight files**, `fold_<N>_fp16.mnn`: half the
  size, same values. They are downloaded on first use and need the new MNN fork
  (below).

## New

- **SIAM v0.4** (`--siam 0.4`): a 1 mm stage followed by a 0.5 mm stage, for GM,
  thalamus, deep nuclei, WM, cerebellum, CSF, skull and head. `--lowres` runs the
  1 mm stage only. Fold 0 agrees with the nnU-Net reference on 99.69 % of voxels
  of the test scan, five folds on 99.76 %.
- **Python module**: `siamize.segment()`, with the inputs and options of the
  MATLAB function, on the MNN / OpenCL backend. It also installs the `siamize`
  command.
- **Desikan-Killiany cortical parcellation** (`--parcel dk`): brainchop's DKatlas
  network, 68 regions, on the GPU or CPU. `--parcel-merge` writes the regions into
  the label map as 100 + index.
- **Several GPUs at once** (`-G 0101`), with `-W` to set each one's share.
- **`--step`** sets the overlap of the sliding window.
- **Smaller JNIfTI label maps** (labelac codec), and `--jdata` to choose the codec.
- **Label names and colors** are now stored in NIfTI label maps too.
- **Vulkan**: a native Conv3D path (opt-in, `MNN_VULKAN=1` when building MNN).

## Faster

One scan (256x256x128), MNN / OpenCL, compared with the development version just
before this release's last optimizations:

| GPU | SIAM v0.3, one fold | SIAM v0.4, one fold |
|---|---|---|
| RTX 5090 | 3.1 -> **1.3 s** | 6.1 -> **4.3 s** |
| RTX 4090 | 2.9 -> **1.8 s** | 7.2 -> **5.1 s** |
| RTX 3090 | 4.4 -> **2.4 s** | 11.9 -> **7.5 s** |
| RTX 2080 SUPER | 7.7 -> **4.2 s** | 24.7 -> **15.5 s** |

The RTX 4090, 3090 and 2080 SUPER were timed before the last two items below.
All five SIAM v0.3 folds on a TITAN V: 30 -> **10.6 s**.

- Conv3D on NVIDIA tensor cores (Volta and newer).
- The network's graph is optimized in memory when it is loaded.
- Post-processing, and the sum over folds, stay on the GPU.
- Faster start: the model is read in parallel while OpenCL starts.

These last optimizations change 126-321 of 8.4 million voxels in the label map.

## Fixed

- A hang when the same fold was listed twice (`-M 0,0`) on GPUs with 20 GB or more free.
- A crash when no OpenCL device is usable; siamize now runs on the CPU.
- A second OpenCL GPU (`-G 2`) could silently fall back to the CPU.
- The axis map of JNIfTI input.
- A clear message when a patch does not fit in memory.

## Known limitations

- **Windows (MSVC) OpenCL builds** do not have the graph optimization or the
  on-GPU sum, so they gain less speed.
- **Windows and macOS OpenCL builds** are compiled and started by the CI, but it
  does not segment a scan with them.
- **ONNX Runtime CUDA** does not run on TITAN V (Volta); use the OpenCL build there.

## Building

`scripts/fetch_mnn.sh` now builds NeuroJSON/MNN `v3.5-gpu-opt6`. If you have an
older one in `third_party/mnn`, run the script again before building siamize.

## Citation

If you use this in your work, please cite the upstream SIAM paper
([arXiv:2605.02737](https://arxiv.org/abs/2605.02737)).

**Acknowledgement:** This project uses resources and data formats developed as
part of the [NeuroJSON project](https://neurojson.org), supported by US National
Institute of Health (NIH) grant
[U24-NS124027](https://reporter.nih.gov/project-details/10308329).
