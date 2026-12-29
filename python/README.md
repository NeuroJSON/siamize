# siamize for Python

SIAM full-head MRI/CT segmentation ([Valabregue et al., 2026](https://arxiv.org/abs/2605.02737))
in native C++. The networks run on any OpenCL GPU (NVIDIA, AMD, Intel, Apple) or on the CPU, through
[MNN](https://github.com/NeuroJSON/MNN). No PyTorch is needed. This is the pipeline of the
[siamize](https://github.com/NeuroJSON/siamize) command line program and its MATLAB/Octave MEX, so the
labels are the same. The input is a head MRI of any contrast, or a CT scan.

```
pip install siamize            # with numpy, jdata and bjdata
```

## Python

The interface is MATLAB/Octave's `siamize()`: the same arguments, options and outputs. Files are read
and written with [jdata](https://pypi.org/project/jdata/) (`.nii`, `.nii.gz`, `.jnii`, `.bnii`), and
the results are jnifti dicts, as `jdata.loadjd` returns.

```python
import siamize

nii = siamize.segment("t1.nii.gz")                # SIAM v0.3, fold 0: a jnifti dict
labels = nii["NIFTIData"]                         # uint8 (X, Y, Z), 18 classes
names = nii["NIFTIHeader"]["_DataInfo_"]["LabelTable"]      # {'1': {'Label': 'GM', 'Name': ..., 'RGBA': ...}, ...}
siamize.segment("t1.nii.gz", "seg.nii.gz", siam=0.4)        # SIAM v0.4 (1 mm -> 0.5 mm cascade), saved
siamize.segment("t1.bnii", "seg.bnii", range(5), siam=0.4, lowres=True)   # 5 folds of v0.4's 1 mm stage
tpm = siamize.segment("t1.nii.gz", tpm=True)["NIFTIData"]   # probabilities, float32 (X, Y, Z, C)
nii, dk = siamize.segment(vol, affine, parcel="dk")         # a numpy volume + its 4x4 affine; DK regions
```

`segment(input [, affine] [, outputfile] [, models] [, opts], **opts)`, as `siamize.m`:

- **`input`**: a `.nii`/`.nii.gz`/`.jnii`/`.bnii` file, a jnifti dict, a nii-style dict (`{'hdr', 'img'}`), a nibabel image, or a 3D numpy array (X, Y, Z).
- **`affine`** (after an array): the 4x4 (or 3x4) voxel-to-world matrix. The default is the input's own; for a bare array, 1 mm voxels with the world origin at the volume centre.
- **`outputfile`**: also write the result (`.nii`, `.nii.gz`, `.jnii`, `.bnii`); with `parcel='dk'`, also `<output>_dk.<ext>`.
- **`models`**: fold numbers 0-4 (also a string such as `'0,2,4'`) and/or weight files; several folds are averaged. The default is fold 0.
- **Returns** a jnifti dict. `NIFTIData` holds the labels, or the probabilities with `tpm=True`. `NIFTIHeader` is the input's header, set to the output's size, type and affine, with the label names and colors in `_DataInfo_.LabelTable`. With `parcel='dk'` it returns `(nii, dk)`, as MATLAB's `[nii, dk] = siamize(...)`.
- `affine`, `outputfile` and `models` can also be given by keyword. `siamize.save(nii, file)` writes a jnifti dict.

The options keep the MATLAB `siamize()` names (case-insensitive), as keywords or in a dict:

| option | meaning |
|---|---|
| `siam` | `0.3` (default) or `0.4` |
| `lowres` | v0.4: the 1 mm first stage only |
| `compute` | `'auto'` (default: OpenCL GPU, else CPU), `'opencl'`, `'cpu'`, `'vulkan'` |
| `gpu` | device index (0-based), `'P:D'` (OpenCL platform P, device D), or a mask such as `'0101'` to split the work over several GPUs (`workload` sets their shares) |
| `classes` | `'spm'`: merge to the 6 SPM tissues |
| `tpm`, `tpm_t` | probabilities instead of labels; the softmax temperature |
| `upsample` | return the inference grid (0.75 mm, or 0.5 mm with v0.4) instead of the input's |
| `parcel`, `parcel_merge` | `'dk'`: also return the Desikan-Killiany cortical parcellation (uint8, 1-68), or merge it into the labels (101-168) |
| `patch`, `step`, `spacing`, `threads`, `lowmem`, `mnn_fp16`, `verbose` | as the CLI's `-P`, `--step`, `-u`, `-t`, `--lowmem`, `--mnn-fp16`, `-v` |

The weights download on first use (about 100-200 MB per fold) into `~/.cache/siamize/models`. Set
`SIAMIZE_MODEL_DIR` to keep them elsewhere. The downloads need `curl` on the PATH.

## Command line

The package installs the `siamize` command line program (`python -m siamize` does the same):

```
siamize -i t1.nii.gz -o seg.nii.gz                    # SIAM v0.3, fold 0
siamize -i t1.nii.gz -o seg.nii.gz --siam 0.4 -M 0,1,2,3,4
siamize --help
```

It reads and writes NIfTI (.nii, .nii.gz) and JNIfTI (.jnii, .bnii).
