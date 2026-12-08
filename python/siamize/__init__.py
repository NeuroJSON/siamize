"""siamize: SIAM head and brain MRI segmentation, native C++ on MNN (OpenCL GPU / CPU)

A Python port of siamize's pipeline (the same code as its command line program
and MATLAB/Octave MEX): reorient, crop, z-score and resample the volume, run
the SIAM nnU-Net folds over a sliding window on the GPU through OpenCL (or the
CPU), and return the tissue labels or probabilities on the input grid.

    import siamize
    nii = siamize.segment('t1.nii.gz')               # SIAM v0.3, fold 0, 18 classes, a jnifti dict
    labels = nii['NIFTIData']                        # uint8 (X, Y, Z); names: NIFTIHeader._DataInfo_.LabelTable
    siamize.segment('t1.nii.gz', 'seg.nii.gz', siam=0.4)    # SIAM v0.4 (1 mm -> 0.5 mm cascade), saved
    tpm = siamize.segment('t1.bnii', range(5), tpm=True)    # 5-fold mean probabilities (X, Y, Z, C)
    nii, dk = siamize.segment(volume, affine, parcel='dk')  # a numpy volume + its affine; DK regions

The interface is MATLAB/Octave's siamize(): files are read and written with
jdata (.nii, .nii.gz, .jnii, .bnii) and results are jnifti dicts.

The weights download on first use into ~/.cache/siamize/models (or
$SIAMIZE_MODEL_DIR). The `siamize` command (installed with the package) is the
full command line program: `siamize -i t1.nii.gz -o seg.nii.gz --siam 0.4`.

Reference: R. Valabregue et al., "SIAM: Head and Brain MRI Segmentation from Few
High-Quality Templates via Synthetic Training," arXiv:2605.02737 (2026).
"""

import json
import os
import re
import sys
import warnings

import jdata as jd
import numpy as np

from . import _siamize
from ._siamize import backend, fold_name

__version__ = _siamize.__version__
__all__ = ["segment", "save", "backend", "fold_name", "main", "__version__"]


def _models(models):
    """fold numbers (int / digit str) to this backend's weight names; paths as given"""
    if models is None:
        return []
    if isinstance(models, str) and "," in models:          # '0,2,4', as in siamize.m
        models = [m.strip() for m in models.split(",") if m.strip()]
    if isinstance(models, (int, np.integer, str, os.PathLike)):
        models = [models]
    out = []
    for m in models:
        if isinstance(m, str):
            m = m.strip()
        if isinstance(m, (int, np.integer)) or (isinstance(m, str) and m.isdigit()):
            out.append(fold_name(int(m)))
        else:
            out.append(os.fspath(m))
    return out


_IMAGE_EXT = re.compile(r"\.(nii(\.gz)?|jnii|bnii)$", re.IGNORECASE)


def _is_affine(x):
    a = np.asarray(x) if isinstance(x, (np.ndarray, list, tuple)) else None
    return a is not None and a.dtype.kind in "fiu" and a.shape in ((3, 4), (4, 4))


def _parse_inputs(inp, args, affine, outputfile, models):
    """siamize.m's siamize_parse_inputs_: (img, affine, src jnifti or None, outputfile, models, opts)"""
    src = None
    args = list(args)
    if isinstance(inp, (str, os.PathLike)):          # .nii / .nii.gz / .jnii / .bnii
        inp = jd.loadjd(os.fspath(inp))
        if not isinstance(inp, dict) or "NIFTIData" not in inp:
            raise ValueError("jdata.loadjd did not return a jnifti (no NIFTIData)")
    if isinstance(inp, dict) and "NIFTIData" in inp:   # a jnifti
        src = inp
        img = inp["NIFTIData"]
        hdr = inp.get("NIFTIHeader") or {}
        if affine is None and hdr.get("Affine") is not None:
            affine = hdr["Affine"]
    elif isinstance(inp, dict) and "img" in inp and "hdr" in inp:   # a nii-style dict (loadnifti(f, 'nii'))
        src = jd.niiheader2jnii(inp)
        img = src["NIFTIData"] = inp["img"]
        if affine is None:
            affine = src["NIFTIHeader"]["Affine"]
    elif hasattr(inp, "dataobj") and hasattr(inp, "affine"):         # a nibabel image
        img = np.asanyarray(inp.dataobj)
        if affine is None:
            affine = inp.affine
    else:                                            # an array, optionally followed by its affine
        img = inp
        if affine is None and args and _is_affine(args[0]):
            affine = args.pop(0)
    if outputfile is None and args and isinstance(args[0], (str, os.PathLike)) \
            and _IMAGE_EXT.search(os.fspath(args[0])):
        outputfile = os.fspath(args.pop(0))
    if models is None and args and not isinstance(args[0], dict):
        models = args.pop(0)
    opts = {}
    for a in args:                                   # option dicts, as siamize.m's opts structs
        if not isinstance(a, dict):
            raise TypeError("unexpected positional argument %r" % (a,))
        opts.update(a)
    return img, affine, src, outputfile, models, opts


def _jnifti(src, data, affine, label_table, upsampled):
    """the output jnifti: the input's header (else a new one) describing data"""
    if src is not None and isinstance(src.get("NIFTIHeader"), dict):
        nii = {k: v for k, v in src.items() if k not in ("NIFTIData", "NIFTIExtension")}
        hdr = dict(src["NIFTIHeader"])
    else:
        nii = jd.niiheader2jnii(jd.nifticreate(data))
        hdr = nii["NIFTIHeader"]
        upsampled = True                             # set VoxelSize from the affine
    hdr["Dim"] = np.array(data.shape)
    hdr["DataType"] = {"float32": "single", "float64": "double"}.get(data.dtype.name, data.dtype.name)
    hdr["BitDepth"] = data.dtype.itemsize * 8
    hdr["ScaleSlope"], hdr["ScaleOffset"] = 1.0, 0.0
    hdr["MaxIntensity"], hdr["MinIntensity"] = 0.0, 0.0
    # the input's NIfTI extensions are not carried over: no extension, data after the header
    hdr["NIIExtender"] = [0, 0, 0, 0]
    hdr["NIIByteOffset"] = 544.0 if int(np.ravel(hdr.get("NIIHeaderSize", 348))[0]) == 540 else 352.0
    hdr["Affine"] = np.asarray(affine, dtype=np.float64)[:3, :4].copy()
    # a header without NIfTI's magic or an sform code (e.g. from an Analyze-style
    # .bnii) would make a .nii nobody reads, or one whose affine is ignored
    if not str(hdr.get("NIIFormat") or "").startswith(("n+", "ni")):
        hdr["NIIFormat"] = "n+2" if hdr["NIIByteOffset"] == 544.0 else "n+1"
    sform = hdr.get("SForm")
    if sform is None or str(np.ravel(sform)[0] if np.size(sform) else "") in ("", "0"):
        hdr["SForm"] = 1                             # scanner_anat: the affine is the sform
    if upsampled:
        vs = np.sqrt((hdr["Affine"][:, :3] ** 2).sum(axis=0))
        old = np.ravel(hdr.get("VoxelSize", vs)).astype(np.float64)
        hdr["VoxelSize"] = np.concatenate([vs, old[3:]]) if old.size > 3 else vs
    info = dict(hdr.get("_DataInfo_") or {})
    if label_table:
        info["LabelTable"] = json.loads(label_table)["LabelTable"]
    else:
        info.pop("LabelTable", None)
    if info:
        hdr["_DataInfo_"] = info
    else:
        hdr.pop("_DataInfo_", None)
    nii["NIFTIHeader"] = hdr
    nii["NIFTIData"] = data
    return nii


def save(nii, outputfile):
    """write a jnifti dict by the file's extension: .nii/.nii.gz (jdata.jnii2nii) or .jnii/.bnii"""
    path = os.fspath(outputfile)
    low = path.lower()
    if low.endswith((".nii", ".nii.gz")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = jd.jnii2nii(nii)
        # jdata 0.9.7's jnii2nii writes VoxelSize one element short and puts its
        # length in pixdim[0] (qfac): set both from the jnifti header
        hdr, h = raw["hdr"], nii["NIFTIHeader"]
        nd = int(hdr["dim"][0])
        vs = np.ravel(h.get("VoxelSize", [])).astype(np.float64)[:nd]
        hdr["pixdim"][1:1 + vs.size] = vs
        q = float(np.ravel(h.get("NIIQfac_", 1.0))[0])
        hdr["pixdim"][0] = q if q in (-1.0, 1.0) else 1.0
        jd.savenifti(raw["img"], path, hdr)
    elif low.endswith((".jnii", ".bnii")):
        jd.savejnifti(nii, path)
    else:
        raise ValueError("unsupported output extension: %s (expected .nii / .nii.gz / .jnii / .bnii)"
                         % path)


def segment(input, *args, affine=None, outputfile=None, models=None, **opts):
    """Segment a head MRI volume with SIAM, as MATLAB/Octave's siamize()

        nii = segment(input [, outputfile] [, models] [, opts], **opts)
        nii = segment(img, affine [, outputfile] [, models] [, opts], **opts)
        nii, dk = segment(..., parcel='dk')

    Parameters
    ----------
    input : str | os.PathLike | dict | numpy.ndarray | nibabel image
        a .nii / .nii.gz / .jnii / .bnii file (read with jdata.loadjd), a
        jnifti dict ({'NIFTIHeader': {..., 'Affine': ...}, 'NIFTIData': ...}),
        a nii-style dict ({'hdr', 'img'}, from jdata.loadnifti(f, 'nii')), a 3D
        array (X, Y, Z) of any real dtype, or a nibabel image
    affine : array_like, optional
        (positional after an array) the 3x4 or 4x4 voxel-to-world (RAS mm)
        matrix; default: the input's own, else, as siamize.m, 1 mm voxels with
        the identity rotation and the world origin at the volume centre
    outputfile : str, optional
        also write the result: .nii / .nii.gz / .jnii / .bnii; with parcel='dk'
        also the DK map, as <output>_dk.<ext>
    models : int | str | iterable, optional
        fold numbers (0-4, or a string '0,2,4') and/or weight file paths; the
        logits of several are averaged. Default: fold 0. With siam=0.4, the
        numbers are the 0.5 mm cascade stage's folds and the matching 1 mm
        first-stage folds run first.
    opts : dict, optional; **opts
        the options of MATLAB's siamize(), by the same names (case-insensitive):
        siam (0.3 | 0.4), lowres (v0.4: the 1 mm stage only), models_lowres,
        compute ('auto' | 'opencl' | 'cpu' | 'vulkan'), gpu (0-based index,
        'P:D', or a mask '0101' for several GPUs), workload, thread(s), classes
        (a number, or 'spm' for the 6 SPM tissues), tpm (probabilities),
        tpm_t, patch (Z, Y, X), patch1, spacing, step, upsample (return the
        inference grid), parcel ('dk'), parcel_merge, parcel_weights, lowmem,
        arena, mnn_fp16, mnn_buffer, gpu_platform, gpu_mem_limit, verbose

    Returns
    -------
    nii : dict
        a jnifti: 'NIFTIData', uint8 labels (X, Y, Z) on the input grid, or
        float32 probabilities (X, Y, Z, C) with tpm=True (on the inference grid
        with upsample=True); 'NIFTIHeader', the input's header (else a new one)
        with the output's Dim, DataType and Affine, and the label names and
        colors at NIFTIHeader['_DataInfo_']['LabelTable']
    dk : dict
        with parcel='dk' (not parcel_merge): the Desikan-Killiany cortical
        parcellation, a jnifti like nii (uint8, DK index 1-68, 0 elsewhere)
    """
    img, affine, src, outputfile, models, popts = _parse_inputs(input, args, affine, outputfile, models)
    popts.update(opts)
    opts = {str(k).lower(): v for k, v in popts.items()}      # case-insensitive, as siamize.m
    img = np.asarray(img)
    if img.ndim == 4 and img.shape[3] == 1:
        img = img[..., 0]
    if img.ndim != 3:
        raise ValueError("img must be a 3D volume, got shape %s" % (img.shape,))
    if img.dtype == np.bool_:
        img = img.astype(np.uint8)
    elif img.dtype.kind not in "fiu" or img.dtype.itemsize > 8 or (
            img.dtype.kind in "iu" and img.dtype.itemsize == 8):
        img = img.astype(np.float32)
    elif img.dtype == np.float16:
        img = img.astype(np.float32)
    img = np.asfortranarray(img)
    if affine is None:
        # as siamize.m: identity rotation, 1 mm voxels, world origin at the volume
        # centre (the labels do not depend on the translation)
        affine = np.eye(4)
        affine[:3, 3] = -(np.array(img.shape, dtype=np.float64) - 1) / 2
    else:
        affine = np.asarray(affine, dtype=np.float64)
    if opts.get("models_lowres") is not None:
        opts["models_lowres"] = _models(opts["models_lowres"])
    res = _siamize._segment(img, affine, _models(models), opts)

    tpm = bool(opts.get("tpm"))
    upsampled = bool(res["upsampled"])
    out_affine = res["affine"] if upsampled else affine
    nii = _jnifti(src, res["tpm" if tpm else "labels"], out_affine, res["label_table"], upsampled)
    dk = None
    if res["dk"] is not None:
        dk = _jnifti(src, res["dk"], out_affine, res["dk_label_table"], upsampled)
    if outputfile is not None:
        save(nii, outputfile)
        if dk is not None:
            save(dk, _IMAGE_EXT.sub(lambda m: "_dk" + m.group(0), os.fspath(outputfile)))
    return (nii, dk) if dk is not None else nii


def main(argv=None):
    """the `siamize` command line program (siamize --help)"""
    args = list(sys.argv if argv is None else argv)
    args[0] = "siamize"
    return _siamize._cli(args)
