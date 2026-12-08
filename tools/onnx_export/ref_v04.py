"""SIAM v0.4 reference: nnU-Net's own predictor (2.8.1) on the safetensors folds.

usage: SIAM_V04_DIR=dir python ref_v04.py IN.bnii OUTDIR FOLDS [device]
  FOLDS   e.g. 0 or 0,1,2,3,4
Writes OUTDIR/canon.nii.gz (the input, canonical RAS, as upstream SIAM's
CanonicalNiftiIO feeds nnU-Net), OUTDIR/lowres/case.nii.gz (first stage) and
OUTDIR/cascade/case.nii.gz (cascade stage), plus wall times. nnU-Net 2.8.1
cannot read .safetensors (2.9+), so the weights are loaded here and given to
nnUNetPredictor.manual_initialization; the predictor, preprocessing, sliding
window, cascade and export are nnU-Net's.
"""
import json
import os
import sys
import time

import jdata as jd
import nibabel as nib
import numpy as np
import torch
from safetensors.torch import load_file
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

V = os.environ.get("SIAM_V04_DIR", ".")   # holds lowres/ and cascade/ (plans.json, dataset.json, fold_N/)


def make_predictor(stage, config, folds, dev):
    mdir = os.path.join(V, stage)
    plans = json.load(open(os.path.join(mdir, "plans.json")))
    ds = json.load(open(os.path.join(mdir, "dataset.json")))
    pm = PlansManager(plans)
    cm = pm.get_configuration(config)
    params = []
    net = None
    for f in folds:
        sd = load_file(os.path.join(mdir, f"fold_{f}", "checkpoint_final.safetensors"))
        sd = {k: v for k, v in sd.items() if not k.startswith("__")}
        in_ch = int(sd["encoder.stem.convs.0.conv.weight"].shape[1])
        net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                     cm.network_arch_init_kwargs_req_import, in_ch, len(ds["labels"]),
                                     allow_init=True, deep_supervision=False)
        res = net.load_state_dict(sd, strict=False)
        full = net.state_dict()   # every alias name of the loaded tensors
        loaded = {full[k].data_ptr() for k in sd}
        assert not res.unexpected_keys and all(full[k].data_ptr() in loaded for k in res.missing_keys)
        params.append({k: v.clone() for k, v in full.items()})
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                        perform_everything_on_device=(dev.type == "cuda"), device=dev,
                        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    p.manual_initialization(net, pm, cm, params, ds, "nnUNetTrainerNoDA", None)
    return p


def main():
    inp, out, folds = sys.argv[1], sys.argv[2], [int(f) for f in sys.argv[3].split(",")]
    dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else "cuda")
    os.makedirs(out, exist_ok=True)

    # the .bnii's voxels and affine -> NIfTI -> canonical RAS
    d = jd.loadb(inp)
    aff = np.eye(4)
    aff[:3, :] = np.asarray(d["NIFTIHeader"]["Affine"], dtype=float)
    img = nib.Nifti1Image(np.asarray(d["NIFTIData"]).astype(np.float32), aff)
    img.set_sform(aff, code=1)
    img.set_qform(aff, code=1)
    can = nib.as_closest_canonical(img)
    canon = os.path.join(out, "case_0000.nii.gz")   # nnU-Net case "case", channel 0000
    nib.save(can, canon)
    print("canonical", can.shape, can.header.get_zooms(), flush=True)


    t0 = time.time()
    p1 = make_predictor("lowres", "3d_lowres", folds, dev)
    t1 = time.time()
    p1.predict_from_files([[canon]], [os.path.join(out, "lowres", "case")], save_probabilities=False,
                          overwrite=True, num_processes_preprocessing=1, num_processes_segmentation_export=1)
    t2 = time.time()
    print(f"lowres: load {t1-t0:.1f} s, predict {t2-t1:.1f} s", flush=True)
    p2 = make_predictor("cascade", "3d_cascade_fullres", folds, dev)
    t3 = time.time()
    p2.predict_from_files([[canon]], [os.path.join(out, "cascade", "case")], save_probabilities=False,
                          overwrite=True, num_processes_preprocessing=1, num_processes_segmentation_export=1,
                          folder_with_segs_from_prev_stage=os.path.join(out, "lowres"))
    t4 = time.time()
    print(f"cascade: load {t3-t2:.1f} s, predict {t4-t3:.1f} s", flush=True)


if __name__ == "__main__":
    main()
