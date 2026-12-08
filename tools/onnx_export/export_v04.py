"""Export one SIAM v0.4 nnU-Net fold (safetensors checkpoint) to fp32 ONNX.

The v0.4 weights: https://huggingface.co/RomainValabregue/siam-model-v04,
tissue model Dataset782_Ano4DS_vAllen_nolesP2, configurations 3d_lowres (1 mm,
first stage) and 3d_cascade_fullres (0.5 mm, second stage; 9 input channels:
the image and the first stage's one-hot labels). Files siamize expects:
v04_lowres_fold_<N>_fp16.{onnx,mnn}, v04_cascade_fold_<N>_fp16.{onnx,mnn}.
MNN (with the NeuroJSON/MNN fork's converter, which keeps Conv3D native):
    MNN_INSTANCENORM_NATIVE=1 MNNConvert -f ONNX --modelFile v04_cascade_fold_0_fp32.onnx \
        --MNNModel v04_cascade_fold_0_fp32.mnn --bizCode SIAM
    conv3dToFp16 v04_cascade_fold_0_fp32.mnn v04_cascade_fold_0_fp16.mnn
ONNX Runtime: the fp16 ONNX as export.py's cast_to_fp16 (keep_io_types).

usage: python export_v04.py MODEL_DIR CONFIG FOLD OUT.onnx
  MODEL_DIR  folder with plans.json, dataset.json, fold_N/checkpoint_final.safetensors
  CONFIG     plans configuration (3d_lowres, 3d_fullres, 3d_cascade_fullres)
Same export settings as siamize's tools/onnx_export/export.py (opset 17,
dynamic batch and spatial axes), then a PyTorch vs ONNX Runtime parity check.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "py"))
from siam_ref import ResidualEncoderUNet, _resolve_class  # noqa: E402

model_dir, config, fold, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
plans = json.load(open(os.path.join(model_dir, "plans.json")))
ds = json.load(open(os.path.join(model_dir, "dataset.json")))
cfgs = plans["configurations"]
cfg = dict(cfgs[config])
while "inherits_from" in cfg and cfg.get("architecture") is None:   # cascade inherits fullres
    base = dict(cfgs[cfg.pop("inherits_from")])
    base.update({k: v for k, v in cfg.items() if v is not None})
    cfg = base
arch = cfg["architecture"]
kw = dict(arch["arch_kwargs"])
for k in arch["_kw_requires_import"]:
    if kw.get(k) is not None:
        kw[k] = _resolve_class(kw[k])
num_classes = len(ds["labels"])
sd = load_file(os.path.join(model_dir, f"fold_{fold}", "checkpoint_final.safetensors"))
sd = {k: v for k, v in sd.items() if not k.startswith("__")}
# input channels from the stem convolution (a cascade stage adds the previous
# stage's one-hot foreground labels to the image channels)
in_ch = int(sd["encoder.stem.convs.0.conv.weight"].shape[1])
net = ResidualEncoderUNet(input_channels=in_ch, num_classes=num_classes, deep_supervision=False, **kw)

# The checkpoint (newer dynamic_network_architectures) stores each tensor once
# under its canonical name; this version registers the same parameters under
# aliases too (conv / all_modules.0, decoder.encoder.*). Load non-strictly,
# then require every parameter and buffer to share storage with a loaded one.
res = net.load_state_dict(sd, strict=False)
assert not res.unexpected_keys, res.unexpected_keys
full = net.state_dict()
loaded = {full[k].data_ptr() for k in sd}
uncovered = [k for k in res.missing_keys if full[k].data_ptr() not in loaded]
assert not uncovered, uncovered[:10]
print(f"loaded {len(sd)} tensors; {len(res.missing_keys)} alias names all covered", flush=True)
net.eval()
print(f"{config} fold {fold}: in_ch {in_ch}, classes {num_classes}, patch {cfg['patch_size']}, "
      f"spacing {cfg['spacing']}, {sum(p.numel() for p in net.parameters())/1e6:.1f}M params", flush=True)

dummy = torch.randn(1, in_ch, *cfg["patch_size"])
t0 = time.time()
with torch.inference_mode():
    torch.onnx.export(net, (dummy,), out, input_names=["x"], output_names=["logits"], opset_version=17, dynamo=False,
                      do_constant_folding=True,
                      dynamic_axes={"x": {0: "batch", 2: "D", 3: "H", 4: "W"},
                                    "logits": {0: "batch", 2: "D", 3: "H", 4: "W"}})
print(f"ONNX written in {time.time()-t0:.1f}s, {os.path.getsize(out)/1e6:.1f} MB", flush=True)

import onnxruntime as ort  # noqa: E402
x = torch.randn(1, in_ch, 128, 128, 128)
with torch.inference_mode():
    ref = net(x).numpy()
sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
got = sess.run(None, {"x": x.numpy()})[0]
print(f"parity on 128^3 noise: max|diff| {np.abs(ref-got).max():.3g}, "
      f"argmax agreement {100*(ref.argmax(1)==got.argmax(1)).mean():.4f}%")
