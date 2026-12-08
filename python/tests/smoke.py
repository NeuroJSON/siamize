"""wheel smoke test (cibuildwheel's test-command): import, the CLI, a tiny segment() call's argument checks"""
import subprocess
import sys

import jdata as jd
import numpy as np

import siamize

print("siamize", siamize.__version__, "backend", siamize.backend())
assert siamize.backend() == "mnn"
assert siamize.fold_name(3) == "fold_3_fp16.mnn"

# the command line program, through the package's entry point
r = subprocess.run([sys.executable, "-m", "siamize", "--help"], capture_output=True, text=True)
print((r.stdout + r.stderr).strip().splitlines()[0])
assert "siamize" in (r.stdout + r.stderr)

# the argument checks run before any weight is touched
for bad, kw in [((np.zeros((4, 4)),), {}), ((np.zeros((4, 4, 4)),), {"affine": np.eye(3)})]:
    try:
        siamize.segment(*bad, **kw)
    except ValueError:
        pass
    else:
        raise AssertionError("no error for %r" % (bad[0].shape,))
try:
    siamize.segment(np.zeros((4, 4, 4)), np.eye(4), no_such_option=1)
except ValueError as e:
    assert "no_such_option" in str(e)
else:
    raise AssertionError("unknown option accepted")

# the jnifti output and its writers (jdata), without running a network
import json, os, tempfile
from siamize import _jnifti, save
aff = np.array([[0.9, 0, 0, -10], [0, 1.1, 0, 20], [0, 0, 1.3, -5], [0, 0, 0, 1]])
tbl = json.dumps({"LabelTable": {"0": {"Label": "background", "RGBA": [0, 0, 0, 0]}}})
for data in (np.arange(60, dtype=np.uint8).reshape(3, 4, 5, order="F"),
             np.random.rand(3, 4, 5, 2).astype(np.float32)):
    nii = _jnifti(None, data, aff, tbl, False)
    assert nii["NIFTIHeader"]["_DataInfo_"]["LabelTable"]["0"]["Label"] == "background"
    with tempfile.TemporaryDirectory() as d:
        for ext in (".nii.gz", ".bnii", ".jnii"):
            f = os.path.join(d, "t" + ext)
            save(nii, f)
            back = jd.loadjd(f)
            assert np.allclose(np.asarray(back["NIFTIData"]), data), ext
            assert np.allclose(np.asarray(back["NIFTIHeader"]["Affine"]), aff[:3]), ext
        # a file's header round trip (as segment('in.nii.gz') keeps it)
        src = jd.loadjd(os.path.join(d, "t.nii.gz"))
        out = _jnifti(src, data.astype(np.float32) * 2, aff, "", False)
        save(out, os.path.join(d, "u.nii.gz"))
        assert np.allclose(np.asarray(jd.loadjd(os.path.join(d, "u.nii.gz"))["NIFTIData"]), data * 2)
print("OK")
