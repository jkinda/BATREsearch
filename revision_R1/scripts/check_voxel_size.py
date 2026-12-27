"""Voxel-size check on the real tomography: TIFF metadata, and active-particle size in voxels."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as nd
D = next(p/"data" for p in Path(__file__).resolve().parents if (p/"data").is_dir())
print("data:", D)
fs = [f for f in sorted(D.rglob("*.tif*")) if "calce" not in str(f)]
for f in fs:
    with tifffile.TiffFile(f) as t:
        tg = t.pages[0].tags; meta = {k: str(tg[k].value)[:80] for k in ("XResolution","ResolutionUnit","ImageDescription") if k in tg}
        print(f"{f.relative_to(D)} | {t.series[0].shape} {t.series[0].dtype} | {meta}")
for key in ("nmc-1-uncal-withcbd-w001", "nmc-1-cal-withcbd-w001"):
    f = next(x for x in fs if key in x.name); v = tifffile.imread(f); u, c = np.unique(v, return_counts=True)
    print(f"\n{f.name}: labels {dict(zip(u.tolist(), (c/v.size).round(3).tolist()))}")
    if len(u) > 3: continue
    lab = u[np.argmax(c)] if len(u) == 2 else None
    for l in u:
        m = v == l; e = nd.distance_transform_edt(m); pk = (e == nd.maximum_filter(e, 9)) & (e > 2)
        d = 2*e[pk]
        if len(d): q = np.percentile(d, [50, 90]); print(f"  phase {l}: local-maximum inscribed diameter median {q[0]:.1f}, p90 {q[1]:.1f} voxels -> {q[0]*.398:.1f}/{q[1]*.398:.1f} um at 0.398 um; {q[0]*1.58:.1f}/{q[1]*1.58:.1f} um at 1.58 um")
