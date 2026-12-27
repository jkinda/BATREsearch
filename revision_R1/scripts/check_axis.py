"""Which array axis of the tomography stacks is through-plane?
Compares stack extents (0.398 um voxels) with the library's coating thickness; prints porosity-profile spread per axis."""
from pathlib import Path
import numpy as np, tifffile
D=next(p/"data" for p in Path(__file__).resolve().parents if (p/"data").is_dir()); T=next(D.glob("Toda*"))
for n,th in (("nmc-1-cal-blackisporepluscbd",129),("nmc-1-uncal-blackisporepluscbd",160),("nmc-2-uncal-blackisporepluscbd",140)):
    v=tifffile.imread(T/f"{n}.tif"); p=v==np.min(v)
    print(n,"extent um by axis",[round(s*.3977,1) for s in v.shape],"library coating thickness",th,
          "| pore-profile std by axis",[round(float(p.mean(axis=tuple(j for j in range(3) if j!=a)).std()),4) for a in range(3)],flush=True)
