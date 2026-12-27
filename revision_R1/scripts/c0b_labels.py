import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
from datasets import *
ref={}
for n,(p,e,c,ax) in SETS.items():
    v=load(n); f=[round(float((v==k).mean()),3) for k in range(3)]; am=(v==1)
    r=ref.setdefault((e,p.parent.name),am); same=float((r==am).mean()) if r.shape==am.shape else None
    print(f"{n:14s} {e:8s} {str(v.shape):16s} pore/AM/CBD {f} recipe {RECIPE[e]} AM voxels identical to group's first set: {same}",flush=True)
