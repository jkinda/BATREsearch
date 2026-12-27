"""C2/C3/C8: full D_eff/D tensors on non-overlapping sub-volumes spread evenly over each volume.
27 sub-volumes (3x3x3) up to 84 voxels, 8 (2x2x2) at 96 and 126. Every case is recorded, including blocked ones. Resumable."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import sys,json,time; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from datasets import *; from fvtau import column
OUT=R1/"results/c2_tomo.jsonl"; SIZES=((24,3),(32,3),(48,3),(64,3),(84,3),(96,2),(126,2)); _c={}
def starts(N,n,m): return [int(round(i*(N-m*n)/(m-1)+i*n)) for i in range(m)] if N>=m*n else [i*((N-n)//(m-1)) for i in range(m)]
def one(t):
    name,n,o=t
    if name not in _c: _c.clear(); _c[name]=load(name)
    s=_c[name][tuple(slice(a,a+n) for a in o)]; t0=time.time(); r=dict(set=name,n=n,o=o,frac=[float((s==k).mean()) for k in range(3)])
    try:
        C=[column(s==0,d) for d in range(3)]
        r.update(K=[c.tolist() for c,_ in C],info=[i for _,i in C])       # K[d] = flux vector for a unit gradient along d; axis 0 = through-plane
    except Exception as e: r["error"]=repr(e)
    r["sec"]=round(time.time()-t0,1); return r
if __name__=="__main__":
    done={(r["set"],r["n"],tuple(r["o"])) for r in map(json.loads,OUT.open())} if OUT.exists() else set()
    import tifffile
    shp={k:load(k).shape for k in SETS}
    for big in (False,True):
        jobs=[(k,n,(a,b,c)) for k in SETS for n,m in SIZES if (n>90)==big for a in starts(shp[k][0],n,m) for b in starts(shp[k][1],n,m) for c in starts(shp[k][2],n,m)]
        jobs=[j for j in jobs if j not in done]; print(len(jobs),"jobs",flush=True)
        with Pool(2 if big else 3) as p, OUT.open("a") as f:
            for i,r in enumerate(p.imap(one,jobs,chunksize=4),1):
                f.write(json.dumps(r)+"\n"); f.flush()
                if "error" in r or i%200==0: print(i,r["set"],r["n"],r.get("error",""),flush=True)
    print("finished",flush=True)
