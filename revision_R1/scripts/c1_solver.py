"""C1: verify fvtau against exact cases and against PUMA (tolerance and side-BC sensitivity)."""
import sys,time,io,contextlib,json
from pathlib import Path
import numpy as np,tifffile
R1=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R1/"scripts")); from fvtau import column
D=next(p/"data" for p in R1.parents if (p/"data").is_dir()); T=next(D.glob("Toda*")); out={}
c,i=column(np.ones((20,20,20)),0); print("empty box",c); assert np.allclose(c,[1,0,0],atol=1e-8)
q=np.zeros((20,20,20)); q[:,:,:8]=1
c,_=column(q,0); print("slab parallel (exact 0.4)",c); assert np.allclose(c,[.4,0,0],atol=1e-8)
c,g=column(q,2); print("slab blocked",c,g["connected"]); assert not c.any()
import pumapy as puma
v=tifffile.imread(T/"nmc-1-cal-withcbd-w001-binarized.tif")
def pm(a,d,tol,bc):
    w=puma.Workspace.from_array(a.astype(np.uint16))
    with contextlib.redirect_stdout(io.StringIO()):
        eta,k,_,_=puma.compute_continuum_tortuosity(w,(1,1),"xyz"[d],side_bc=bc,tolerance=tol,maxiter=20000,solver_type="cg")
    return np.array(k)
rows=[]
for n,o in ((32,(100,100,100)),(32,(30,160,60)),(48,(20,120,150))):
    a=(v[tuple(slice(s,s+n) for s in o)]==0)
    for d in range(3):
        t=time.time(); c,g=column(a,d); tf=time.time()-t
        t=time.time()
        try: k=pm(a,d,1e-6,"s"); k4=pm(a,d,1e-4,"s"); kp=pm(a,d,1e-6,"p")
        except Exception as e: print(n,d,"PUMA:",e); continue
        rows.append(dict(n=n,o=o,d=d,fv=c.tolist(),puma=k.tolist(),puma_1e4=k4.tolist(),puma_periodic=kp.tolist()))
        print(n,"dir",d,"fv",c.round(5),"puma1e-6",k.round(5),"puma1e-4 diag",round(k4[d],5),"periodic diag",round(kp[d],5),"imb %.1e"%g["flux_imbalance"],"t fv %.1f"%tf,"puma3x %.1f"%(time.time()-t),flush=True)
for n in (64,96):
    a=(v[60:60+n,60:60+n,60:60+n]==0); t=time.time(); c,g=column(a,2); print("timing",n,round(time.time()-t,1),"s iters",g["iters"],"imb %.1e"%g["flux_imbalance"],flush=True)
(R1/"results/c1_solver.json").write_text(json.dumps(rows,indent=1))
