"""C0: locate each cubic CBD crop inside its full stack (all 48 orientations) to fix the through-plane axis.
Active-material masks, block-averaged by 4, normalised cross-correlation by FFT. Full stacks: axis 0 = coating thickness."""
import itertools, json
from pathlib import Path
import numpy as np, tifffile
from scipy import fft
R1=Path(__file__).resolve().parents[1]; D=next(p/"data" for p in R1.parents if (p/"data").is_dir()); T=next(D.glob("Toda*")); N=D/"nrel_battery_microstructures"
def ds(m,k=4):
    s=[n//k*k for n in m.shape]; m=m[:s[0],:s[1],:s[2]].astype(np.float32)
    return m.reshape(s[0]//k,k,s[1]//k,k,s[2]//k,k).mean((1,3,5))
def ncc(big,Fb,Fb2,shape,t):
    t0=t-t.mean(); f=lambda a: np.conj(fft.rfftn(a,shape,workers=4))
    num=fft.irfftn(Fb*f(t0),shape,workers=4); one=f(np.ones_like(t))
    s1=fft.irfftn(Fb*one,shape,workers=4); s2=fft.irfftn(Fb2*one,shape,workers=4)
    v=[b-c+1 for b,c in zip(big.shape,t.shape)]
    if min(v)<1: return -1,None
    sl=tuple(slice(0,x) for x in v); var=np.maximum(s2-s1**2/t.size,1e-3*t.size)
    c=(num/np.sqrt(var*(t0**2).sum()))[sl]; i=np.unravel_index(c.argmax(),c.shape); return float(c[i]),[int(4*x) for x in i]
out={}
for full,crops in {"nmc-1-cal-blackisporepluscbd":[T/"nmc-1-cal-withcbd-w001-binarized.tif",N/"nmc-1-cal_generatedCBD_Energy_w0.001.tif"],
                   "nmc-1-uncal-blackisporepluscbd":[T/"nmc-1-uncal-withcbd-w001-binarized.tif"],
                   "nmc-2-uncal-blackisporepluscbd":[T/"nmc-2-uncal-withcbd-w001-binarized.tif"]}.items():
    v=tifffile.imread(T/f"{full}.tif"); u,cn=np.unique(v,return_counts=True); big=ds(v!=u.min())
    shape=[fft.next_fast_len(n,real=True) for n in big.shape]; Fb=fft.rfftn(big,shape,workers=4); Fb2=fft.rfftn(big**2,shape,workers=4)
    for c in crops:
        w=tifffile.imread(c); lab=np.unique(w); res=[]
        t=ds(w==(1 if set(lab.tolist())<={0,1,2} else sorted(lab.tolist())[1]))
        for p in itertools.permutations(range(3)):
            for fl in itertools.product((0,1),repeat=3):
                q=t.transpose(p); q=q[tuple(slice(None,None,-1) if f else slice(None) for f in fl)]
                r,o=ncc(big,Fb,Fb2,shape,q)
                if o is not None: res.append((r,p,fl,o))
        res.sort(key=lambda x:-x[0]); b=res[0]
        # stack axis 0 (thickness) corresponds to crop axis p[0]
        out[c.name]=dict(full=full,labels=lab.tolist(),best=b[0],second=res[1][0],perm=b[1],flips=b[2],origin=b[3],through_plane_axis_of_crop=b[1][0])
        print(c.name,w.shape,"best r=%.3f (next %.3f) perm %s flips %s origin %s -> through-plane = crop axis %d"%(b[0],res[1][0],b[1],b[2],b[3],b[1][0]),flush=True)
(R1/"results/c0_axis.json").write_text(json.dumps(out,indent=2))
