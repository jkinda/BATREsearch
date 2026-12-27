"""Added checks for R1-4 (cathode kinetics / solid diffusion) and R1-2 (sub-volume size), see protocol_kinetics_R1-4.md.
Usage: c9_reviewer_checks.py i0 | ds | size"""
import sys,json,time; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent)); from c4_dfn import *
class Scaled:   # picklable scaled parameter function
    def __init__(s,f,x): s.f,s.x=f,x
    def __call__(s,*a): return s.x*s.f(*a)
def job9(a):
    k,kw=a; kw=dict(kw); sc=kw.pop("scale",None)
    try:
        from dfn import run,pybamm
        if sc:
            n,x=sc; v=pybamm.ParameterValues("Chen2020")[n]; kw["extra"]={n:Scaled(v,x) if callable(v) else x*v}
        return k,run(**kw)
    except Exception as e: return k,dict(error=repr(e)[:300])
if __name__=="__main__":
    m=sys.argv[1]; f=dict(npts=40,rtol=1e-8); J=[]; t0=time.time()
    N={"i0":"Positive electrode exchange-current density [A.m-2]","ds":"Positive particle diffusivity [m2.s-1]"}
    if m in N:
        for x in (.2,5): J+=pairs(locs("1-CAL"),f"{m} x{x}",Lr,Cs=(2,4),scale=(N[m],x),**f)
    else:
        for n in (84,96): J+=pairs(locs("1-CAL",n=n),f"size {n*.398:.1f}um",Lr,Cs=(2,),**f)
    with Pool(3) as p: res=dict(p.imap_unordered(job9,J))
    S={}
    for t in dict.fromkeys(k[0] for k,_ in J): S.update(report(res,[t],sorted({k[1] for k,_ in J if k[0]==t})))
    print(f"{len(J)} runs, {time.time()-t0:.0f} s")
    (R1/f"results/c9_{m}.json").write_text(json.dumps(dict(summary=S,runs={"|".join(map(str,k)):v for k,v in res.items()}),indent=1))
