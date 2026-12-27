"""C4: frozen DFN protocol (protocol_dfn_FROZEN.md + ADDENDUM). Primary: 1-CAL, 126^3, w0.01/w0.99 Toda averaged per location, 2C.
Usage: c4_dfn.py primary | secondary"""
import sys,json; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent)); import numpy as np
R1=Path(__file__).resolve().parents[1]; Lr=75.6e-6
PAIRS={"1-CAL":("cal1_T_w001","cal1_T_w099"),"1-UNCAL":("uncal1_w001","uncal1_w099"),"2-UNCAL":("uncal2_w001","uncal2_w099")}
def locs(el,n=126,sets=None):
    rows=[json.loads(l) for l in (R1/"results/c2_tomo.jsonl").open()]; g={}
    for r in rows:
        if r["n"]==n and r["set"] in (sets or PAIRS[el]): g.setdefault(tuple(r["o"]),[]).append(r)
    out=[]
    for o,v in sorted(g.items()):
        assert all("K" in r for r in v),"solver error in primary data"
        out.append(dict(o=o,eps=float(np.mean([r["frac"][0] for r in v])),am=float(np.mean([r["frac"][1] for r in v])),K=float(np.mean([r["K"][0][0] for r in v]))))
    return out
def job(a):
    from dfn import run
    k,kw=a
    try: return k,run(**kw)
    except Exception as e: return k,dict(error=repr(e)[:300])
def tci(d):
    from scipy.stats import t
    d=np.asarray(d); h=t.ppf(.975,d.size-1)*d.std(ddof=1)/np.sqrt(d.size); return float(d.mean()),float(d.mean()-h),float(d.mean()+h)
def pairs(P,tag,L,Cs=(1,2,4),**kw):
    am=np.mean([p["am"] for p in P]); J=[]
    for i,p in enumerate(P):
        for C in Cs:
            for arm,K in (("puma",p["K"]),("brug",p["eps"]**1.5)):
                J.append(((tag,C,i,arm),dict(C=C,eps=p["eps"],K=K,am=float(am),L=L,**kw)))
    return J
def report(res,tags,Cs=(1,2,4)):
    S={}
    for t in tags:
        n=1+max(k[2] for k in res if k[0]==t)
        for C in Cs:
            a=[res[t,C,i,"puma"] for i in range(n)]; b=[res[t,C,i,"brug"] for i in range(n)]
            bad=[i for i in range(n) if "error" in a[i] or "error" in b[i]]
            if bad: print(t,C,"FAILED",bad,[a[i].get("error",b[i].get("error")) for i in bad][:1]); 
            ok=[i for i in range(n) if i not in bad]
            if len(ok)<2: continue
            m,l,h=tci([1-a[i]["Q"]/b[i]["Q"] for i in ok])
            S[f"{t}|{C}C"]=dict(n=len(ok),deficit=m,lo=l,hi=h,frac_puma=float(np.mean([a[i]["frac"] for i in ok])),frac_brug=float(np.mean([b[i]["frac"] for i in ok])),
              ce_pos_puma=float(np.mean([a[i]["ce_pos"] for i in ok])),ce_pos_brug=float(np.mean([b[i]["ce_pos"] for i in ok])),ce_neg_puma=float(np.mean([a[i]["ce_neg"] for i in ok])),stops=sorted({a[i]["stop"] for i in ok}|{b[i]["stop"] for i in ok}))
            s=S[f"{t}|{C}C"]; print(f"{t:26s} {C}C n={s['n']} deficit {100*m:6.2f}% [{100*l:.2f},{100*h:.2f}]  Q/Qnom PUMA {s['frac_puma']:.3f} Brug {s['frac_brug']:.3f}  min c_e pos {s['ce_pos_puma']:.0f}/{s['ce_pos_brug']:.0f} neg {s['ce_neg_puma']:.0f}  {s['stops']}",flush=True)
    return S
if __name__=="__main__":
    mode=sys.argv[1]; P=locs("1-CAL"); print("1-CAL locations:",[(round(p["eps"],3),round(p["am"],3),round(p["K"],4),round(p["eps"]/p["K"],2)) for p in P]); assert len(P)==8
    am=float(np.mean([p["am"] for p in P])); Lcap=Lr*.665/am; J=[]
    if mode=="primary":
        J+=pairs(P,"1-CAL primary",Lr); J+=pairs(P,"1-CAL neg non-limiting",Lr,neg_free=True)
        J+=pairs(P[:2],"mesh 20",Lr,Cs=(2,4)); J+=pairs(P[:2],"mesh 40",Lr,Cs=(2,4),npts=40,rtol=1e-8)
    else:
        J+=pairs(P,"1-CAL same areal cap.",Lcap); J+=pairs(P,"1-CAL 129um",129e-6)
        for el in ("1-UNCAL","2-UNCAL"): J+=pairs(locs(el),el+" 75.6um",Lr)
        import pybamm; e2=pybamm.ParameterValues("Marquis2019") if False else None
        J+=pairs(P,"1-CAL t+=0.38",Lr,extra={"Cation transference number":.38})
        J+=pairs(locs("1-CAL",sets=("cal1_N_w0001","cal1_N_w0999","cal1_N_bridge")),"1-CAL NREL recon.",Lr)
    with Pool(2) as p: res=dict(p.imap_unordered(job,J))
    tags=list(dict.fromkeys(k[0] for k,_ in J)); S={}
    for t in tags: S.update(report(res,[t],sorted({k[1] for k,_ in J if k[0]==t})))
    if mode=="primary":
        d=max(abs(res["mesh 20",C,i,a]["Q"]/res["mesh 40",C,i,a]["Q"]-1) for C in (2,4) for i in range(2) for a in ("puma","brug")); print("max mesh/tolerance change in Q: %.4f (limit 0.005)"%d)
        s=S["1-CAL primary|2C"]; print("DECISION (2C):","MATERIAL" if s["deficit"]>=.05 and s["lo"]>0 else "NOT MATERIAL")
    (R1/f"results/c4_dfn_{mode}.json").write_text(json.dumps(dict(summary=S,runs={"|".join(map(str,k)):v for k,v in res.items()}),indent=1))
