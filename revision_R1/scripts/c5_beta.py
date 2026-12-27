"""C5/C2/C8 summary: through-plane factor K, RVE behaviour, tensors, blocked cases, and three beta models scored on held-out locations."""
import json,sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).parent)); from datasets import SETS,VOX,R1
R=[json.loads(l) for l in (R1/"results/c2_tomo.jsonl").open()]; out={}
err=[r for r in R if "error" in r]; print("rows",len(R),"solver errors",len(err)); R=[r for r in R if "K" in r]
print("\n== through-plane by set and size: mean K, CV(K) sample, eps/mean K, blocked/N; in-plane eps/meanK")
for s in SETS:
    for n in (24,32,48,64,84,96,126):
        q=[r for r in R if r["set"]==s and r["n"]==n]
        if not q: continue
        K=np.array([[r["K"][d][d] for d in range(3)] for r in q]); e=np.array([r["frac"][0] for r in q]); T=np.array([r["K"] for r in q]); off=np.abs(T.mean(0)-np.diag(np.diag(T.mean(0)))).max()
        o=out[f"{s}|{n}"]=dict(N=len(q),um=n*VOX,eps=e.mean(),K=K.mean(0).tolist(),cv=(K.std(0,ddof=1)/K.mean(0)).tolist(),tau=(e.mean()/K.mean(0)).tolist(),blocked=(K==0).sum(0).tolist(),max_offdiag_of_mean=float(off))
        print(f"{s:14s} {n:3d} {n*VOX:5.1f}um N={len(q):2d} eps {o['eps']:.3f} K {o['K'][0]:.4f} CV {o['cv'][0]:.3f} tau_tp {o['tau'][0]:.2f} blocked {o['blocked']} tau_ip {o['tau'][1]:.2f}/{o['tau'][2]:.2f} max|offdiag mean K|/K {off/o['K'][0]:.3f}")
print("\n== held-out beta models (per location, both w reconstructions averaged): RMSE of ln K and mean bias")
P={"1-CAL":("cal1_T_w001","cal1_T_w099"),"1-UNCAL":("uncal1_w001","uncal1_w099"),"2-UNCAL":("uncal2_w001","uncal2_w099")}
fit=lambda d: sum(np.log(k)*np.log(e) for e,k in d)/sum(np.log(e)**2 for e,k in d)
for n in (48,64,84,126):
    D={}
    for el,ss in P.items():
        g={}
        for r in R:
            if r["n"]==n and r["set"] in ss: g.setdefault(tuple(r["o"]),[]).append((r["frac"][0],r["K"][0][0]))
        D[el]=[tuple(np.mean(v,0)) for _,v in sorted(g.items())]; D[el]=[x for x in D[el] if x[1]>0]
    if not all(D.values()): continue
    E={"1.5":[],"pooled":[],"per-electrode":[],"other electrodes only":[]}
    for el in D:
        for i,(e,k) in enumerate(D[el]):
            own=D[el][:i]+D[el][i+1:]; oth=[x for f in D if f!=el for x in D[f]]
            for m,b in (("1.5",1.5),("pooled",fit(own+oth)),("per-electrode",fit(own)),("other electrodes only",fit(oth))): E[m].append(b*np.log(e)-np.log(k))
    print(n,"betas",{el:round(fit(d),3) for el,d in D.items()},{m:(round(float(np.sqrt(np.mean(np.square(v)))),3),round(float(np.mean(v)),3)) for m,v in E.items()})
    out[f"beta|{n}"]=dict(beta={el:float(fit(d)) for el,d in D.items()},rmse_bias={m:(float(np.sqrt(np.mean(np.square(v)))),float(np.mean(v))) for m,v in E.items()})
(R1/"results/c5_summary.json").write_text(json.dumps(out,indent=1,default=float))
