"""C5 in the DFN (1-CAL): capacity error of three scalar exponents against each location's own tomography value.
Exponents are fitted without the scored location. Also mesh check (40 vs 60 points) for the exploratory rates."""
import sys,json; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent)); from c4_dfn import *
if __name__=="__main__":
    E={e:locs(e) for e in PAIRS}; P=E["1-CAL"]; am=float(np.mean([p["am"] for p in P])); old=json.load(open(R1/"results/c4b_main.json"))["runs"]; sw=json.load(open(R1/"results/c4b_sweep.json"))["runs"]
    fit=lambda d: sum(np.log(p["K"])*np.log(p["eps"]) for p in d)/sum(np.log(p["eps"])**2 for p in d)
    oth=E["1-UNCAL"]+E["2-UNCAL"]; J=[]
    for i,p in enumerate(P):
        own=P[:i]+P[i+1:]
        for a,b in (("per-electrode",fit(own)),("other electrodes",fit(oth))):
            for C in (2,2.5,3): J.append(((a,C,i,"cal"),dict(C=C,eps=p["eps"],K=float(p["eps"]**b),am=am,L=Lr,npts=40,rtol=1e-8)))
    for C in (2.5,3):
        for a,K in (("puma",P[0]["K"]),("brug",P[0]["eps"]**1.5)): J.append((("mesh60",C,0,a),dict(C=C,eps=P[0]["eps"],K=K,am=am,L=Lr,npts=60,rtol=1e-8)))
    with Pool(4) as p: res=dict(p.imap_unordered(job,J))
    ref=lambda C,i,a:(old[f"1-CAL primary|{C}|{i}|{a}"] if C==2 else sw[f"EXPL 1-CAL 75.6um|{C}|{i}|{a}"])["Q"]
    for C in (2,2.5,3):
        print(C,"C  Bruggeman 1.5: mean error %+.1f%% mean|err| %.1f%%"%(100*np.mean([ref(C,i,"brug")/ref(C,i,"puma")-1 for i in range(8)]),100*np.mean([abs(ref(C,i,"brug")/ref(C,i,"puma")-1) for i in range(8)])),end=" | ")
        for a in ("per-electrode","other electrodes"):
            e=np.array([res[a,C,i,"cal"].get("Q",np.nan)/ref(C,i,"puma")-1 for i in range(8)]); print(a,"%+.1f%% / %.1f%% (nan %d)"%(100*np.nanmean(e),100*np.nanmean(abs(e)),np.isnan(e).sum()),end=" | ")
        print(flush=True)
    for C in (2.5,3): print("mesh 40->60 change %",C,{a:round(100*(ref(C,0,a)/res["mesh60",C,0,a]["Q"]-1),2) for a in ("puma","brug")})
    (R1/"results/c5b_dfn_beta.json").write_text(json.dumps({"|".join(map(str,k)):v for k,v in res.items()},indent=1))
