"""Published exponent beta=1.722 (Trembacki et al. 2020, out-of-plane) on our electrodes; see protocol_kinetics_R1-4.md."""
import sys,json; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent)); from c4_dfn import *
B=1.722
if __name__=="__main__":
    E={e:locs(e) for e in PAIRS}; P=E["1-CAL"]; am=float(np.mean([p["am"] for p in P])); out={}
    d={e:np.array([B*np.log(p["eps"])-np.log(p["K"]) for p in L]) for e,L in E.items()}; a=np.concatenate(list(d.values()))
    out["rmse"],out["bias"]=float(np.sqrt((a**2).mean())),float(a.mean()); out["ratio"]={e:float(np.exp(x).mean()) for e,x in d.items()}
    c=np.concatenate([[1.5*np.log(p["eps"])-np.log(p["K"]) for p in L] for L in E.values()]); print("check beta 1.5 rmse/bias",round(float(np.sqrt((c**2).mean())),3),round(float(c.mean()),3))
    J=[((C,i),dict(C=C,eps=p["eps"],K=float(p["eps"]**B),am=am,L=Lr,npts=40,rtol=1e-8)) for C in (2,2.5,3) for i,p in enumerate(P)]
    with Pool(8) as p: res=dict(p.imap_unordered(job,J))
    old=json.load(open(R1/"results/c4b_main.json"))["runs"]; sw=json.load(open(R1/"results/c4b_sweep.json"))["runs"]
    ref=lambda C,i:(old[f"1-CAL primary|{C}|{i}|puma"] if C==2 else sw[f"EXPL 1-CAL 75.6um|{C}|{i}|puma"])["Q"]
    out["dfn"]={}
    for C in (2,2.5,3):
        e=np.array([res[C,i]["Q"]/ref(C,i)-1 for i in range(8)]); out["dfn"][str(C)]=dict(mean=100*float(e.mean()),mae=100*float(abs(e).mean()))
    print(json.dumps(out,indent=1)); (R1/"results/c10_literature_beta.json").write_text(json.dumps(out,indent=1))
