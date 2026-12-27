"""C4 on the 40-point mesh (the 20-point mesh failed the 0.5 % check at 4C): primary rerun, planned secondary cases, and an
EXPLORATORY C-rate sweep (added after seeing the primary result). Usage: c4b_fine.py main | second | sweep"""
import sys,json; from pathlib import Path; from multiprocessing import Pool
sys.path.insert(0,str(Path(__file__).parent)); from c4_dfn import *
if __name__=="__main__":
    m=sys.argv[1]; P=locs("1-CAL"); am=float(np.mean([p["am"] for p in P])); f=dict(npts=40,rtol=1e-8); J=[]
    if m=="main":
        J+=pairs(P,"1-CAL primary",Lr,**f); J+=pairs(P[:2],"mesh 60",Lr,Cs=(4,),npts=60,rtol=1e-8)
    if m=="second":
        J+=pairs(P,"1-CAL same areal cap.",Lr*.665/am,**f); J+=pairs(P,"1-CAL 129um",129e-6,**f)
        for e in ("1-UNCAL","2-UNCAL"): J+=pairs(locs(e),e+" 75.6um",Lr,**f)
        J+=pairs(P,"1-CAL t+=0.38",Lr,extra={"Cation transference number":.38},**f)
        J+=pairs(locs("1-CAL",sets=("cal1_N_w0001","cal1_N_w0999","cal1_N_bridge")),"1-CAL NREL recon.",Lr,**f)
    if m=="sweep":
        J+=pairs(P,"EXPL 1-CAL 75.6um",Lr,Cs=(2.25,2.5,2.75,3,3.5),**f)
    with Pool(3) as p: res=dict(p.imap_unordered(job,J))
    S={}
    for t in dict.fromkeys(k[0] for k,_ in J): S.update(report(res,[t],sorted({k[1] for k,_ in J if k[0]==t})))
    if m=="main": print("4C change 40->60 pts %:",[round(100*(res["1-CAL primary",4,i,a]["Q"]/res["mesh 60",4,i,a]["Q"]-1),3) for i in range(2) for a in ("puma","brug")])
    (R1/f"results/c4b_{m}.json").write_text(json.dumps(dict(summary=S,runs={"|".join(map(str,k)):v for k,v in res.items()}),indent=1))
