"""Effect of excluding blocked sub-volumes (R1-5). Reads results/c2_tomo.jsonl only; writes results/c8_exclusion_bias.txt/.json."""
import json,numpy as np; from pathlib import Path; from collections import defaultdict
R=Path(__file__).resolve().parents[1]/"results"; G=defaultdict(list); AX=defaultdict(int)
for l in open(R/"c2_tomo.jsonl"):
    r=json.loads(l); G[r["set"],r["n"]].append(r)
rows=[]; out=[]; tot=0; blk=0
for (s,n),L in G.items():
    K=np.array([r["K"][0][0] for r in L]); c=np.array([r["info"][0]["connected"] for r in L]); e=np.array([r["frac"][0] for r in L])
    b3=sum(not i["connected"] for r in L for i in r["info"]); tot+=3*len(L); blk+=b3; assert (K[~c]==0).all()
    cv=lambda x:x.std(ddof=1)/x.mean(); d=dict(set=s,n=n,N=len(L),blocked_tp=int((~c).sum()),blocked_any_direction=int(b3),K_all=K.mean(),K_connected=K[c].mean(),bias_K_pct=100*(K[c].mean()/K.mean()-1),cv_all=cv(K),cv_connected=cv(K[c]),tau_eff_all=e.mean()/K.mean(),mean_tau_connected=(e[c]/K[c]).mean(),max_tau_connected=(e[c]/K[c]).max()); rows.append(d)
    if n<=64 or n==126: out.append(f"{s:14s} {n:4d} N={len(L)} blocked tp {d['blocked_tp']} any {b3} | K all {d['K_all']:.4f} connected {d['K_connected']:.4f} bias {d['bias_K_pct']:+.1f}% | CV {d['cv_all']:.2f}->{d['cv_connected']:.2f} | eps/K {d['tau_eff_all']:.2f} mean tau connected {d['mean_tau_connected']:.2f} max {d['max_tau_connected']:.1f}")
out.append(f"solves {tot}, blocked {blk}"); (R/"c8_exclusion_bias.json").write_text(json.dumps(rows,indent=1)); (R/"c8_exclusion_bias.txt").write_text("\n".join(out)); print("\n".join(out))
