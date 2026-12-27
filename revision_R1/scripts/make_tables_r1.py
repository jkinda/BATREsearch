"""Markdown tables of the revised manuscript, generated from results/ only -> results/r1_tables.json"""
import json; from pathlib import Path; import numpy as np
R1=Path(__file__).resolve().parents[1]; J=lambda n: json.load(open(R1/f"results/{n}.json")); C5=J("c5_summary"); N=J("r1_numbers"); T={}
def md(h,rows,al=None): return "\n".join(["| "+" | ".join(h)+" |","|"+"|".join(al or [":--"]+[":-:"]*(len(h)-1))+"|"]+["| "+" | ".join(map(str,r))+" |" for r in rows])
S=[("1-CAL","energy, 0.01","cal1_T_w001"),("1-CAL","energy, 0.99","cal1_T_w099"),("1-CAL","energy, 0.001","cal1_N_w0001"),("1-CAL","energy, 0.999","cal1_N_w0999"),("1-CAL","bridge","cal1_N_bridge"),("1-UNCAL","energy, 0.01","uncal1_w001"),("1-UNCAL","energy, 0.99","uncal1_w099"),("2-UNCAL","energy, 0.01","uncal2_w001"),("2-UNCAL","energy, 0.99","uncal2_w099")]
r=[]
for e,c,s in S:
    d=C5[f"{s}|126"]; r.append((e,c,f"{d['eps']:.3f}",f"{d['K'][0]:.4f}",f"{d['cv'][0]:.3f}",f"{d['tau'][0]:.2f}",f"{d['tau'][1]:.2f}",f"{d['tau'][2]:.2f}",f"{N[s]['aniso_K']:.2f}",f"{N[s]['max_offdiag_pct_of_Ktp']:.1f}"))
T["T4"]=md(["Electrode","CBD model","ε","$K_{tp}$","CV","$τ_{tp}$","$τ_{ip,1}$","$τ_{ip,2}$","$K_{ip}/K_{tp}$","Off-diag. [%]"],r)
SZ=(24,32,48,64,84,96,126); r=[]
for e,c,s in S:
    cv=[C5[f"{s}|{n}"]["cv"][0] for n in SZ]; f=lambda th: next((f"{SZ[i]*.398:.1f}" for i in range(7) if max(cv[i:])<=th),"not reached")
    r.append((e,c,*[f"{x:.2f}" for x in cv],f(.25),f(.10),"/".join(str(C5[f"{s}|{n}"]["blocked"][0]) for n in (24,32,48))))
T["TA1"]=md(["Electrode","CBD model"]+[f"{n*.398:.1f}" for n in SZ]+["Edge, CV ≤ 0.25","Edge, CV ≤ 0.10","Blocked"],r)
M,W,X=J("c4b_main")["summary"],J("c4b_sweep")["summary"],J("c4b_second")["summary"]
q=lambda d: f"{100*d['deficit']:.2f} [{100*d['lo']:.2f}, {100*d['hi']:.2f}]".replace("-","−").replace("−0.00","0.00")
z=lambda d: f"{max(0,d['ce_pos_puma']):.0f} / {max(0,d['ce_pos_brug']):.0f}"
r=[("**1-CAL, 75.6 µm, 2C (primary)**","**2**",f"**{q(M['1-CAL primary|2C'])}**",z(M['1-CAL primary|2C']))]+[("1-CAL, 75.6 µm",c,q(M[f'1-CAL primary|{c}C']),z(M[f'1-CAL primary|{c}C'])) for c in (1,4)]
r+=[("1-CAL, 75.6 µm, exploratory",c,q(W[f'EXPL 1-CAL 75.6um|{c}C']),z(W[f'EXPL 1-CAL 75.6um|{c}C'])) for c in ("2.25","2.5","2.75","3","3.5")]
for lab,k in (("1-CAL, 100 µm (areal capacity of the reference cell)","1-CAL same areal cap."),("1-CAL, 129 µm (real coating)","1-CAL 129um"),("1-CAL, 75.6 µm, $t_{+}$ = 0.38","1-CAL t+=0.38"),("1-CAL, 75.6 µm, other three CBD reconstructions","1-CAL NREL recon."),("1-UNCAL, 75.6 µm","1-UNCAL 75.6um"),("2-UNCAL, 75.6 µm","2-UNCAL 75.6um")): r+=[(lab if c==1 else "",c,q(X[f"{k}|{c}C"]),z(X[f"{k}|{c}C"])) for c in (1,2,4)]
T["T6"]=md(["Case","C-rate","Capacity deficit, mean [95 % CI] [%]","Min. $c_e$ in cathode, tomography / Bruggeman [mol m$^{-3}$]"],r)
y=J("c6_synth"); r=[]
for c in ("random","calendered","graded"):
    for n in (32,64):
        R=[v for v in y if v["cls"]==c and v["n"]==n]; K=np.array([[v["K"][d][d] for d in range(3)] for v in R]); e=np.mean([v["eps"] for v in R]); t=e/K.mean(0); r.append((c.capitalize(),n,len(R),f"{e:.3f}",*[f"{a:.2f}" for a in t],f"{K[:,2].std(ddof=1)/K[:,2].mean():.2f}",int((K==0).any(1).sum())))
T["TB1"]=md(["Class","Edge [voxels]","Seeds","ε","$τ_x$","$τ_y$","$τ_z$ (through-plane)","CV($K_z$)","Structures blocked in one direction"],r)
r=[]; F=96485; D=2.6e-10; L=75e-6; i1=35.0; tp=.2594; B2={}
for c in ("random","calendered","graded"):
    R=[v for v in y if v["cls"]==c and v["n"]==64]; e=np.mean([v["eps"] for v in R])
    for lab,K in (("Homogenised",np.mean([v["K"][2][2] for v in R])),("Bruggeman",e**1.5)):
        jl=F*D*K*1000/L; B2[c+lab]=dict(jL=jl,limC=jl/i1,j_jL=4*i1/jl,salt=4*i1/jl*(1-tp)/2); r.append((c.capitalize() if lab[0]=="H" else "",lab,f"{D*K*1e11:.2f}",f"{jl:.1f}",f"{jl/i1:.2f}",f"{4*i1/jl:.2f}",f"{4*i1/jl*(1-tp)/2:.2f}"))
T["TB2"]=md(["Class","Closure","$D_{eff,z}$ [10$^{-11}$ m$^2$ s$^{-1}$]","$j_L$ [A m$^{-2}$]","Limiting C-rate","$j/j_L$ at 4C","$j/j_L$ at 4C, salt limit"],r)
g={"D_eff":"D_{eff","kappa_eff":"κ_{eff","sigma_eff":"σ_{eff","lambda_eff":"λ_{eff","tortuosity":"τ_{"}; r=[]
for v in J("c7_gpr"):
    k=next(a for a in g if v["target"].startswith(a)); ax=v["target"][len(k)+1]; nm=f"${g[k]}{',' if 'eff' in k else ''}{ax}}}$"; f=lambda a:f"{a:.2f}".replace("-","−").replace("−0.00","0.00")
    r.append((nm,v["n_train"],f(v["loo_r2"]),f"{100*v['loo_cov']:.0f}",v["n_test"],f(v["test_r2"]),f"{100*v['test_cov95']:.0f}"))
G=J("c7_gpr"); r.append(("Mean","",f"{np.mean([v['loo_r2'] for v in G]):.2f}",f"{100*np.mean([v['loo_cov'] for v in G]):.0f}","",f"{np.mean([v['test_r2'] for v in G]):.2f}",f"{100*np.mean([v['test_cov95'] for v in G]):.0f}"))
T["TC1"]=md(["Target","Training cases","LOO $R^2$","LOO coverage [%]","Test cases","Test $R^2$","Test coverage [%]"],r)
b=C5["beta|126"]["rmse_bias"]; rr=J("c5b_dfn_beta"); m=J("c4b_main")["runs"]; w=J("c4b_sweep")["runs"]
ref=lambda C,i,a:(m[f"1-CAL primary|{C}|{i}|{a}"] if C==2 else w[f"EXPL 1-CAL 75.6um|{C}|{i}|{a}"])["Q"]; r=[]
for lab,k5,kd in (("β = 1.5 (Bruggeman)","1.5",None),("β fitted on the two other electrodes","other electrodes only","other electrodes"),("One β pooled over all electrodes","pooled","-"),("β fitted on the same electrode","per-electrode","per-electrode")):
    o=[lab,f"{b[k5][0]:.3f}",f"{b[k5][1]:+.3f}".replace("-","−").replace("−0.000","0.000")]
    for C in (2,2.5,3):
        if kd=="-": o.append("not run"); continue
        E=[(ref(C,i,"brug") if kd is None else rr[f"{kd}|{C}|{i}|cal"]["Q"])/ref(C,i,"puma")-1 for i in range(8)]; o.append(f"{100*np.mean(np.abs(E)):.1f}")
    r.append(o)
L10=J("c10_literature_beta"); r.insert(1,["β = 1.722 (Trembacki et al. 2020)",f"{L10['rmse']:.3f}",f"{L10['bias']:+.3f}"]+[f"{L10['dfn'][c]['mae']:.1f}" for c in ("2","2.5","3")])
T["T5"]=md(["Closure","RMSE of ln $K_{tp}$","Mean bias of ln $K_{tp}$","2C [%]","2.5C [%]","3C [%]"],r)
(R1/"results/r1_tables.json").write_text(json.dumps(T,indent=1,ensure_ascii=False),encoding="utf-8"); (R1/"results/tb2.json").write_text(json.dumps(B2,indent=1))
for k,v in T.items(): print(k); print(v)
