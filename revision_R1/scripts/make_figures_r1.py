"""Figures of the revised manuscript, drawn only from results/*.json(l) and the tomography files. Also writes results/r1_numbers.json."""
import sys,json; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import numpy as np, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from datasets import *; from c4_dfn import locs,PAIRS
F=R1/"figures"; J=lambda n: json.load(open(R1/f"results/{n}.json"))
INK,INK2,GR="#191919","#666666","#d9d9d9"; COL={"1-CAL":"#257de0","1-UNCAL":"#f47230","2-UNCAL":"#00b894"}; MK={"1-CAL":"o","1-UNCAL":"s","2-UNCAL":"^"}
mpl.rcParams.update({"font.family":"Arial","font.size":8,"axes.edgecolor":INK2,"axes.linewidth":.6,"xtick.color":INK2,"ytick.color":INK2,"axes.labelcolor":INK,"text.color":INK,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#ececec","grid.linewidth":.6,"axes.axisbelow":True,"legend.frameon":False,"savefig.dpi":400,"figure.constrained_layout.use":True,"mathtext.fontset":"custom","mathtext.rm":"Arial","mathtext.it":"Arial:italic"})
def save(f,n): f.savefig(F/f"{n}.png"); f.savefig(F/f"{n}.pdf"); plt.close(f)
C5=J("c5_summary"); N={}; SZ=(24,32,48,64,84,96,126)
# Fig 1 slices
from matplotlib.colors import ListedColormap; from matplotlib.patches import Rectangle,Patch
cm=ListedColormap(["#ffffff","#9c9c9c","#191919"]); f,ax=plt.subplots(1,3,figsize=(7.0,2.75))
for a,(e,s) in zip(ax,(("1-UNCAL","uncal1_w001"),("1-CAL","cal1_T_w001"),("2-UNCAL","uncal2_w001"))):
    v=load(s); n0,n1=v.shape[0],v.shape[1]; a.imshow(v[:,:,v.shape[2]//2],cmap=cm,vmin=0,vmax=2,interpolation="nearest",extent=(0,n1*VOX,n0*VOX,0))
    for n in (32,126): a.add_patch(Rectangle((0.6,0.6),n*VOX,n*VOX,fill=False,ec="#ec4647",lw=1.6))
    a.set_title(e,fontsize=9,loc="left"); a.grid(False); a.set_xlabel("In-plane [µm]"); 
    for sp in a.spines.values(): sp.set_visible(True)
ax[0].set_ylabel("Through-plane [µm]")
f.legend(handles=[Patch(fc="#ffffff",ec=INK2,label="Pore"),Patch(fc="#9c9c9c",label="Active material"),Patch(fc="#191919",label="Carbon-binder domain"),Patch(fc="none",ec="#ec4647",label="Sub-volume edges: 32 and 126 voxels (12.7 and 50.1 µm)")],loc="outside lower center",ncols=4,fontsize=7.5); save(f,"fig1_slices")
# Fig 2 RVE
f,ax=plt.subplots(1,2,figsize=(7.0,2.7)); x=np.array(SZ)*VOX
for e,(s1,s2) in PAIRS.items():
    for s,ls in ((s1,"-"),(s2,"--")):
        cv=[C5[f"{s}|{n}"]["cv"][0] for n in SZ]; K=np.array([C5[f"{s}|{n}"]["K"][0] for n in SZ])
        ax[0].plot(x,cv,ls,c=COL[e],marker=MK[e],ms=4,lw=1.5,label=f"{e}, ω = {'0.01' if ls=='-' else '0.99'}"); ax[1].plot(x,K/K[-1],ls,c=COL[e],marker=MK[e],ms=4,lw=1.5)
for v in (.25,.10): ax[0].axhline(v,c=INK2,lw=.8,ls=":"); ax[0].text(7.4,v+.012 if v>.2 else v-.012,f"CV = {v:.2f}",va="bottom" if v>.2 else "top",color=INK2,fontsize=7)
for a in ax: a.axvline(42,c=INK2,lw=.8); a.set_xlabel("Sub-volume edge [µm]"); a.set_xlim(7,52)
ax[1].text(41.3,1.44,"Published RVE,\n42 µm",ha="right",va="top",color=INK2,fontsize=7); ax[1].axhline(1,c=INK2,lw=.8,ls=":")
ax[0].set_ylabel("CV of $K_{tp}$ between sub-volumes"); ax[0].set_ylim(0,1.05); ax[1].set_ylabel("Mean $K_{tp}$ relative to 50.1 µm"); ax[0].legend(fontsize=7,handlelength=3.4); ax[0].set_title("(a)",loc="left",fontsize=9); ax[1].set_title("(b)",loc="left",fontsize=9); save(f,"fig2_rve")
# Fig 3 published comparison
PUB={"1-CAL":((2.57,3.38),(2.7,3.7),(2.92,3.06)),"1-UNCAL":((2.06,2.68),(2.1,2.1),(2.07,2.27)),"2-UNCAL":((2.02,2.59),(2.1,2.1),None)}
f,ax=plt.subplots(figsize=(6.2,2.9)); yy=0; tk=[]
for e in ("1-CAL","1-UNCAL","2-UNCAL"):
    own=[C5[f"{s}|126"]["tau"][0] for s in PAIRS[e]]; eps=np.mean([C5[f"{s}|126"]["eps"] for s in PAIRS[e]])
    for lab,r,c,m in (("This work, ω = 0.01–0.99",own,COL[e],"o"),("Published, computed",PUB[e][0],INK2,"s"),("Published, model fit",PUB[e][1],INK2,"D"),("Published, impedance",PUB[e][2],INK,"^")):
        if r is not None: ax.plot(r,[yy]*2,c=c,lw=3 if c!=INK else 2,marker=m,ms=5.5)
        else: ax.text(2.1,yy,"not measured",va="center",fontsize=7,color=INK2)
        tk.append((yy,lab)); yy-=1
    b=eps**-.5; ax.plot([b,b],[yy+.6,yy+4.4],c="#ec4647",lw=1.2,ls="--"); ax.text(b-.02,yy+2.5,"Bruggeman",rotation=90,ha="right",va="center",color=INK2,fontsize=6.5); ax.text(3.95,yy+4,e,ha="right",va="center",fontsize=9,weight="bold"); yy-=.7
ax.set_yticks([t[0] for t in tk],[t[1] for t in tk],fontsize=7); ax.grid(axis="y",visible=False); ax.set_xlim(1.2,4); ax.set_xlabel("Through-plane tortuosity factor τ = ε / $K_{tp}$"); save(f,"fig3_published")
# Fig 4 K-eps
f,ax=plt.subplots(figsize=(4.6,3.2)); e_=np.linspace(.30,.58,100); ax.plot(e_,e_**1.5,c=INK,lw=1.5,ls="--"); ax.text(.415,.415**1.5+.013,"Bruggeman, β = 1.5",rotation=33,ha="center",va="bottom",fontsize=7.5)
B=C5["beta|126"]["beta"]
for e in PAIRS:
    P=locs(e); ax.scatter([p["eps"] for p in P],[p["K"] for p in P],c=COL[e],marker=MK[e],s=28,ec="white",lw=.6,label=f"{e}, β = {B[e]:.2f}",zorder=3); r=np.linspace(min(p["eps"] for p in P)-.01,max(p["eps"] for p in P)+.01,20); ax.plot(r,r**B[e],c=COL[e],lw=1.5)
ax.set_xlabel("Porosity ε of the sub-volume"); ax.set_ylabel("Through-plane factor $K_{tp}$ = $D_{eff}$ / $D$"); ax.legend(fontsize=7.5,loc="upper left"); save(f,"fig4_beta")
# Fig 5 DFN
M=J("c4b_main")["summary"]; W=J("c4b_sweep")["summary"]; S2=J("c4b_second")["summary"]
P=[(1,M["1-CAL primary|1C"]),(2,M["1-CAL primary|2C"])]+[(c,W[f"EXPL 1-CAL 75.6um|{k}C"]) for c,k in ((2.25,"2.25"),(2.5,"2.5"),(2.75,"2.75"),(3,"3"),(3.5,"3.5"))]+[(4,M["1-CAL primary|4C"])]
f,ax=plt.subplots(1,2,figsize=(7.0,2.8)); c=[p[0] for p in P]
ax[0].plot(c,[p[1]["frac_brug"] for p in P],c=INK2,ls="--",marker="D",ms=4,lw=1.5,label="Bruggeman, β = 1.5"); ax[0].plot(c,[p[1]["frac_puma"] for p in P],c=COL["1-CAL"],marker="o",ms=4.5,lw=1.5,label="Tomography $K_{tp}$"); ax[0].legend(fontsize=7.5); ax[0].set_ylabel("Delivered / nominal capacity"); ax[0].set_ylim(0,1.22)
d=np.array([[100*p[1][k] for k in ("deficit","lo","hi")] for p in P]); ex=np.array([x not in (1,2,4) for x in c]); c=np.array(c)
ax[1].plot(c,d[:,0],c=COL["1-CAL"],lw=1.2,zorder=1)
for m,fc,l in ((~ex,COL["1-CAL"],"Pre-specified rates"),(ex,"white","Exploratory rates")): ax[1].errorbar(c[m],d[m,0],yerr=[d[m,0]-d[m,1],d[m,2]-d[m,0]],fmt="o",ms=5,mfc=fc,mec=COL["1-CAL"],ecolor=COL["1-CAL"],elinewidth=1,capsize=2,label=l)
ax[1].axhline(5,c=INK2,lw=.8,ls=":"); ax[1].text(4.05,6,"5 % criterion (applied at 2C)",ha="right",color=INK2,fontsize=7); ax[1].legend(fontsize=7.5,loc="upper left"); ax[1].set_ylabel("Capacity deficit [%]")
for a,t in zip(ax,"ab"): a.set_xlabel("C-rate (nominal capacity)"); a.set_title(f"({t})",loc="left",fontsize=9)
save(f,"fig5_dfn")
# graphical abstract
f,ax=plt.subplots(1,3,figsize=(10,3.9),gridspec_kw=dict(width_ratios=(1,1,1.15))); mpl.rcParams["font.size"]=11
v=load("cal1_T_w001"); ax[0].imshow(v[:,:,v.shape[2]//2],cmap=cm,vmin=0,vmax=2,interpolation="nearest"); ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].grid(False); ax[0].set_title("Tomography of a calendered\nNMC532 cathode",fontsize=12)
K=np.mean([p["K"] for p in locs("1-CAL")]); Kb=np.mean([p["eps"]**1.5 for p in locs("1-CAL")]); bb=ax[1].bar(["Tomography","Bruggeman 1.5"],[K,Kb],width=.5,color=[COL["1-CAL"],"#9c9c9c"]); ax[1].set_title("Bruggeman overestimates\nthrough-plane transport",fontsize=12); ax[1].bar_label(bb,fmt="%.3f",padding=3,fontsize=11); ax[1].set_ylabel("$D_{eff}$ / $D$",fontsize=11); ax[1].tick_params(labelsize=11); ax[1].grid(axis="x",visible=False); ax[1].set_ylim(0,.25)
ax[2].plot(c,d[:,0],c=COL["1-CAL"],marker="o",ms=6,lw=2); ax[2].set_title("Capacity is lost only once\nthe electrolyte depletes",fontsize=12); ax[2].set_xlabel("C-rate",fontsize=11); ax[2].set_ylabel("Capacity deficit [%]",fontsize=11); ax[2].tick_params(labelsize=11); save(f,"graphical_abstract")
# numbers
R=[json.loads(l) for l in open(R1/"results/c2_tomo.jsonl")]
for s in SETS:
    n=C5[f"{s}|126"]; N[s]=dict(eps=n["eps"],tau=n["tau"],aniso_K=float(np.mean(n["K"][1:])/n["K"][0])); T=np.mean([r["K"] for r in R if r["set"]==s and r["n"]==126],0); w,v_=np.linalg.eigh((T+T.T)/2); N[s]["smallest_eigenvalue_vs_Ktp_pct"]=float(100*(1-w[0]/T[0,0])); N[s]["max_offdiag_pct_of_Ktp"]=float(100*abs(T-np.diag(np.diag(T))).max()/T[0,0])
for e in PAIRS: P_=locs(e); k=np.array([p["K"] for p in P_]); b=np.array([p["eps"] for p in P_])**1.5; N[e]=dict(eps=float(np.mean([p["eps"] for p in P_])),am=float(np.mean([p["am"] for p in P_])),K=float(k.mean()),Kbrug=float(b.mean()),ratio_of_means=float(b.mean()/k.mean()),exp_mean_ln_bias=float(np.exp(np.mean(np.log(b/k)))),ratio_min=float((b/k).min()),ratio_max=float((b/k).max()),tau_loc=[float(p["eps"]/p["K"]) for p in P_])
q=J("c4b_main")["runs"]["1-CAL primary|1|0|puma"]["q_nom"]; A=.065*1.58; N["cell"]=dict(q_nom_Ah=q,area_m2=A,i_1C_A_m2=q/A,areal_capacity_mAh_cm2=q/A/10,Lcap_um=75.6*.665/N["1-CAL"]["am"],neg_thickness_scale_129=N["1-CAL"]["am"]*129/(.665*75.6))
r=J("c4b_main")["runs"]; N["per_location_2C_pct"]=[100*(1-r[f"1-CAL primary|2|{i}|puma"]["Q"]/r[f"1-CAL primary|2|{i}|brug"]["Q"]) for i in range(8)]
(R1/"results/r1_numbers.json").write_text(json.dumps(N,indent=1)); print(json.dumps(N,indent=None))
