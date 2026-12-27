"""Pore-diffusion solver with PUMA's discretisation (voxel-centred finite volumes, end voxel layers held at 0 and 1,
symmetric sides) but restricted to the percolating pore cluster and solved by multigrid-preconditioned CG.
Returns column d of D_eff/D_bulk (diagonal and off-diagonal terms) or zeros if the pore space does not connect."""
import numpy as np, scipy.sparse as sp
from scipy import ndimage
from scipy.sparse.linalg import cg
import pyamg

def column(pore, d, rtol=1e-6):
    p=np.moveaxis(np.asarray(pore,bool),d,0); L=p.shape[0]; A=p.shape[1]*p.shape[2]
    lab,_=ndimage.label(p); keep=np.intersect1d(lab[0],lab[-1]); keep=keep[keep>0]
    info=dict(connected=bool(keep.size),porosity=float(p.mean()))
    if not keep.size: return np.zeros(3),dict(info,accessible=0.0,flux_imbalance=0.0,iters=0)
    m=np.isin(lab,keep); info["accessible"]=float(m.sum()/p.sum())
    idx=-np.ones(p.shape,np.int64); n=int(m.sum()); idx[m]=np.arange(n)
    lay=np.broadcast_to(np.arange(L)[:,None,None],p.shape)[m]
    faces=[]
    for a in range(3):
        s0=[slice(None)]*3; s1=[slice(None)]*3; s0[a]=slice(None,-1); s1[a]=slice(1,None)
        i,j=idx[tuple(s0)].ravel(),idx[tuple(s1)].ravel(); k=(i>=0)&(j>=0); faces.append((i[k],j[k]))
    I=np.concatenate([f[0] for f in faces]); J=np.concatenate([f[1] for f in faces]); w=np.ones(I.size)
    W=sp.coo_matrix((np.r_[w,w],(np.r_[I,J],np.r_[J,I])),shape=(n,n)).tocsr()
    G=sp.diags(np.asarray(W.sum(1)).ravel())-W; G=G.tocsr()
    fix=(lay==0)|(lay==L-1); free=np.flatnonzero(~fix); x=lay/(L-1.0); x[fix]=(lay[fix]==L-1)
    K=G[free][:,free].tocsr(); b=-G[free][:,np.flatnonzero(fix)]@x[fix]
    K.indices=K.indices.astype(np.int32); K.indptr=K.indptr.astype(np.int32)
    ml=pyamg.smoothed_aggregation_solver(K,max_coarse=500); it=[0]
    y,flag=cg(K,b,x0=x[free],rtol=rtol,atol=0,maxiter=500,M=ml.aspreconditioner(),callback=lambda _:it.__setitem__(0,it[0]+1))
    if flag: raise RuntimeError(f"CG did not converge ({flag})")
    x[free]=y
    fl=[x[j]-x[i] for i,j in faces]
    per=np.bincount(lay[faces[0][0]],fl[0],minlength=L-1)      # through-flux per layer interface
    grad=1.0/(L-1)
    main=per.mean()/A/grad; t1=fl[1].sum()/(L*A)/grad; t2=fl[2].sum()/(L*A)/grad
    col=np.zeros(3); o=[a for a in range(3) if a!=d]; col[d]=main; col[o[0]]=t1; col[o[1]]=t2
    info.update(flux_imbalance=float(np.ptp(per)/per.mean()),iters=it[0]); return col,info
