"""Solver validation against Usseglio-Viretta 2018 Table III column 'tau pore+CBD' (binder counted as pore): 8 x 126^3, through-plane."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); import numpy as np
from datasets import *; from fvtau import column
for s,pub in (("cal1_T_w001","1.81-1.87"),("uncal1_w001","1.45-1.48"),("uncal2_w001","1.42-1.43")):
    v=load(s)!=1; K=[];e=[]
    for a in (0,v.shape[0]-126):
        for b in (0,v.shape[1]-126):
            q=v[a:a+126,b:b+126,:126]; K.append(column(q,0)[0][0]); e.append(q.mean())
    print(SETS[s][1],"pore+CBD eps %.3f tau %.2f (4 locations %.2f-%.2f) published %s"%(np.mean(e),np.mean(e)/np.mean(K),min(np.array(e)/K),max(np.array(e)/K),pub),flush=True)
