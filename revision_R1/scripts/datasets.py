"""Nine CBD reconstructions of three electrodes. Loaded so that axis 0 = through-plane (scripts/c0_axis.py)."""
from pathlib import Path
import numpy as np, tifffile
R1=Path(__file__).resolve().parents[1]; D=next((p/"data" for p in R1.parents if (p/"data").is_dir()),R1.parent/"data"); T=next(D.glob("Toda*"),D/"Toda"); N=D/"nrel_battery_microstructures"; VOX=0.398
# name: (path, electrode, CBD model, through-plane axis in file)
SETS={
 "cal1_T_w001":(T/"nmc-1-cal-withcbd-w001-binarized.tif","1-CAL","w0.01",2),
 "cal1_T_w099":(T/"nmc-1-cal-withcbd-w099-binarized.tif","1-CAL","w0.99",2),
 "cal1_N_w0001":(N/"nmc-1-cal_generatedCBD_Energy_w0.001.tif","1-CAL","w0.001",0),
 "cal1_N_w0999":(N/"nmc-1-cal_generatedCBD_Energy_w0.999.tif","1-CAL","w0.999",0),
 "cal1_N_bridge":(N/"nmc-1-cal_generatedCBD_bridge.tif","1-CAL","bridge",0),
 "uncal1_w001":(T/"nmc-1-uncal-withcbd-w001-binarized.tif","1-UNCAL","w0.01",2),
 "uncal1_w099":(T/"nmc-1-uncal-withcbd-w099-binarized.tif","1-UNCAL","w0.99",2),
 "uncal2_w001":(T/"nmc-2-uncal-withcbd-w001-binarized.tif","2-UNCAL","w0.01",0),
 "uncal2_w099":(T/"nmc-2-uncal-withcbd-w099-binarized.tif","2-UNCAL","w0.99",0)}
RECIPE={"1-CAL":(.368,.493,.139),"1-UNCAL":(.491,.397,.112),"2-UNCAL":(.518,.376,.106)}
def load(name):
    p,e,c,ax=SETS[name]; v=tifffile.imread(p); u=np.unique(v); o=np.zeros(v.shape,np.uint8)
    for i,x in enumerate(u): o[v==x]=i
    return np.moveaxis(o,ax,0)
