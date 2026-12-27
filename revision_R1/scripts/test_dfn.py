import sys,time; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
from dfn import run,pybamm
print([v for v in pybamm.lithium_ion.DFN().variables.keys() if "transport efficiency" in v][:12],flush=True)
t=time.time(); r=run(1,.335,.335**1.5,.665); print("Chen2020 baseline 1C (expect 4.938 from smoke test):",r,round(time.time()-t,1),flush=True)
assert abs(r["Q"]-4.938)<.01
r=run(.1,.36,.15,.5); print("imposed K .15 ->",r); assert abs(r["K_model"]-.15)<1e-6; print("PASS")
