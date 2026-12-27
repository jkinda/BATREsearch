"""Feasibility only: does the Chen2020 DFN solve at 1C/2C/4C with DEFAULT parameters, and how fast?
No PUMA or fitted-Bruggeman value is used here, so no comparison result is seen."""
import os, time
os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
t = time.time()
import pybamm
print(f"import {time.time()-t:.0f}s, pybamm {pybamm.__version__}", flush=True)
for cr in (1, 2, 4):
    t = time.time()
    try:
        s = pybamm.Simulation(pybamm.lithium_ion.DFN(), parameter_values=pybamm.ParameterValues("Chen2020"), C_rate=cr).solve([0, 1.1*3600/cr])
        ce = s["Electrolyte concentration [mol.m-3]"].entries
        print(f"{cr}C ok {time.time()-t:.0f}s: Q={s['Discharge capacity [A.h]'].entries[-1]:.3f} Ah, V_end={s['Terminal voltage [V]'].entries[-1]:.3f}, stop={s.termination}, "
              f"min c_e neg/pos side = {ce[:ce.shape[0]//3].min():.0f}/{ce[-ce.shape[0]//3:].min():.0f}", flush=True)
    except Exception as e:
        print(f"{cr}C FAILED {time.time()-t:.0f}s: {e!r}"[:400], flush=True)
