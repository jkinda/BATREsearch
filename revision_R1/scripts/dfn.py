"""DFN helper: Chen2020 cell with the positive electrode's porosity, active fraction, thickness and transport factor K = D_eff/D imposed."""
import os; os.environ["PYBAMM_DISABLE_TELEMETRY"]="true"
import numpy as np, pybamm
pybamm.set_logging_level("ERROR"); _M={}
def run(C,eps,K,am,L=75.6e-6,neg_free=False,extra=None,npts=20,rtol=1e-6,opts=None):
    assert eps+am<=1 and 0<K<=1
    p=pybamm.ParameterValues("Chen2020"); Lr=p["Positive electrode thickness [m]"]; ar=p["Positive electrode active material volume fraction"]
    q=5.0*(am*L)/(ar*Lr)
    p.update({"Positive electrode porosity":eps,"Positive electrode active material volume fraction":am,"Positive electrode thickness [m]":L,
              "Positive electrode Bruggeman coefficient (electrolyte)":np.log(K)/np.log(eps),"Nominal cell capacity [A.h]":q,"Current function [A]":C*q})
    if L>Lr*1.01:   # keep the negative electrode from running out of lithium in thicker-cathode cases
        p["Negative electrode thickness [m]"]*= (am*L)/(ar*Lr) if (am*L)>(ar*Lr) else 1
    if neg_free: p["Negative electrode Bruggeman coefficient (electrolyte)"]=0.0
    if extra: p.update(extra)
    s=pybamm.Simulation(pybamm.lithium_ion.DFN(),parameter_values=p,solver=pybamm.IDAKLUSolver(rtol=rtol,atol=1e-6),
        var_pts={"x_n":npts,"x_s":npts,"x_p":npts,"r_n":npts,"r_p":npts}).solve([0,1.6*3600/C])
    ce=s["Electrolyte concentration [mol.m-3]"].entries; n=npts
    return dict(C=C,Q=float(s["Discharge capacity [A.h]"].entries[-1]),q_nom=q,frac=float(s["Discharge capacity [A.h]"].entries[-1]/q),
        K_model=float(np.ravel(s["X-averaged positive electrolyte transport efficiency"].entries)[0]),
        ce_neg=float(ce[:n].min()),ce_pos=float(ce[-n:].min()),stop=s.termination)
