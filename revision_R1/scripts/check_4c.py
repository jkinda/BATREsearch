"""Recompute the 4C transport-limit numbers.

Reads only the frozen submitted files; imports the submitted reduced model unchanged.
Output: revision_R1/results/check_4c.json (and stdout). Run: python check_4c.py
"""
import csv, json, math, sys
from pathlib import Path

R1 = Path(__file__).resolve().parents[1]
FROZEN = R1 / "00_submitted_frozen"
sys.path.insert(0, str(FROZEN / "code"))
sys.dont_write_bytecode = True
from battery_model_coupling import (FARADAY as F, GAS_CONSTANT as R, TEMPERATURE_K as T,
                                    bruggeman_effective_properties, simulate_rate_response)

L, Q, C0, CR = 75e-6, 35.0, 1000.0, 4.0      # defaults of simulate_rate_response
SHORT = {"random_particle_packing": "random", "calendered_compressed": "calendered", "graded_porosity": "graded"}
classes = json.loads((FROZEN / "results/realistic_electrode_class_comparison.json").read_text("utf-8"))["classes"]
seeds = json.loads((FROZEN / "results/realistic_electrode_class_per_seed.json").read_text("utf-8"))
stored = {(r["electrode_class"], r["model"][:4], float(r["c_rate"])): r for r in
          csv.DictReader(open(FROZEN / "results/battery_model_class_coupling.csv", encoding="utf-8"))}

# Printed in the submitted manuscript, Tables 3 and 5: (j/jL, lim C-rate, D, jL)
MS = {("random","PUMA"):(.21,1.085,2.952e-11,37.98), ("random","Brug"):(.12,1.895,5.166e-11,66.46),
      ("calendered","PUMA"):(.32,.708,1.926e-11,24.78), ("calendered","Brug"):(.15,1.525,4.109e-11,52.86),
      ("graded","PUMA"):(.28,.809,2.201e-11,28.32), ("graded","Brug"):(.12,1.980,5.136e-11,66.07)}
# Values given in the revision brief: (true j/jL, jL, D); None = not given
BR = {("random","PUMA"):(3.69,None,None), ("random","Brug"):(2.11,66.31,5.154e-11),
      ("calendered","PUMA"):(5.65,None,None), ("calendered","Brug"):(2.62,53.38,4.150e-11),
      ("graded","PUMA"):(4.95,None,None), ("graded","Brug"):(2.02,69.29,5.386e-11)}

def props(c):
    puma = {k: c[k] for k in ("D_eff_z_m2_s","kappa_eff_z_S_m","sigma_eff_z_S_m","lambda_eff_z_W_m_K")}
    brug = bruggeman_effective_properties(c["pore_fraction"], solid_conductivity=c["sigma_eff_z_S_m"],
                                          thermal_conductivity=c["lambda_eff_z_W_m_K"])
    return {"PUMA": puma, "Brug": brug}

out = {"parameters": dict(L_m=L, Q_Ah_m2=Q, c0=C0, C_rate=CR, j_4C=CR*Q, factor=3600*Q/(F*C0*L))}
print(f"j(4C) = {CR*Q:.0f} A/m2 ; j/jL = {3600*Q/(F*C0*L):.3f} * Pi_c\n")
print(f"{'case':17}{'D_eff,z':>11}{'jL':>7}{'jL(ms)':>8}{'limC':>7}{'Pi_c':>7}{'ms j/jL':>8}{'TRUE j/jL':>10}{'brief':>7}{'diff?':>7}")
rows = []; pr = {}
for c in classes:
    k = SHORT[c["class"]]; pr[k] = props(c)
    for m, p in pr[k].items():
        D = p["D_eff_z_m2_s"]; jL = F*D*C0/L; s = simulate_rate_response(p, CR)
        r = dict(cls=k, model=m, D=D, jL=jL, lim_C=jL/Q, Pi_c=L**2/D/(3600/CR), true_ratio=CR*Q/jL,
                 loss=s["voltage_loss_V"], ionic=s["electrolyte_ohmic_loss_V"], solid=s["solid_ohmic_loss_V"],
                 kinetic=s["kinetic_loss_V"], conc=s["concentration_loss_V"])
        st = stored[(c["class"], m, CR)]
        assert math.isclose(r["loss"], float(st["voltage_loss_V"]), rel_tol=1e-9), "stored result differs"
        assert math.isclose(r["lim_C"], float(st["limiting_c_rate"]), rel_tol=1e-9)
        ms, br = MS[k, m], BR[k, m]
        r["matches_brief"] = (abs(r["true_ratio"]-br[0]) <= .0051 and (br[1] is None or abs(jL-br[1]) <= .0051)
                              and (br[2] is None or abs(D-br[2]) <= .00051e-11))
        r["ms_equals_Pi_c"] = abs(round(r["Pi_c"], 2) - ms[0]) < 1e-9
        rows.append(r)
        print(f"{k+' '+m:17}{D:11.3e}{jL:7.2f}{ms[3]:8.2f}{r['lim_C']:7.3f}{r['Pi_c']:7.3f}{ms[0]:8.2f}{r['true_ratio']:10.2f}{br[0]:7.2f}{'' if r['matches_brief'] else 'DIFF':>7}")
out["table"] = rows
print("\nTable 3/5 'j/jL' equals Pi_c in every row:", all(r["ms_equals_Pi_c"] for r in rows))

print("\n4C loss budget actually computed by the submitted code [V]")
print(f"{'case':17}{'ionic':>8}{'solid':>8}{'kinetic':>8}{'conc':>8}{'total':>8}{'ionic %':>8}")
for r in rows:
    print(f"{r['cls']+' '+r['model']:17}{r['ionic']:8.4f}{r['solid']:8.4f}{r['kinetic']:8.4f}{r['conc']:8.4f}{r['loss']:8.4f}{100*r['ionic']/r['loss']:8.1f}")

print("\nLoss ratio PUMA/Bruggeman by C-rate (reduced model)")
out["loss_ratio"] = {}
for k, p in pr.items():
    v = {cr: simulate_rate_response(p["PUMA"], cr)["voltage_loss_V"]/simulate_rate_response(p["Brug"], cr)["voltage_loss_V"] for cr in (.5,1,2,4)}
    out["loss_ratio"][k] = v; print(f"  {k:11}", {a: round(b, 3) for a, b in v.items()}, " kappa ratio", round(p["Brug"]["kappa_eff_z_S_m"]/p["PUMA"]["kappa_eff_z_S_m"], 3))

print("\nEq. (7) as printed, ln(1 - j/jL), at 4C: argument (must be > 0)")
print("  ", {r["cls"]+" "+r["model"]: round(1-r["true_ratio"], 2) for r in rows})

print("\nBinary-electrolyte limit jL2 = 2 F D c0 / ((1-t+) L): j/jL2 at 4C")
print(f"{'t+':>8}" + "".join(f"{r['cls'][:6]+' '+r['model']:>13}" for r in rows))
out["binary"] = {}
for t in (.20,.2594,.30,.38,.45):
    v = [r["true_ratio"]*(1-t)/2 for r in rows]; out["binary"][t] = v
    print(f"{t:8.4f}" + "".join(f"{x:13.2f}" for x in v) + ("  <- Chen2020 t+" if t == .2594 else "  <- brief" if t == .38 else ""))
cal = {r["model"]: r for r in rows if r["cls"] == "calendered"}
out["t_plus_crossover_calendered_brug"] = 1 - 2/cal["Brug"]["true_ratio"]
print(f"  calendered Bruggeman is below the limit only if t+ > {out['t_plus_crossover_calendered_brug']:.3f} (at D_bulk = 2.6e-10)")
dcrit = 2.6e-10*cal["Brug"]["true_ratio"]*(1-.2594)/2
out["D_bulk_crit_t_0p2594"] = dcrit
print(f"  with t+ = 0.2594 it needs D_bulk > {dcrit:.2e} m2/s")
# Nyman et al. (2008) fit at 1 M, copied from PyBaMM 26.6 Chen2020.py (importing pybamm is slow here)
d = 8.794e-11 - 3.972e-10 + 4.862e-10; out["Chen2020_De_1M"] = d
print(f"  Chen2020/Nyman D_e(1 M) = {d:.3e} -> calendered j/jL2: PUMA {cal['PUMA']['true_ratio']*(1-.2594)/2*2.6e-10/d:.2f}, Bruggeman {cal['Brug']['true_ratio']*(1-.2594)/2*2.6e-10/d:.2f}")

print("\nCalendered, seed by seed (4 converged seeds)")
out["per_seed"] = []
for s in seeds["calendered_compressed"]:
    p = props(s); a, b = (simulate_rate_response(p[m], CR)["voltage_loss_V"] for m in ("PUMA","Brug"))
    q = dict(seed=s["seed"], tau_z=s["tortuosity_z"], jratio=CR*Q/(F*s["D_eff_z_m2_s"]*C0/L), loss_ratio=a/b,
             D_over=p["Brug"]["D_eff_z_m2_s"]/s["D_eff_z_m2_s"])
    out["per_seed"].append(q); print("  ", {x: round(y, 2) for x, y in q.items()})
(R1/"results/check_4c.json").write_text(json.dumps(out, indent=2), "utf-8")
