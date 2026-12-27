"""C7: test the submitted GPR on independent microstructures.
Training: the submitted data and submitted training code, unchanged. Test: 40 new designs from the same design space
(new Latin-hypercube seed 777, new microstructure seeds from 5000), labelled with the submitted PUMA pipeline (5 seeds, z means).
Usage: c7_gpr.py label <part> <nparts>  |  c7_gpr.py score"""
import os; os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import sys, json, math, io, contextlib, warnings
sys.dont_write_bytecode = True; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
R1 = Path(__file__).resolve().parents[1]; F = R1/"00_submitted_frozen"; sys.path.insert(0, str(F/"code"))
import run_expanded_surrogate_study as ex
OUT = R1/"results"; N = 40

def cases():
    ex.LHS_RNG_SEED = 777; ex.LHS_BASE_SEED = 5000
    c = ex.make_lhs_cases(N)
    for x in c: x["case"] = "test_" + x["case"][4:]
    return c

if sys.argv[1] == "label":
    part, nparts = int(sys.argv[2]), int(sys.argv[3])
    from run_realistic_electrode_study import load_battery_namespace
    with contextlib.redirect_stdout(io.StringIO()):
        fn = load_battery_namespace()["compute_battery_microstructure_metrics_puma"]
    with (OUT/f"c7_test_cases_{part}.jsonl").open("w") as f:
        for i, c in enumerate(cases()):
            if i % nparts != part: continue
            try:
                with contextlib.redirect_stdout(io.StringIO()): row = ex.run_case_with_seeds(c, fn)
            except Exception as e: row = dict(c, error=repr(e))
            f.write(json.dumps(row, default=float)+"\n"); f.flush(); print(i, row.get("error", "ok"), flush=True)
else:
    import run_surrogate_training as t
    t.EXPANDED_RESULTS = F/"results/expanded_surrogate_study.json"; t.MULTISEED_RESULTS = F/"results/parametric_multi_seed_results.json"
    ftr, ytr, mtr = t.load_training_rows()
    rows = [json.loads(l) for p in sorted(OUT.glob("c7_test_cases_*.jsonl")) for l in p.open()]
    bad = [r["case"] for r in rows if "error" in r]; rows = [r for r in rows if "error" not in r]
    tmp = OUT/"c7_test_cases_all.json"; tmp.write_text(json.dumps({"cases": rows})); t.EXPANDED_RESULTS = tmp
    fte, yte, mte = t.load_training_rows(); res = []
    print(f"train {len(ftr)}, test {len(fte)}, failed {bad}")
    for name in t.TARGET_COLUMNS:
        with contextlib.redirect_stdout(io.StringIO()): r = t.train_and_loo_one_target(name, ftr, ytr, mtr)
        k = [i for i, y in enumerate(yte) if not math.isnan(y[name])]
        y = np.array([yte[i][name] for i in k]); mu, sd = r["gpr_model"].predict_with_uncertainty([fte[i] for i in k])
        mu, sd = np.ravel(mu), np.ravel(sd); yt = np.log(y) if r["use_log"] else y
        r2 = lambda a, b: float(1-((a-b)**2).sum()/((a-a.mean())**2).sum())
        res.append(dict(target=name, n_train=r["n_train"], n_test=len(k), masked=len(yte)-len(k), loo_r2=t._loo_metrics(r)["r2"], loo_cov=r["coverage_95"],
            test_r2=r2(y, np.exp(mu) if r["use_log"] else mu), test_r2_log=r2(yt, mu) if r["use_log"] else None, test_cov95=float(np.mean(np.abs(yt-mu) <= 1.96*sd))))
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in res[-1].items()}, flush=True)
    (OUT/"c7_gpr.json").write_text(json.dumps(res, indent=1))
