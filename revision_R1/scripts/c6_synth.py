"""C6/C8: submitted synthetic classes on new seeds (none used in the submitted paper), 20 at 32^3 and 10 at 64^3, all three directions.
Same generators; the particle score is computed with separable 1D Gaussians (checked identical to the submitted code).
At 64^3 the particle count is scaled by 8 so particle size and number density are unchanged."""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, json; sys.dont_write_bytecode = True
from pathlib import Path; from multiprocessing import Pool
import numpy as np
R1 = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R1/"scripts"), str(R1/"00_submitted_frozen/code")]
import electrode_microstructures as em
from fvtau import column

def fast_random(size, seed, count, rr=(2.2, 5.2), porosity=.34, cbd=.12):
    rng = np.random.default_rng(seed); g = [np.empty((count, n)) for n in size]
    for p in range(count):
        c = [rng.uniform(0, n-1) for n in size]; r = rng.uniform(*rr)
        for a, n in enumerate(size):
            d = np.abs(np.arange(n)-c[a]); d = np.minimum(d, n-d); g[a][p] = np.exp(-d**2/(2*r*r))
    s = np.einsum("pi,pj,pk->ijk", *g, optimize=True)
    return em._phase_from_score(s+.22*em._smooth(rng.normal(size=size), steps=2), porosity=porosity, cbd_fraction=cbd)

def one(t):
    n, seed = t; size = (n,)*3; rnd = fast_random(size, seed, 55*(n//32)**3); out = []
    for name, v in (("random", rnd), ("calendered", em.generate_calendered_electrode(rnd, .25, seed+1)), ("graded", em.generate_graded_porosity_electrode(size=size, seed=seed+2))):
        C = [column(v == 0, d) for d in range(3)]     # submitted convention: z = axis 2 = through-plane
        out.append(dict(cls=name, n=n, seed=seed, eps=float((v == 0).mean()), K=[c.tolist() for c, _ in C], connected=[i["connected"] for _, i in C], accessible=[i["accessible"] for _, i in C]))
    return out

if __name__ == "__main__":
    a = em.generate_random_particle_electrode(size=(32,)*3, seed=21); b = fast_random((32,)*3, 21, 55)
    print("identical voxels to submitted generator:", float((a == b).mean()), flush=True); assert (a == b).mean() > .9999
    jobs = [(32, 10000+10*i) for i in range(20)]+[(64, 20000+10*i) for i in range(10)]
    with Pool(2) as p: res = [r for x in p.imap(one, jobs) for r in x]
    (R1/"results/c6_synth.json").write_text(json.dumps(res))
    for c in ("random", "calendered", "graded"):
        for n in (32, 64):
            R = [r for r in res if r["cls"] == c and r["n"] == n]; K = np.array([[r["K"][d][d] for d in range(3)] for r in R]); e = np.array([r["eps"] for r in R])
            with np.errstate(divide="ignore"): tau = e[:, None]/K
            print(c, n, "N", len(R), "eps %.3f" % e.mean(), "blocked per dir", (K == 0).sum(0), "median tau xyz", np.median(tau, 0).round(2), "eps/mean(K)", (e.mean()/K.mean(0)).round(2), "K mean", K.mean(0).round(4), "K sd", K.std(0, ddof=1).round(4), flush=True)
