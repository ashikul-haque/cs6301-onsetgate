"""E26: is the zero an artifact of exact slot matching?

The simulator quantizes time at 17.07 ms and the onset predicate requires an exact slot match. A
deployed receiver measures burst starts from baseband with some tolerance, so it would admit a
candidate whose hop time falls anywhere inside a window. This widens every observed onset to +/-k
slots before the unmodified admission rule runs, which is strictly more permissive than exact
matching and therefore upper-bounds what a continuous-time receiver with a +/-k*17.07 ms tolerance
would accept. The measured over-the-air onset error is 0.19 to 0.55 ms, far inside one slot, so
+/-1 slot is already a generous stand-in.

Driver codebook, DR8, one 35-OBW grid, D=100.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
assert L.SEQS.shape[0] == 384, L.SEQS.shape
import E1_mechanism_ablation as E1
from lrfhss_sim import Scenario, DR8

_orig = E1.observe

def widened(k):
    def obs(scn, rng, cfo_sigma):
        o, p, n = _orig(scn, rng, cfo_sigma)
        if k == 0:
            return o, p, n
        o2, p2, n2 = dict(o), dict(p), dict(n)
        for (t, c), v in o.items():
            for d in range(-k, k + 1):
                if d == 0:
                    continue
                key = (t + d, c)
                if key not in o2:
                    o2[key] = list(v); p2[key] = list(p[(t, c)]); n2[key] = n[(t, c)]
        return o2, p2, n2
    return obs

NS = 3
out = {}
print("E26  onset tolerance, driver codebook, D=100, 3 seeds", flush=True)
print(f"{'load':>6} {'tolerance':>10} {'onset PDR':>10} {'onset FP':>9}", flush=True)
for nf in (800, 2500):
    for k in (0, 1, 2):
        E1.observe = widened(k)
        pdr, fp = [], []
        for s in range(NS):
            scn = Scenario(nf, cfg=DR8, horizon_s=102.4,
                           rng=np.random.default_rng(41 + nf + 1000 * s))
            r = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="none")
            pdr.append(r["pdr"]); fp.append(r["fp"])
        lbl = "exact" if k == 0 else f"+/-{k} slot ({k*17.07:.0f} ms)"
        print(f"{nf:>6} {lbl:>10} {np.mean(pdr):>10.4f} {np.mean(fp):>9.1f}", flush=True)
        out[f"{nf}_k{k}"] = dict(pdr=float(np.mean(pdr)), fp=float(np.mean(fp)))
E1.observe = _orig
json.dump(out, open("E26_onset_tolerance.json", "w"), indent=1)
print("\nwrote E26_onset_tolerance.json", flush=True)
