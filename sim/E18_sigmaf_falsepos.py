"""E18: what the trajectory test is worth when the offset estimate is noisier.

The rest of the simulation runs the blind offset estimator at sigma_f = 20 Hz.
This sweeps sigma_f from 20 to 400 Hz on the cyclic-shift codebook, where the
trajectory test has work to do, and reports delivery and the false detection count.

  LRFHSS_CODEBOOK=testbed python3 E18_sigmaf_falsepos.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import lrfhss_sim as L
from lrfhss_sim import Scenario, DR8, jam_phantom

L.N_GRID = 1
L.N_OBW = 35
import E1_mechanism_ablation as E1

NSEED = 3
SIGMAS = (20.0, 40.0, 60.0, 89.5, 98.2, 150.0, 250.0, 400.0)
out = {}
for load, npn in ((1500, 0), (2500, 0), (800, 1200)):
    tag = "benign" if npn == 0 else "attackB"
    print(f"\n=== {load} frames, {tag} (onset-only FP is independent of sigma_f) ===", flush=True)
    print(f"{'sigma_f':>8} {'onset PDR':>10} {'sig PDR':>9} {'FP onset':>9} {'FP sig':>8} {'FP cut':>8}")
    for sf in SIGMAS:
        on, sg, fo, fs = [], [], [], []
        for s in range(NSEED):
            scn = Scenario(load, cfg=DR8, horizon_s=102.4,
                           rng=np.random.default_rng(41 + load + 1000 * s))
            if npn:
                jam_phantom(scn, npn, rng=np.random.default_rng(78 + s))
            r0 = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="none", cfo_sigma=sf)
            r1 = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="fit", cfo_sigma=sf)
            on.append(r0["pdr"]); sg.append(r1["pdr"])
            fo.append(r0["fp"]); fs.append(r1["fp"])
        mo, ms = np.mean(fo), np.mean(fs)
        print(f"{sf:>8.1f} {np.mean(on):>10.3f} {np.mean(sg):>9.3f} {mo:>9.0f} {ms:>8.1f} "
              f"{mo/max(ms,1e-9):>7.1f}x", flush=True)
        out[f"{load}_{tag}_sf{sf}"] = dict(onset=float(np.mean(on)), sig=float(np.mean(sg)),
                                           fp_onset=float(mo), fp_sig=float(ms),
                                           cut=float(mo/max(ms,1e-9)))
json.dump(out, open("E18_sigmaf_falsepos.json", "w"), indent=1)
print("\nwrote E18_sigmaf_falsepos.json")
