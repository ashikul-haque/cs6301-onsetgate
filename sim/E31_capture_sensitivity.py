"""E31: does the no-capture collision model carry the conclusions?

Every result in this paper uses the no-capture model of prior work: any burst sharing a cell with
another transmission is destroyed. That cuts two ways and the paper states both without resolving
them. It makes every delivery figure a lower bound, and it bars the adversary from cells that are
already busy, which makes borrowing artificially expensive and could be lending the codebook credit
the collision model earned.

This re-runs the two conclusions that could plausibly depend on it, at a range of capture
thresholds. capture_db is the signal-to-interference margin in dB a burst needs to survive; None is
the no-capture case the paper reports.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
assert L.SEQS.shape[0] == 384, L.SEQS.shape
import E1_mechanism_ablation as E1
from lrfhss_sim import Scenario, DR8, jam_phantom

NS = 3
out = {}
print("E31  capture-model sensitivity, driver codebook, 800 frames, D=100, 3 seeds", flush=True)
print(f"{'capture':>10} {'legacy':>8} {'hdrless':>8} {'+onset':>8} {'FPons':>7} "
      f"{'poison loss':>12}", flush=True)
for cap in (None, 6.0, 3.0, 0.0):
    t = time.time()
    lg, hd, on, fo, hd_a = [], [], [], [], []
    for s in range(NS):
        scn = Scenario(800, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(1041 + s))
        lg.append(scn.pdr_legacy(cap)[0])
        hd.append(scn.pdr_headerless(n_demod=100, capture_db=cap)[0])
        r0 = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="none")
        on.append(r0["pdr"]); fo.append(r0["fp"])
        sa = Scenario(800, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(1041 + s))
        jam_phantom(sa, 1200, rng=np.random.default_rng(78 + s))
        hd_a.append(sa.pdr_headerless(n_demod=100, capture_db=cap)[0])
    loss = 100 * (np.mean(hd) - np.mean(hd_a)) / max(np.mean(hd), 1e-9)
    lbl = "none" if cap is None else f"{cap:.0f} dB"
    print(f"{lbl:>10} {np.mean(lg):>8.4f} {np.mean(hd):>8.4f} {np.mean(on):>8.4f} "
          f"{np.mean(fo):>7.1f} {loss:>11.1f}%   ({time.time()-t:.0f}s)", flush=True)
    out[lbl] = dict(legacy=float(np.mean(lg)), hdr=float(np.mean(hd)),
                    fp_onset=float(np.mean(fo)), poison_loss_pct=float(loss))
out["_note"] = ("E1.recover takes no capture argument, so the onset delivery column was not comparable across "
                "rows and has been dropped. FP_onset is comparable: capture changes whether a burst decodes, not "
                "which cells are occupied, and the onset predicate reads occupancy and onsets.")
json.dump(out, open("E31_capture_sensitivity.json", "w"), indent=1)
print("\nwrote E31_capture_sensitivity.json", flush=True)
