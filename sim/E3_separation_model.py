"""E3: closed-form prediction of the signature separation, checked against measurement.

Claim: fitting a line to H offsets and taking the RMS residual gives
    E[rho] ~= s * sqrt((H-2)/H)
where s is the standard deviation of the scatter around the fitted line. For a genuine
frame s = sigma_f (the CFO estimation error). For a candidate stitched from H unrelated
devices s = sqrt(sigma_W^2 + sigma_f^2), with sigma_W the standard deviation of the device
offset population. The separation ratio is therefore sigma_W / sigma_f, independent of H,
of the data rate, and of the load. This script checks the prediction numerically.
"""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import *
import t4_final_lib as T4

L.N_GRID = 1
L.N_OBW = 35
SIGMA_F = 20.0
PPM = 10.0
SIGMA_W = (2 * PPM * CARRIER_HZ / 1e6) / np.sqrt(12.0)     # uniform +-10 ppm at 868 MHz

out = {"sigma_f": SIGMA_F, "sigma_W": SIGMA_W}
print("=" * 88)
print("E3  SEPARATION MODEL vs MEASUREMENT")
print("=" * 88)
print(f"device offset population: uniform +-{PPM} ppm at {CARRIER_HZ/1e6:.0f} MHz "
      f"-> sigma_W = {SIGMA_W:.0f} Hz;  sigma_f = {SIGMA_F:.0f} Hz")
print(f"predicted separation ratio sigma_W/sigma_f = {SIGMA_W/SIGMA_F:.0f}x  (independent of H)")
print()
print(f"{'cfg':>5} {'H':>3} | {'genuine pred':>13} {'genuine meas':>13} | "
      f"{'mixture pred':>13} {'mixture meas':>13} | {'ratio pred':>11} {'ratio meas':>11}")

for cfg, name in ((DR8, "DR8"), (DR9, "DR9")):
    H = cfg.n_hdr + cfg.n_frag
    shrink = np.sqrt((H - 2) / H)
    pred_gen = SIGMA_F * shrink
    pred_mix = np.sqrt(SIGMA_W ** 2 + SIGMA_F ** 2) * shrink
    gen_res, mix_res = [], []
    for s in range(5):
        rng = np.random.default_rng(300 + s)
        scn = Scenario(600, cfg=cfg, horizon_s=102.4, rng=np.random.default_rng(300 + s))
        for f in scn.frames[:200]:
            ts = np.array(f.hdr_t + f.frag_t) * SLOT_MS / 1000.0
            cf = f.cfo + f.drift * ts + rng.normal(0, SIGMA_F, len(ts))
            A = np.vstack([np.ones_like(ts), ts]).T
            coef, *_ = np.linalg.lstsq(A, cf, rcond=None)
            gen_res.append(np.sqrt(np.mean((cf - A @ coef) ** 2)))
        for _ in range(200):
            ts = np.cumsum(rng.choice([HDR_SLOTS, FRAG_SLOTS], H)) * SLOT_MS / 1000.0
            devs = rng.choice(len(scn.frames), H)
            cf = np.array([scn.frames[d].cfo + scn.frames[d].drift * t
                           for d, t in zip(devs, ts)]) + rng.normal(0, SIGMA_F, H)
            A = np.vstack([np.ones_like(ts), ts]).T
            coef, *_ = np.linalg.lstsq(A, cf, rcond=None)
            mix_res.append(np.sqrt(np.mean((cf - A @ coef) ** 2)))
    g, m = float(np.mean(gen_res)), float(np.mean(mix_res))
    p95g = float(np.percentile(gen_res, 95))
    p05m = float(np.percentile(mix_res, 5))
    print(f"{name:>5} {H:>3} | {pred_gen:>13.1f} {g:>13.1f} | {pred_mix:>13.0f} {m:>13.0f} "
          f"| {pred_mix/pred_gen:>10.0f}x {m/g:>10.0f}x")
    print(f"{'':>5} {'':>3} |  95th pct genuine {p95g:.1f} Hz   5th pct mixture {p05m:.0f} Hz "
          f"-> distributions disjoint: {p95g < p05m}")
    out[name] = dict(H=H, pred_gen=pred_gen, meas_gen=g, pred_mix=pred_mix, meas_mix=m,
                     pred_ratio=pred_mix / pred_gen, meas_ratio=m / g,
                     p95_gen=p95g, p05_mix=p05m)

# ---- the model also predicts where the test breaks: ratio falls to ~3 -----------
print()
print("predicted separation ratio as the two scales approach each other:")
print(f"{'sigma_f (Hz)':>13} {'ratio':>8}   |  {'offset spread W (Hz)':>21} {'ratio':>8}")
for sf in (5, 20, 100, 400, 1000):
    print(f"{sf:>13} {SIGMA_W/sf:>7.1f}x", end="   |  ")
    W = {5: 17360, 20: 8680, 100: 868, 400: 173, 1000: 87}[sf]
    print(f"{W:>21} {(W/np.sqrt(12))/SIGMA_F:>7.1f}x")
out["breakdown"] = {str(sf): SIGMA_W / sf for sf in (5, 20, 100, 400, 1000)}
json.dump(out, open("E3_separation.json", "w"), indent=1)
print("\nwrote E3_separation.json")
