"""E44 (W2): OnsetGate under the capture model, with onsets that a stronger burst can hide.

Public driver codebook, 800 frames in 102.4 s, one grid, D = 100, device power N(0, 3 dB).
Decoding: transcribed codec, a fragment survives an overlap when its SIR >= capture threshold.
Onset visibility: every onset seen, or a start more than 0 dB below the ongoing burst is not seen.
Receivers: OnsetGate (all hops need an onset) and OnsetGate tolerating up to 2 hops without one.
'Detected' is the delivery an ideal frame detector would get under the same decoding.
"""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import ct_core as C

H, NF, D, NS = 102.4, 800, 100, 3
M_MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 8
pids = [s for s in range(C.DRIVER.shape[0])]
out = {}
print(f"{'capture':>8} {'onsets':>8} {'ideal':>6} {'OG strict':>9} {'OG o-or-m':>9} {'false miss2':>11}")
for cap in (None, 6.0, 3.0, 0.0):
    for vis in (None, 0.0):
        r = {"ideal": [], "og": [], "og2": [], "f2": []}
        for s in range(NS):
            rng = np.random.default_rng(700 + s)
            air = C.Air(H, rng)
            for i in range(NF):
                sq = int(rng.integers(0, C.DRIVER.shape[0]))
                air.add_frame(rng.uniform(0, H - C.FRAME_S), sq, C.DRIVER[sq], rng.normal(0, 3))
            air.finalize(onset_margin_db=vis)
            ok = C.decodable_codec(air, partial=False, capture_db=cap, rng=np.random.default_rng(s))
            r["ideal"].append(ok.mean())
            c0 = air.search(C.DRIVER, 2e-3)
            c2 = air.search_om(C.DRIVER, 2e-3, M_MIN)
            r["og"].append(C.deliver(air, c0, pids, D, 2e-3, ok)[0] / NF)
            n2, f2, _ = C.deliver(air, c2, pids, D, 2e-3, ok)
            r["og2"].append(n2 / NF); r["f2"].append(f2)
        m = {k: float(np.mean(v)) for k, v in r.items()}
        print(f"{str(cap):>8} {('all' if vis is None else 'masked'):>8} {m['ideal']:>6.3f} {m['og']:>9.3f} {m['og2']:>9.3f} {m['f2']:>11.1f}", flush=True)
        out[f"{cap}|{vis}"] = m
json.dump(out, open(f"E44_capture_m{M_MIN}.json", "w"), indent=1)
