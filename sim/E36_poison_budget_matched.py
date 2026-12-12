"""E25: does occupancy poisoning have a regime where it actually denies service?

On the driver's codebook at D=100 the attack costs the published receiver 2.8% of its delivery,
which is not a threat. But D=100 barely binds at 800 offered frames, so the phantoms consume a
budget that had slack. This sweeps the budget down to where it binds and asks whether the attack
bites there.

Driver codebook, 800 real frames, DR8, one 35-OBW grid, 3 matched seeds.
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

NS = 10
out = {}
print("E36  poisoning vs demodulator budget, driver codebook, 800 frames, 3 seeds", flush=True)
print(f"{'D':>5} {'hdr benign':>11} {'hdr attacked':>13} {'loss':>8} | {'onset benign':>13} "
      f"{'onset attacked':>15} {'loss':>8}", flush=True)
raw = {}
for D in (8, 16, 32, 64, 100):
    t = time.time(); row = {}
    for npn in (0, 1200):
        hd, on = [], []
        for s in range(NS):
            scn = Scenario(800, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + 800 + 1000 * s))
            if npn:
                jam_phantom(scn, npn, rng=np.random.default_rng(78 + s))
            b, _, _, _ = scn.pdr_headerless(n_demod=D)
            r0 = E1.recover(scn, D, np.random.default_rng(9 + s), mode="none")
            hd.append(b); on.append(r0["pdr"])
        row[npn] = (float(np.mean(hd)), float(np.mean(on)))
        raw.setdefault(str(D), {})[str(npn)] = dict(hdr=[float(x) for x in hd], onset=[float(x) for x in on])
    hb, ob = row[0]; ha, oa = row[1200]
    hl = 100 * (hb - ha) / hb if hb > 0 else 0.0
    ol = 100 * (ob - oa) / ob if ob > 0 else 0.0
    print(f"{D:>5} {hb:>11.4f} {ha:>13.4f} {hl:>7.1f}% | {ob:>13.4f} {oa:>15.4f} {ol:>7.1f}%   "
          f"({time.time()-t:.0f}s)", flush=True)
    out[str(D)] = dict(hdr_benign=hb, hdr_attacked=ha, hdr_loss_pct=hl,
                       onset_benign=ob, onset_attacked=oa, onset_loss_pct=ol)
out["_per_seed"] = raw
for D in (8, 16, 32, 64, 100):
    for arm in ("hdr", "onset"):
        b = np.array(raw[str(D)]["0"][arm]); a = np.array(raw[str(D)]["1200"][arm])
        loss = 100.0 * (b - a) / np.where(b > 0, b, 1.0)
        hw = 2.262 * loss.std(ddof=1) / np.sqrt(len(loss))
        out[str(D)][f"{arm}_loss_pct_hw"] = float(hw)
        print(f"  D={D:>3} {arm:>5} loss {loss.mean():+6.2f}% +- {hw:5.2f}", flush=True)
json.dump(out, open("E36_poison_budget_matched.json", "w"), indent=1)
print("\nwrote E36_poison_budget_matched.json", flush=True)
