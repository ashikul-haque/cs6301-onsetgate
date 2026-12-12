"""E34: does occupancy poisoning survive the Early-Drop receiver of Maldonado et al.?

Reviewer B's objection: the paper's denial-of-service cost assumes "each false positive holds a
demodulator for a frame span before any CRC runs". Maldonado et al. add Early-Drop, which releases
the demodulator once collisions make the frame undecodable. A borrowed phantom is assembled from
collided ambient bursts, so Early-Drop plausibly frees the slot long before a frame span, and the
attack would reduce to coherent forging.

This runs the published admission rule with and without Early-Drop, benign and under poisoning, on
the driver's codebook, and reports what the attack costs each.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
import E1_mechanism_ablation as E1
from E2_stronger_baseline import admit
from lrfhss_sim import Scenario, DR8, jam_phantom

DRIVER = L.build_driver_sequences()
for m in (L, E1):
    for n, v in (('SEQS', DRIVER), ('N_SEQ', DRIVER.shape[0]), ('SEQ_LEN', DRIVER.shape[1])):
        setattr(m, n, v)

NS, NF, NPN = 10, 800, 1200
out = {}
print(f"E34  Early-Drop under poisoning, driver codebook, {NF} frames, {NS} seeds", flush=True)
print(f"{'policy':>12} {'D':>5} {'benign':>8} {'poisoned':>9} {'loss %':>8}", flush=True)
for policy in ("fcfs", "earlydrop", "onset"):
    for D in (8, 100):
        t = time.time(); ben, att = [], []
        for s in range(NS):
            for tag, npn in (("b", 0), ("a", NPN)):
                scn = Scenario(NF, cfg=DR8, horizon_s=102.4,
                               rng=np.random.default_rng(41 + NF + 1000 * s))
                if npn:
                    jam_phantom(scn, npn, rng=np.random.default_rng(78 + s))
                if policy == "onset":
                    pdr = E1.recover(scn, D, np.random.default_rng(9 + s), mode="none")["pdr"]
                else:
                    cands, _, _ = scn.headerless_candidates()
                    pdr, _ = admit(scn, cands, D, policy)
                (ben if tag == "b" else att).append(pdr)
        b, a = float(np.mean(ben)), float(np.mean(att))
        loss = 100.0 * (b - a) / b if b > 0 else 0.0
        out.setdefault("_per_seed", {})[f"{policy}_D{D}"] = dict(benign=ben, poisoned=att)
        print(f"{policy:>12} {D:>5} {b:>8.4f} {a:>9.4f} {loss:>7.1f}%  ({time.time()-t:.0f}s)",
              flush=True)
        out[f"{policy}_D{D}"] = dict(benign=b, poisoned=a, loss_pct=loss)
# paired onset - earlydrop, benign, 95% t interval
import numpy as _np
for D in (8, 100):
    o=_np.array(out["_per_seed"][f"onset_D{D}"]["benign"]); e=_np.array(out["_per_seed"][f"earlydrop_D{D}"]["benign"])
    d=o-e; hw=2.262*d.std(ddof=1)/_np.sqrt(len(d))
    out[f"paired_onset_minus_earlydrop_D{D}"]=dict(diff=float(d.mean()), hw=float(hw))
    print(f"paired onset-earlydrop D={D}: {d.mean():+.4f} +- {hw:.4f}", flush=True)
json.dump(out, open("E34_earlydrop_baseline.json", "w"), indent=1)
print("\nwrote E34_earlydrop_baseline.json", flush=True)
