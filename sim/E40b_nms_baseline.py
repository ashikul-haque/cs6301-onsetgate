"""E40b (W1): headerless with duplicate merging versus OnsetGate.

Merging rule (non-maximum suppression): among candidates with the same grid and sequence whose starts
lie within one fragment (6 slots) of each other, keep the earliest. Driver codebook, DR8, one grid.
"""
import os, sys, json
os.environ["LRFHSS_CODEBOOK"] = "driver"
sys.path.insert(0, ".")
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1; L.N_OBW = 35
import E1_mechanism_ablation as E1
from lrfhss_sim import Scenario, DR8

def nms(cands, w=6):
    keep, last = [], {}
    for c in sorted(cands):
        k = (c[1], c[2])
        if k in last and c[0] - last[k] <= w:
            continue
        last[k] = c[0]; keep.append(c)
    return keep

def deliver(scn, cands, D):
    truth = {(f.t0, f.grid, f.seq): f for f in scn.frames}
    busy, adm = [], []
    for c in sorted(cands):
        busy = [b for b in busy if b > c[0]]
        if len(busy) < D:
            busy.append(c[0] + DR8.frame_slots); adm.append(c)
    cc = scn.clean_counts()
    ok = sum(1 for c in adm if c in truth and cc[truth[c].fid][1] >= DR8.n_frag_needed)
    return ok / len(scn.frames)

out = {}
NS = 3
print(f"{'load':>5} {'D':>4} {'headerless':>11} {'+merge':>8} {'OnsetGate':>10} {'oracle':>8}")
for nf in (200, 400, 800, 1500):
    for D in (16, 100):
        r = {"hl": [], "nms": [], "og": [], "or": []}
        for s in range(NS):
            scn = Scenario(nf, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + nf + 1000 * s))
            c, _, _ = scn.headerless_candidates()
            r["hl"].append(deliver(scn, c, D))
            r["nms"].append(deliver(scn, nms(c), D))
            r["og"].append(E1.recover(scn, D, np.random.default_rng(9 + s), mode="none")["pdr"])
            r["or"].append(deliver(scn, [(f.t0, f.grid, f.seq) for f in scn.frames], D))
        m = {k: float(np.mean(v)) for k, v in r.items()}
        print(f"{nf:>5} {D:>4} {m['hl']:>11.3f} {m['nms']:>8.3f} {m['og']:>10.3f} {m['or']:>8.3f}", flush=True)
        out[f"{nf}|{D}"] = m
json.dump(out, open("E40b_nms_baseline.json", "w"), indent=1)
