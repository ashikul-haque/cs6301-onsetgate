"""E40a (W1, W3): where do the false detections come from?

Classifies every false candidate as
  self-alias : same grid and sequence as a real frame, start within that frame's duration
  foreign    : anything else (a hop pattern assembled from different transmissions)
for (i) the occupancy-based headerless search of Fraire et al. and (ii) OnsetGate with onsets widened
by +/-k slots (the E26 setting). Driver codebook, DR8, one 35-OBW grid, 3 seeds.
"""
import os, sys, json
os.environ["LRFHSS_CODEBOOK"] = "driver"
sys.path.insert(0, ".")
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1; L.N_OBW = 35
import E1_mechanism_ablation as E1
_orig = E1.observe

def widened(k):
    # same widening as E26: every observed onset also appears at +/-k slots
    def obs(scn, rng, cfo_sigma):
        o, p, n = _orig(scn, rng, cfo_sigma)
        o2 = dict(o)
        for (t, c), v in o.items():
            for d in range(-k, k + 1):
                if d and (t + d, c) not in o2:
                    o2[(t + d, c)] = list(v)
        return o2, p, n
    return obs
from lrfhss_sim import Scenario, DR8

def classify(cands, scn):
    by = {}
    for f in scn.frames:
        by.setdefault((f.grid, f.seq), []).append(f.t0)
    truth = {(f.t0, f.grid, f.seq) for f in scn.frames}
    span = DR8.frame_slots
    tp = sa = fo = 0
    for c in cands:
        t0, g, s = c
        if c in truth:
            tp += 1
        elif any(abs(t0 - x) <= span for x in by.get((g, s), [])):
            sa += 1
        else:
            fo += 1
    return tp, sa, fo

out = {}
NS = 3
print(f"{'load':>5} {'receiver':>22} {'true':>7} {'self-alias':>11} {'foreign':>8}")
for nf in (200, 800):
    acc = {}
    for s in range(NS):
        rng = np.random.default_rng(41 + nf + 1000 * s)
        scn = Scenario(nf, cfg=DR8, horizon_s=102.4, rng=rng)
        cands, _, _ = scn.headerless_candidates()
        acc.setdefault("headerless", []).append(classify(cands, scn))
        for k in (0, 1, 2):
            E1.observe = widened(k)
            # recover() does not return candidates, so rebuild them with the same rule
            obs, pw, _ = E1.observe(scn, np.random.default_rng(9 + s), E1.CFO_SIGMA)
            busy = {}
            for (t, o) in obs:
                busy.setdefault(o, set()).add(t)
            import t4_final_lib as T4
            offs, _ = T4.frame_offsets(DR8)
            nh = DR8.n_hdr + DR8.n_frag
            chans = L.SEQS[:, np.arange(nh) % L.SEQ_LEN]
            starts = sorted({t for o in busy for t in busy[o]})
            cl = []
            for t0 in starts:
                ok = np.ones(L.SEQS.shape[0], bool)
                for kk in range(nh):
                    tk = t0 + int(offs[kk])
                    ok &= np.array([tk in busy.get(int(c), ()) for c in chans[:, kk]])
                    if not ok.any():
                        break
                cl += [(t0, 0, int(x)) for x in np.nonzero(ok)[0]]
            acc.setdefault(f"onset+/-{k}", []).append(classify(cl, scn))
        E1.observe = _orig
    for key, v in acc.items():
        m = np.mean(np.array(v), axis=0)
        print(f"{nf:>5} {key:>22} {m[0]:>7.1f} {m[1]:>11.1f} {m[2]:>8.1f}", flush=True)
        out[f"{nf}|{key}"] = dict(true=m[0], self_alias=m[1], foreign=m[2])
json.dump(out, open("E40a_fp_decompose.json", "w"), indent=1)
