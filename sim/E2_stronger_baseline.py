"""E2: is the state of the art rescued by a smarter demodulator-allocation policy?

Reviewers will ask why we compare against the 2023 headerless receiver rather than the
2025 line that adds demodulator allocation (early drop / ranked decode). We give the
codebook receiver those policies and re-measure:
  fcfs       first-come-first-served (the baseline used in the paper)
  earlydrop  release a demodulator as soon as the candidate can no longer reach the
             coding threshold (its clean-fragment count is already short)
  rank       admit candidates in decreasing order of a purely occupancy-based
             legitimacy score: fraction of hop cells carrying exactly one occupant
  oracle     an upper bound: admit true frames first (unimplementable, for reference)
"""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import *


def occupancy_score(scn, cand):
    """Legitimacy proxy computable from occupancy alone: fraction of the candidate's
    hop cells that carry exactly one occupant (a collided cell is weak evidence)."""
    t0, g, s = cand
    cfg = scn.cfg
    base = g * OBW_PER_GRID
    hops = SEQS[s]
    n_hops = cfg.n_hdr + cfg.n_frag
    t, single, seen = t0, 0, 0
    for i in range(n_hops):
        dur = HDR_SLOTS if i < cfg.n_hdr else FRAG_SLOTS
        o = base + hops[i % SEQ_LEN]
        if t < scn.n_slots:
            occ = scn.ch.tx[t].get(o, [])
            seen += 1
            if len(occ) == 1:
                single += 1
        t += dur
    return single / max(seen, 1)


def admit(scn, cands, n_demod, policy):
    cfg = scn.cfg
    truth = {(f.t0, f.grid, f.seq): f for f in scn.frames}
    cc = scn.clean_counts()
    need = cfg.n_frag_needed

    if policy == "rank":
        order = sorted(cands, key=lambda c: (-occupancy_score(scn, c), c[0]))
    elif policy == "oracle":
        order = sorted(cands, key=lambda c: (0 if c in truth else 1, c[0]))
    else:
        order = sorted(cands)

    busy, admitted = [], []
    for c in order:
        t0 = c[0]
        busy = [x for x in busy if x > t0]
        if len(busy) < n_demod:
            hold = cfg.frame_slots
            if policy == "earlydrop":
                f = truth.get(c)
                # a candidate is released once it cannot reach the coding threshold;
                # a phantom borrows collided bursts and dies early
                if f is None or cc[f.fid][1] < need:
                    hold = cfg.n_hdr * HDR_SLOTS + need * FRAG_SLOTS
            busy.append(t0 + hold)
            admitted.append(c)
    ok = sum(1 for c in admitted if c in truth and cc[truth[c].fid][1] >= need)
    return ok / len(scn.frames), len(admitted)


if __name__ == "__main__":
    L.N_GRID = 1
    L.N_OBW = 35
    POLICIES = ["fcfs", "earlydrop", "rank", "oracle"]
    out = {}
    print("=" * 84)
    print("E2  CODEBOOK RECEIVER WITH BETTER DEMODULATOR ALLOCATION, DR8, D=100, 5 seeds")
    print("=" * 84)
    print(f"{'load':>5} " + "".join(f"{p:>13}" for p in POLICIES))
    for nf in (400, 800, 1500):
        row = []
        for pol in POLICIES:
            v = []
            for s in range(5):
                scn = Scenario(nf, cfg=DR8, horizon_s=102.4,
                               rng=np.random.default_rng(41 + nf + 1000 * s))
                cands, tp, fp = scn.headerless_candidates()
                pdr, _ = admit(scn, cands, 100, pol)
                v.append(pdr)
            row.append(np.mean(v))
            out[f"{nf}|{pol}"] = float(np.mean(v))
        print(f"{nf:>5} " + "".join(f"{r:>13.3f}" for r in row))
    json.dump(out, open("E2_alloc.json", "w"), indent=1)
    print("\nwrote E2_alloc.json")
