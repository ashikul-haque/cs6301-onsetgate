"""Step 4: drift-aware signature binding + US915 satellite band + attack economics.

Fix vs t3: a LEO Doppler trajectory drifts up to ~300 Hz/s, so over a 2 s LR-FHSS
frame the CFO moves ~600 Hz. A fixed CFO gate therefore SPLITS real frames.
Correct test = fit a line (cfo0, drift) to the bursts on a candidate hop pattern and
accept on residual. Coarse CFO bins only prune the search.
"""
import sys, time
import numpy as np
sys.path.insert(0, ".")
import lrfhss_sim as L
from lrfhss_sim import *

CFO_SIGMA = 20.0        # Hz per-burst estimation error
RESID_GATE = 3.0        # accept if RMS residual < RESID_GATE * CFO_SIGMA
COARSE_BIN = 1500.0     # Hz, wide enough to hold a full frame's drift


def frame_offsets(cfg):
    offs, durs = [], []
    t = 0
    for _ in range(cfg.n_hdr):
        offs.append(t); durs.append(HDR_SLOTS); t += HDR_SLOTS
    for _ in range(cfg.n_frag):
        offs.append(t); durs.append(FRAG_SLOTS); t += FRAG_SLOTS
    return np.array(offs), np.array(durs)


def observe(scn, rng):
    """Gateway's view: every burst -> (t, obw, measured CFO)."""
    obs = {}
    for f in scn.frames:
        for o, t in list(zip(f.hdr_obw, f.hdr_t)) + list(zip(f.frag_obw, f.frag_t)):
            c = f.cfo + f.drift * (t * SLOT_MS / 1000.0) + rng.normal(0, CFO_SIGMA)
            obs.setdefault((t, o), []).append(c)
    for t in range(scn.n_slots):
        for o in scn.ch.jam[t]:
            if not scn.ch.tx[t].get(o):
                obs.setdefault((t, o), []).append(rng.uniform(-8680, 8680))
    return obs


def recover_signature(scn, n_demod, rng, capture_db=None):
    cfg = scn.cfg
    n_hops = cfg.n_hdr + cfg.n_frag
    offs, _ = frame_offsets(cfg)
    obs = observe(scn, rng)

    # coarse prune: which (t,obw) cells could belong to a trajectory in bin b
    cells = {}
    for (t, o), cs in obs.items():
        for c in cs:
            for b in (int(np.floor(c / COARSE_BIN)) + d for d in (-1, 0, 1)):
                cells.setdefault(b, {}).setdefault(o, {})[t] = c

    truth = {(f.t0, f.grid, f.seq) for f in scn.frames}
    cands = {}
    for b, byobw in cells.items():
        starts = sorted({t for o in byobw for t in byobw[o]})
        if len(starts) < n_hops:
            continue
        for g in range(L.N_GRID):
            base = g * OBW_PER_GRID
            chans = base + SEQS[:, np.arange(n_hops) % SEQ_LEN]
            for t0 in starts:
                rows = t0 + offs
                ok = np.ones(SEQS.shape[0], dtype=bool)
                cfovals = np.zeros((SEQS.shape[0], n_hops))
                for k in range(n_hops):
                    tk = int(rows[k])
                    col = chans[:, k]
                    hit = np.array([byobw.get(int(c), {}).get(tk, np.nan) for c in col])
                    ok &= ~np.isnan(hit)
                    cfovals[:, k] = hit
                    if not ok.any():
                        break
                for s in np.nonzero(ok)[0]:
                    # trajectory test: fit cfo = a + b*t, accept on residual
                    tt = (rows * SLOT_MS / 1000.0)
                    yy = cfovals[s]
                    A = np.vstack([np.ones_like(tt), tt]).T
                    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
                    resid = np.sqrt(np.mean((yy - A @ coef) ** 2))
                    if resid < RESID_GATE * CFO_SIGMA:
                        key = (t0, g, int(s))
                        cands[key] = min(cands.get(key, 1e9), resid)

    tp = sum(1 for c in cands if c in truth)
    fp = len(cands) - tp
    tmap = {(f.t0, f.grid, f.seq): f for f in scn.frames}
    busy_until, admitted = [], []
    for c in sorted(cands):
        busy_until = [x for x in busy_until if x > c[0]]
        if len(busy_until) < n_demod:
            busy_until.append(c[0] + cfg.frame_slots)
            admitted.append(c)
    cc = scn.clean_counts(capture_db)
    need = cfg.n_frag_needed
    ok = sum(1 for c in admitted if c in tmap and cc[tmap[c].fid][1] >= need)
    return ok / len(scn.frames), tp, fp, len(admitted)


