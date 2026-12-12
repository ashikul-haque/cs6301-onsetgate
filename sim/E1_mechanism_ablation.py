"""E1: MECHANISM ablation (the ablation reviewers actually want).

Which part of SigBind produces the gain? Variants, all sharing the same codebook search:
  A  codebook only                          (= headerless SOTA)
  B  + constant-offset span gate            (no drift fit; the naive signature test)
  D  + drift-aware trajectory line fit      (SigBind core)
  E  + power consistency on top of the fit  (full SigBind feature set)
Also reports the FALSE NEGATIVE rate (genuine frames rejected by the test), which is the
cost side of each variant, and the residual/no-drift-fit failure mode.
"""
import sys, time, json
sys.path.insert(0, ".")
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import *
import t4_final_lib as T4

CFO_SIGMA = 20.0
COARSE_BIN = 1500.0


def observe(scn, rng, cfo_sigma):
    obs, pw, nocc = {}, {}, {}
    for f in scn.frames:
        for o, t in list(zip(f.hdr_obw, f.hdr_t)) + list(zip(f.frag_obw, f.frag_t)):
            c = f.cfo + f.drift * (t * SLOT_MS / 1000.0) + rng.normal(0, cfo_sigma)
            obs.setdefault((t, o), []).append(c)
            pw.setdefault((t, o), []).append(f.rx_pow)
            nocc[(t, o)] = nocc.get((t, o), 0) + 1
    for t in range(scn.n_slots):
        for o in scn.ch.jam[t]:
            if not scn.ch.tx[t].get(o):
                obs.setdefault((t, o), []).append(rng.uniform(-8680, 8680))
                pw.setdefault((t, o), []).append(rng.normal(0, 3.0))
                nocc[(t, o)] = nocc.get((t, o), 0) + 1
    return obs, pw, nocc


def recover(scn, n_demod, rng, mode="fit", cfo_sigma=CFO_SIGMA,
            resid_gate=3.0, span_gate=80.0, pow_gate=9.0):
    """mode in {none, span, fit, fitpow}"""
    cfg = scn.cfg
    n_hops = cfg.n_hdr + cfg.n_frag
    offs, _ = T4.frame_offsets(cfg)
    obs, pw, _ = observe(scn, rng, cfo_sigma)

    cells, cellp = {}, {}
    for (t, o), cs in obs.items():
        for j, c in enumerate(cs):
            bins = (-1, 0, 1) if mode != "none" else (0,)
            for b in (int(np.floor(c / COARSE_BIN)) + d for d in bins):
                cells.setdefault(b, {}).setdefault(o, {})[t] = c
                cellp.setdefault(b, {}).setdefault(o, {})[t] = pw[(t, o)][j]
    if mode == "none":
        # no signature information at all: one bucket holding every busy cell
        allc, allp = {}, {}
        for (t, o), cs in obs.items():
            allc.setdefault(o, {})[t] = cs[0]
            allp.setdefault(o, {})[t] = pw[(t, o)][0]
        cells, cellp = {0: allc}, {0: allp}

    truth = {(f.t0, f.grid, f.seq) for f in scn.frames}
    cands = {}
    for b, byobw in cells.items():
        bypw = cellp[b]
        starts = sorted({t for o in byobw for t in byobw[o]})
        if len(starts) < n_hops:
            continue
        for g in range(L.N_GRID):
            base = g * OBW_PER_GRID
            chans = base + SEQS[:, np.arange(n_hops) % SEQ_LEN]
            for t0 in starts:
                rows = t0 + offs
                ok = np.ones(SEQS.shape[0], dtype=bool)
                cf = np.zeros((SEQS.shape[0], n_hops))
                pv = np.zeros((SEQS.shape[0], n_hops))
                for k in range(n_hops):
                    tk = int(rows[k])
                    col = chans[:, k]
                    hit = np.array([byobw.get(int(c), {}).get(tk, np.nan) for c in col])
                    hp = np.array([bypw.get(int(c), {}).get(tk, np.nan) for c in col])
                    ok &= ~np.isnan(hit)
                    cf[:, k] = hit
                    pv[:, k] = hp
                    if not ok.any():
                        break
                for s in np.nonzero(ok)[0]:
                    yy = cf[s]
                    if mode == "none":
                        pass
                    elif mode == "span":
                        if (np.max(yy) - np.min(yy)) >= span_gate:
                            continue
                    else:
                        tt = rows * SLOT_MS / 1000.0
                        A = np.vstack([np.ones_like(tt), tt]).T
                        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
                        r = np.sqrt(np.mean((yy - A @ coef) ** 2))
                        if r >= resid_gate * cfo_sigma:
                            continue
                        if mode == "fitpow" and np.std(pv[s]) >= pow_gate:
                            continue
                    cands[(t0, g, int(s))] = 1

    tp = sum(1 for c in cands if c in truth)
    fp = len(cands) - tp
    fn = len(truth) - tp                      # genuine frames the test rejected
    tmap = {(f.t0, f.grid, f.seq): f for f in scn.frames}
    busy, admitted = [], []
    for c in sorted(cands):
        busy = [x for x in busy if x > c[0]]
        if len(busy) < n_demod:
            busy.append(c[0] + cfg.frame_slots)
            admitted.append(c)
    cc = scn.clean_counts()
    need = cfg.n_frag_needed
    okc = sum(1 for c in admitted if c in tmap and cc[tmap[c].fid][1] >= need)
    return dict(pdr=okc / len(scn.frames), tp=tp, fp=fp, fn=fn,
                fn_rate=fn / max(len(truth), 1), admitted=len(admitted))


if __name__ == "__main__":
    L.N_GRID = 1
    L.N_OBW = 35
    MODES = [("none", "codebook only (SOTA)"),
             ("span", "+ constant-offset gate"),
             ("fit", "+ trajectory fit (SigBind)"),
             ("fitpow", "+ power consistency")]
    out = {}
    print("=" * 96)
    print("E1  MECHANISM ABLATION, DR8, single 35-OBW grid, D=100, 5 seeds")
    print("=" * 96)
    print(f"{'load':>5} {'variant':>28} {'PDR':>14} {'false det.':>12} {'FN rate':>9}")
    for nf in (400, 800, 1500):
        for mode, label in MODES:
            pdrs, fps, fns = [], [], []
            for s in range(5):
                scn = Scenario(nf, cfg=DR8, horizon_s=102.4,
                               rng=np.random.default_rng(41 + nf + 1000 * s))
                r = recover(scn, 100, np.random.default_rng(9 + s), mode=mode)
                pdrs.append(r["pdr"]); fps.append(r["fp"]); fns.append(r["fn_rate"])
            m = np.mean(pdrs)
            ci = 1.96 * np.std(pdrs, ddof=1) / np.sqrt(len(pdrs))
            print(f"{nf:>5} {label:>28} {m:>8.3f}+-{ci:<5.3f} {np.mean(fps):>12.0f} "
                  f"{100*np.mean(fns):>8.1f}%")
            out[f"{nf}|{mode}"] = dict(pdr=m, ci=ci, fp=float(np.mean(fps)),
                                       fn=float(np.mean(fns)))
    json.dump(out, open("E1_ablation.json", "w"), indent=1)
    print("\nwrote E1_ablation.json")
