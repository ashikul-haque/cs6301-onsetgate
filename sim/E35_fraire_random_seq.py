"""E35: the baseline calibration under the two choices Fraire et al. actually state.

Reviewer B found two differences between our reproduction and the baseline paper, both checkable:
they "randomly generate a new set of sequences S ... for each simulation run", where we used a
fixed LFSR/driver codebook; and they sweep P from 10 to 90 fragments, where we ran P=10 at DR9,
below their smallest setting. Either could explain the 4.3x shortfall against their 30%.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import PHYConfig, Scenario

class SlottedScenario(Scenario):
    """Fraire et al. slot transmissions at the fragment boundary (copied from E30)."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ch = L.Channel(self.n_slots)
        for fr in self.frames:
            snapped = (fr.t0 // L.FRAG_SLOTS) * L.FRAG_SLOTS
            shift = snapped - fr.t0
            fr.t0 = snapped
            fr.hdr_t = [t + shift for t in fr.hdr_t]
            fr.frag_t = [t + shift for t in fr.frag_t]
        self._paint()


L.N_GRID = 1
L.N_OBW = 35


def random_sequences(n_seq, n_ch, seq_len, rng):
    """A fresh random hop set, as the baseline regenerates per run."""
    return np.array([rng.integers(0, n_ch, size=seq_len) for _ in range(n_seq)], dtype=int)


def cfg_for(P, cr, nh):
    for pb in range(1, 4000):
        c = PHYConfig(payload_bytes=pb, cr=cr, n_hdr=nh)
        if c.n_frag == P:
            return c
    return None


NS = 5
print(f"E35  Fraire calibration, 512 random sequences regenerated per run, {NS} runs", flush=True)
print(f"{'P':>4} {'frames':>7} {'legacy':>8} {'headerless':>11}", flush=True)
out = {}
for P in (10, 30, 50, 90):
    cfg = cfg_for(P, 2.0 / 3.0, 2)
    if cfg is None:
        print(f"{P:>4}  (no payload gives this fragment count)", flush=True); continue
    for nf in (2000,):
        lg, hd = [], []
        for s in range(NS):
            rng = np.random.default_rng(1000 + s)
            CB = random_sequences(512, 35, max(40, P + 4), rng)
            L.SEQS, L.N_SEQ, L.SEQ_LEN = CB, CB.shape[0], CB.shape[1]
            scn = SlottedScenario(nf, cfg=cfg, horizon_s=102.4, rng=np.random.default_rng(7 + s))
            lg.append(scn.pdr_legacy()[0])
            hd.append(scn.pdr_headerless(n_demod=10**9)[0])
        l, h = float(np.mean(lg)), float(np.mean(hd))
        print(f"{P:>4} {nf:>7} {l:>8.4f} {h:>11.4f}", flush=True)
        out[f"P{P}_nf{nf}"] = dict(legacy=l, headerless=h, P=P, n_frames=nf)
json.dump(out, open("E35_fraire_random_seq.json", "w"), indent=1)
print("\nwrote E35_fraire_random_seq.json  (published: legacy 0.01, heuristic 0.30)", flush=True)
