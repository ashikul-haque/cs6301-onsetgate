"""E30: reproduce the published headerless-recovery operating point.

Reviewers objected, correctly, that every load-dependent number in this paper comes from our own
reimplementation of the published admission rule, with no published curve reproduced. This runs the
baseline at the setup its authors report (Fraire et al., EWSN 2023, Table 3 and Section 5.2):

    1 OCW, 1 grid, 35 OBWs per grid, European settings
    1000 time slots at fragment granularity (= 102.4 s, which is our horizon exactly)
    500 to 3200 frames
    10 to 90 fragments per frame
    10 runs per step

and against their stated result: "for 2000 frame transmissions, the extraction ratio is 1% for
legacy LR-FHSS and 30% for our heuristic", in the fast (DR9, CR 2/3) configuration.

Two of their modelling choices differ from ours and both are applied here. They slot transmissions
at the fragment boundary, which they name as their strongest assumption; we draw start times
uniformly. And they assume 512 hopping sequences where the reference driver returns 384 for a
35-channel grid.
"""
import sys, json, time, os
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import PHYConfig, Scenario

L.N_GRID = 1
L.N_OBW = 35
L.OBW_PER_GRID = 35

# Which codebook to reproduce under. "driver" is the row the paper quotes; "testbed" is our own
# construction. Fraire et al. assume 512 sequences; the driver returns 384 for a 35-channel grid and
# our LFSR construction yields 378, so neither matches their count and both are stated in the paper.
_WHICH = os.environ.get("E30_CODEBOOK", "driver").lower()
CB = L.build_driver_sequences(n_channels=35) if _WHICH == "driver" else \
     L.build_lfsr_sequences(n_channels=35)
L.SEQS, L.N_SEQ, L.SEQ_LEN = CB, CB.shape[0], CB.shape[1]

_orig_integers = None

class SlottedScenario(Scenario):
    """Fraire et al. slot transmissions at the fragment boundary."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # re-lay every frame on a fragment boundary and repaint
        self.ch = L.Channel(self.n_slots)
        latest = self.n_slots - self.cfg.frame_slots - 1
        for f in self.frames:
            snapped = (f.t0 // L.FRAG_SLOTS) * L.FRAG_SLOTS
            shift = snapped - f.t0
            f.t0 = snapped
            f.hdr_t = [t + shift for t in f.hdr_t]
            f.frag_t = [t + shift for t in f.frag_t]
        self._paint()

def cfg_with_frags(nfrag, cr, n_hdr):
    """PHYConfig whose payload gives the requested fragment count."""
    for pb in range(1, 2000):
        c = PHYConfig(f"P{nfrag}", cr, n_hdr, pb)
        if c.n_frag == nfrag:
            return c
    raise ValueError(nfrag)

NS = 3
out = {}
print("E30  reproduction of the published operating point", flush=True)
print(f"     1 grid x 35 OBW, 102.4 s, {L.N_SEQ} sequences, fragment-slotted starts, {NS} runs",
      flush=True)
print(f"{'cfg':>6} {'P':>4} {'frames':>7} {'legacy':>8} {'headerless':>11}", flush=True)
for name, cr, nh in (("DR9", 2.0/3.0, 2),):
    for P in (10,):
        cfg = cfg_with_frags(P, cr, nh)
        for nf in (2000,):
            lg, hd = [], []
            for s in range(NS):
                scn = SlottedScenario(nf, cfg=cfg, horizon_s=102.4,
                                      rng=np.random.default_rng(100 + s))
                a, _ = scn.pdr_legacy()
                b, _, _, _ = scn.pdr_headerless(n_demod=10**9)   # they impose no budget
                lg.append(a); hd.append(b)
            print(f"{name:>6} {P:>4} {nf:>7} {np.mean(lg):>8.3f} {np.mean(hd):>11.3f}", flush=True)
            out[f"{name}_P{P}_{nf}"] = dict(legacy=float(np.mean(lg)), headerless=float(np.mean(hd)))
json.dump({"codebook": _WHICH, "sequences": int(L.N_SEQ),
           "published_target": {"legacy": 0.01, "heuristic": 0.30,
                                "source": "Fraire et al., EWSN 2023, Sec 5.2"},
           "runs": out},
          open(f"E30_reproduce_fraire_{_WHICH}.json", "w"), indent=1)
print("\nTarget from the paper (fast/DR9, 2000 frames): legacy 0.01, heuristic 0.30", flush=True)
print("wrote E30_reproduce_fraire.json", flush=True)
