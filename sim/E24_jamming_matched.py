"""E24: surgical vs barrage jamming cost, both bands at matched load, multiple seeds.

The paper's "20 to 190x" takes its low end from EU868 at 1000 offered frames (02_attacks.py Q2)
and its high end from US915 at 3000 (03_defense.py section C), each on one seed. Cost per packet
denied scales with the clean delivery ratio, so mixing loads mixes an attack property with a
congestion property. This reports both bands at the same loads over several seeds.
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
from lrfhss_sim import Scenario, DR8

BANDS = {"EU868": (8, 35), "US915": (52, 60)}
LOADS = (1000, 3000)
NSEED = 3
out = {}
print(f"E24  jamming cost per packet denied, DR8, {NSEED} seeds", flush=True)
print(f"{'band':>6} {'load':>6} {'legacy':>8} {'barrage Hz.s/pkt':>18} {'surgical Hz.s/pkt':>19} {'ratio':>8}", flush=True)
for band,(ng,nc) in BANDS.items():
    for nf in LOADS:
        rb, rs, rr, lg = [], [], [], []
        for s in range(NSEED):
            L.N_GRID, L.OBW_PER_GRID = ng, nc
            L.N_OBW = ng*nc
            L.SEQS = L.build_driver_sequences(n_channels=nc)
            L.N_SEQ, L.SEQ_LEN = L.SEQS.shape
            base = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11+s))
            p0,_ = base.pdr_legacy()
            # barrage: full OCW, duty swept to match the surgical jammer's damage
            sc = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11+s))
            L.jam_surgical(sc, p_learn=1.0, rng=np.random.default_rng(5+s))
            ps,_ = sc.pdr_legacy()
            es = sc.ch.jam_energy_hz_s
            den_s = max((p0-ps)*nf, 1e-9)
            best=None
            for duty in (0.02,0.05,0.1,0.2,0.35,0.5,0.75,1.0):
                sb = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11+s))
                L.jam_blanket(sb, duty=duty)
                pb,_ = sb.pdr_legacy()
                if best is None or abs(pb-ps) < abs(best[0]-ps): best=(pb, sb.ch.jam_energy_hz_s)
            den_b = max((p0-best[0])*nf, 1e-9)
            cb, cs = best[1]/den_b, es/den_s
            rb.append(cb); rs.append(cs); rr.append(cb/cs); lg.append(p0)
        print(f"{band:>6} {nf:>6} {np.mean(lg):>8.3f} {np.mean(rb):>18.0f} {np.mean(rs):>19.0f} {np.mean(rr):>7.1f}x", flush=True)
        out[f"{band}_{nf}"]=dict(legacy=float(np.mean(lg)), barrage=float(np.mean(rb)),
                                 surgical=float(np.mean(rs)), ratio=float(np.mean(rr)))
json.dump(out, open("E24_jamming_matched.json","w"), indent=1)
print("\nwrote E24_jamming_matched.json", flush=True)
