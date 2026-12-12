"""E27: the trajectory test's value depends on the codebook, not on the load.

Two reviewers noticed the same thing from opposite directions. On our LFSR construction the onset
predicate still leaves 136 false detections at 1500 frames and 520 at 2500, and the trajectory test
cuts them; on the reference driver's codebook onset leaves none and the trajectory test has nothing
to do. Section VII-I already says why: our construction has cyclic-shift siblings, so a frame that
misses its leading hop fits a shifted sequence whose onsets are real. The driver's has no such pairs
over a frame.

This runs the same paired budget sweep on both codebooks at the budgets where D binds, so the
crossover is measured rather than inferred. 1500 frames, DR8, one 35-OBW grid, 10 matched seeds,
paired t interval on SigBind minus onset.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
import E1_mechanism_ablation as E1
import t4_final_lib as T4
from lrfhss_sim import Scenario, DR8, jam_phantom

TESTBED = L.build_lfsr_sequences()
DRIVER = L.build_driver_sequences()

def setcb(cb):
    for m in (L, E1, T4):
        for n, v in (('SEQS', cb), ('N_SEQ', cb.shape[0]), ('SEQ_LEN', cb.shape[1])):
            if hasattr(m, n) or m is L:
                setattr(m, n, v)

NSEED, TCRIT, NF = 10, 2.262, 1500
out = {}
print(f"E27  codebook crossover, {NF} frames, DR8, {NSEED} matched seeds", flush=True)
print(f"{'codebook':>9} {'cond':>8} {'D':>4} {'onset':>8} {'SigBind':>8} {'diff':>9} {'95%hw':>7} "
      f"{'FPons':>7} {'FPsig':>7}  verdict", flush=True)
for cbname, cb in (("testbed", TESTBED), ("driver", DRIVER)):
    setcb(cb)
    for npn, tag in ((0, 'benign'), (1200, 'attackB')):
        for D in (16, 32):
            t = time.time(); on, sg, df, fo, fs = [], [], [], [], []
            for s in range(NSEED):
                scn = Scenario(NF, cfg=DR8, horizon_s=102.4,
                               rng=np.random.default_rng(41 + NF + 1000 * s))
                if npn:
                    jam_phantom(scn, npn, rng=np.random.default_rng(78 + s))
                r0 = E1.recover(scn, D, np.random.default_rng(9 + s), mode="none")
                r1 = E1.recover(scn, D, np.random.default_rng(9 + s), mode="fit")
                on.append(r0["pdr"]); sg.append(r1["pdr"]); df.append(r1["pdr"] - r0["pdr"])
                fo.append(r0["fp"]); fs.append(r1["fp"])
            d = np.array(df); m = d.mean(); sd = d.std(ddof=1)
            hw = TCRIT * sd / np.sqrt(NSEED) if sd > 0 else 0.0
            v = 'SIGNIFICANT' if abs(m) > hw and hw > 0 else ('identical' if sd == 0 and m == 0 else 'spans zero')
            print(f"{cbname:>9} {tag:>8} {D:>4} {np.mean(on):>8.4f} {np.mean(sg):>8.4f} {m:>+9.4f} "
                  f"{hw:>7.4f} {np.mean(fo):>7.1f} {np.mean(fs):>7.1f}  {v}  ({time.time()-t:.0f}s)", flush=True)
            out[f"{cbname}_{tag}_D{D}"] = dict(onset=float(np.mean(on)), sig=float(np.mean(sg)),
                                               diff=float(m), hw=float(hw),
                                               fp_onset=float(np.mean(fo)), fp_sig=float(np.mean(fs)),
                                               verdict=v)
json.dump(out, open("E27_codebook_crossover.json", "w"), indent=1)
print("\nwrote E27_codebook_crossover.json", flush=True)
