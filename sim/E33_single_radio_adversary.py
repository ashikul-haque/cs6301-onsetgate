"""E33: what the trajectory test is worth against a ONE-RADIO adversary.

Reviewer C found that `E1_mechanism_ablation.observe()` draws a fresh
`rng.uniform(-8680, 8680)` for every jammed cell, so a simulated phantom's 16 hops carry 16
independent carrier offsets. That is sixteen radios, not one adversary, and a line fit rejects
it essentially always. The paper's own hardware section shows the real case: phantoms emitted
by a single radio pass the gate every time.

This reruns the sibling-codebook Attack B comparison with the adversary's bursts sharing one
offset and one drift, the way one radio behaves, and reports both models side by side.
"""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
import E1_mechanism_ablation as E1
from lrfhss_sim import Scenario, DR8, jam_phantom, SLOT_MS

TESTBED = L.build_lfsr_sequences()
for m in (L, E1):
    for n, v in (('SEQS', TESTBED), ('N_SEQ', TESTBED.shape[0]), ('SEQ_LEN', TESTBED.shape[1])):
        setattr(m, n, v)

_orig_observe = E1.observe

def observe_one_radio(scn, rng, cfo_sigma):
    """Every adversary burst carries the same oscillator, as one radio's would."""
    obs, pw, nocc = {}, {}, {}
    for f in scn.frames:
        for o, t in list(zip(f.hdr_obw, f.hdr_t)) + list(zip(f.frag_obw, f.frag_t)):
            c = f.cfo + f.drift * (t * SLOT_MS / 1000.0) + rng.normal(0, cfo_sigma)
            obs.setdefault((t, o), []).append(c)
            pw.setdefault((t, o), []).append(f.rx_pow)
            nocc[(t, o)] = nocc.get((t, o), 0) + 1
    adv_cfo = float(rng.uniform(-8680, 8680))
    adv_drift = float(rng.uniform(-296, 296))
    adv_pow = float(rng.normal(0, 3.0))
    for t in range(scn.n_slots):
        for o in scn.ch.jam[t]:
            if not scn.ch.tx[t].get(o):
                c = adv_cfo + adv_drift * (t * SLOT_MS / 1000.0) + rng.normal(0, cfo_sigma)
                obs.setdefault((t, o), []).append(c)
                pw.setdefault((t, o), []).append(adv_pow)
                nocc[(t, o)] = nocc.get((t, o), 0) + 1
    return obs, pw, nocc

NSEED, TCRIT, NF, NPN = 10, 2.262, 1500, 1200
out = {}
print(f"E33  one-radio adversary, sibling codebook, {NF} frames, DR8, {NSEED} matched seeds",
      flush=True)
print(f"{'model':>12} {'D':>4} {'onset':>8} {'SigBind':>8} {'diff':>9} {'95%hw':>7} "
      f"{'FPons':>7} {'FPsig':>7}  verdict", flush=True)
for label, fn in (("per-burst", _orig_observe), ("one-radio", observe_one_radio)):
    E1.observe = fn
    for D in (16, 32):
        t = time.time(); on, sg, df, fo, fs = [], [], [], [], []
        for s in range(NSEED):
            scn = Scenario(NF, cfg=DR8, horizon_s=102.4,
                           rng=np.random.default_rng(41 + NF + 1000 * s))
            jam_phantom(scn, NPN, rng=np.random.default_rng(78 + s))
            r0 = E1.recover(scn, D, np.random.default_rng(9 + s), mode="none")
            r1 = E1.recover(scn, D, np.random.default_rng(9 + s), mode="fit")
            on.append(r0["pdr"]); sg.append(r1["pdr"]); df.append(r1["pdr"] - r0["pdr"])
            fo.append(r0["fp"]); fs.append(r1["fp"])
        d = np.array(df); m = d.mean(); sd = d.std(ddof=1)
        hw = TCRIT * sd / np.sqrt(NSEED) if sd > 0 else 0.0
        v = 'SIGNIFICANT' if abs(m) > hw and hw > 0 else ('identical' if sd == 0 and m == 0
                                                          else 'spans zero')
        print(f"{label:>12} {D:>4} {np.mean(on):>8.4f} {np.mean(sg):>8.4f} {m:>+9.4f} "
              f"{hw:>7.4f} {np.mean(fo):>7.1f} {np.mean(fs):>7.1f}  {v}  ({time.time()-t:.0f}s)",
              flush=True)
        out[f"{label}_D{D}"] = dict(onset=float(np.mean(on)), sig=float(np.mean(sg)),
                                    diff=float(m), hw=float(hw), fp_onset=float(np.mean(fo)),
                                    fp_sig=float(np.mean(fs)), verdict=v)
E1.observe = _orig_observe
json.dump(out, open("E33_single_radio_adversary.json", "w"), indent=1)
print("\nwrote E33_single_radio_adversary.json", flush=True)
