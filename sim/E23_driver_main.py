"""E23: the paper's main table, recomputed on the reference driver's codebook.

Replaces E8. Adds what the old table lacked: a paired interval on the onset-vs-SigBind delivery
difference at every load (E8 compared unpaired 5-seed means whose difference sat inside its own
half-width), and an interval on every false-detection count.

Run with LRFHSS_CODEBOOK=driver. Single 35-OBW grid, DR8, D=100.
"""
import sys, time, json, os
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L
L.N_GRID = 1
L.N_OBW = 35
assert L.SEQS.shape[0] == 384, f"expected the driver codebook, got {L.SEQS.shape}"
import E1_mechanism_ablation as E1
from E2_stronger_baseline import admit
from lrfhss_sim import Scenario, DR8

NSEED = 10
TCRIT = 2.262          # t(0.975, 9)
LOADS = (200, 400, 800, 1500, 2500)

def ci(v):
    v = np.asarray(v, float)
    return v.mean(), TCRIT * v.std(ddof=1) / np.sqrt(len(v))

out = {}
print(f"E23  main table on the DRIVER codebook ({L.SEQS.shape[0]} seqs), DR8, one 35-OBW grid, "
      f"D=100, {NSEED} matched seeds", flush=True)
print(f"{'load':>5} | {'legacy':>15} {'headerless':>15} {'+onset':>15} {'SigBind':>15} {'oracle':>8} "
      f"| {'FPhdr':>15} {'FPons':>11} {'FPsig':>11} | {'sig-onset':>18}", flush=True)
for nf in LOADS:
    t = time.time()
    lg, hd, on, sg, orc, fh, fo, fs, dif = [], [], [], [], [], [], [], [], []
    for s in range(NSEED):
        scn = Scenario(nf, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + nf + 1000 * s))
        a, _ = scn.pdr_legacy()
        b, _, bfp, _ = scn.pdr_headerless(n_demod=100)
        cands, _, _ = scn.headerless_candidates()
        o_pdr, _ = admit(scn, cands, 100, "oracle")
        r0 = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="none")
        r1 = E1.recover(scn, 100, np.random.default_rng(9 + s), mode="fit")
        lg.append(a); hd.append(b); on.append(r0["pdr"]); sg.append(r1["pdr"]); orc.append(o_pdr)
        fh.append(bfp); fo.append(r0["fp"]); fs.append(r1["fp"])
        dif.append(r1["pdr"] - r0["pdr"])          # paired, same scenario and same recovery RNG
    (la, lc), (ha, hc), (oa, oc), (sa, sc) = ci(lg), ci(hd), ci(on), ci(sg)
    (fha, fhc), (foa, foc), (fsa, fsc) = ci(fh), ci(fo), ci(fs)
    dm, dh = ci(dif)
    verdict = "SIGNIFICANT" if abs(dm) > dh and dh > 0 else ("identical" if dh == 0 and dm == 0 else "spans zero")
    print(f"{nf:>5} | {la:>7.4f}+-{lc:<7.4f} {ha:>7.4f}+-{hc:<7.4f} {oa:>7.4f}+-{oc:<7.4f} "
          f"{sa:>7.4f}+-{sc:<7.4f} {np.mean(orc):>8.4f} | {fha:>7.0f}+-{fhc:<7.0f} "
          f"{foa:>5.1f}+-{foc:<5.1f} {fsa:>5.1f}+-{fsc:<5.1f} | {dm:>+8.4f}+-{dh:<7.4f} {verdict}",
          flush=True)
    out[str(nf)] = dict(legacy=la, legacy_ci=lc, hdr=ha, hdr_ci=hc, onset=oa, onset_ci=oc,
                        sig=sa, sig_ci=sc, oracle=float(np.mean(orc)),
                        fp_hdr=fha, fp_hdr_ci=fhc, fp_onset=foa, fp_onset_ci=foc,
                        fp_sig=fsa, fp_sig_ci=fsc,
                        sig_minus_onset=dm, sig_minus_onset_hw=dh, verdict=verdict)
    print(f"      ({time.time()-t:.0f}s)", flush=True)
json.dump(out, open("E23_driver_main.json", "w"), indent=1)
print("\nwrote E23_driver_main.json", flush=True)
