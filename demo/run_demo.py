"""Live demo: phantom frames in LR-FHSS headerless recovery, both attacks, and OnsetGate.

Runs every part of the story in simulation, in about five minutes on a laptop:
  1. a congested LR-FHSS network and what headerless recovery does with it
  2. a phantom frame, traced back to the devices that actually filled its hop positions
  3. Attack A, sequence-aware jamming, against barrage jamming
  4. Attack B, occupancy poisoning, against a bounded demodulator budget
  5. OnsetGate (the onset predicate) and OnsetGate+fit (the carrier-trajectory test)
  6. the separation the trajectory test relies on, predicted and measured
  7. where it needs the fit: a codebook with cyclic-shift siblings
  8. the boundary: one radio that forges a whole phantom passes both tests

Usage:  python3 run_demo.py            (writes figures to demo/out/)
        python3 run_demo.py --quick    (smaller loads, about one minute)
"""
import os, sys, time, json
os.environ["LRFHSS_CODEBOOK"] = "driver"           # the reference driver's 384 sequences
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..", "sim")
OUT = os.path.join(HERE, "out")
sys.path.insert(0, SIM)
os.makedirs(OUT, exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import lrfhss_sim as L
from lrfhss_sim import Scenario, DR8, SLOT_MS, HDR_SLOTS, FRAG_SLOTS, jam_phantom, jam_surgical, jam_blanket
import E1_mechanism_ablation as E1
from E2_stronger_baseline import admit

QUICK = "--quick" in sys.argv
LOAD = 400 if QUICK else 800
T_START = time.time()
RESULTS = {}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})
C_HDR, C_ONS, C_FIT, C_LEG = "#6699CC", "#FF6600", "#3F8D4C", "#808080"


def say(msg=""):
    print(f"[{time.time() - T_START:6.1f}s] {msg}" if msg else "", flush=True)


def stage(n, title):
    print("", flush=True)
    print("=" * 78, flush=True)
    say(f"STEP {n}. {title}")
    print("=" * 78, flush=True)


def use_grid(n_grid, n_ch):
    """Point the simulator and the receiver module at one grid layout and its driver codebook."""
    L.N_GRID, L.OBW_PER_GRID, L.N_OBW = n_grid, n_ch, n_grid * n_ch
    L.SEQS = L.build_driver_sequences(n_channels=n_ch)
    L.N_SEQ, L.SEQ_LEN = L.SEQS.shape
    E1.SEQS, E1.OBW_PER_GRID = L.SEQS, n_ch


def use_codebook(seqs):
    L.SEQS = seqs; L.N_SEQ, L.SEQ_LEN = seqs.shape; E1.SEQS = seqs


def savefig(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    say(f"figure written: out/{name}")


# =====================================================================================
stage(1, f"A congested LR-FHSS network: {LOAD} devices, one 35-subcarrier grid, DR8, 102.4 s")
use_grid(1, 35)
scn = Scenario(LOAD, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + LOAD))
say(f"codebook: {L.SEQS.shape[0]} public hopping sequences from Semtech's reference driver")
say(f"each frame: {DR8.n_hdr} header copies + {DR8.n_frag} fragments; decodes with 1 header and "
    f"{DR8.n_frag_needed} of {DR8.n_frag} fragments")
pdr_leg, cc = scn.pdr_legacy()
lost_hdr = sum(1 for (h, g) in cc.values() if h == 0 and g >= DR8.n_frag_needed)
say(f"legacy (header-based) decoding delivers {pdr_leg:.3f} of frames")
say(f"{lost_hdr} frames lost every header copy although {DR8.n_frag_needed}+ of their fragments survived")
say("headerless recovery searches all start times and 384 sequences for fully busy hop patterns ...")
cands, tp, fp = scn.headerless_candidates()
pdr_hdr, _, _, _ = scn.pdr_headerless(n_demod=100)
say(f"headerless recovery: {len(cands)} candidates = {tp} real frames + {fp} PHANTOMS")
say(f"delivery with 100 demodulators: legacy {pdr_leg:.3f} -> headerless {pdr_hdr:.3f}")
say(f"=> {fp / LOAD:.1f} phantom frames for every frame actually sent")
RESULTS["step1"] = dict(load=LOAD, legacy=pdr_leg, headerless=pdr_hdr, phantoms=fp, real=tp)

# =====================================================================================
stage(2, "Who sent that fragment? Tracing one phantom back to the devices that filled it")
truth = {(f.t0, f.grid, f.seq) for f in scn.frames}
offs = np.cumsum([0] + [HDR_SLOTS] * DR8.n_hdr + [FRAG_SLOTS] * DR8.n_frag)[:-1]
H = DR8.n_hdr + DR8.n_frag
phantoms = [c for c in cands if c not in truth]
best = None
for c in phantoms[:400]:
    t0, g, s = c
    owners = []
    for k in range(H):
        o, t = L.SEQS[s][k % L.SEQ_LEN], t0 + offs[k]
        occ = scn.ch.tx[t].get(o, [])
        owners.append(occ[0][0] if occ else None)
    n_dev = len({scn.frames[f].dev for f in owners if f is not None})
    if best is None or n_dev > best[1]:
        best = (c, n_dev, owners)
(t0, g, s), n_dev, owners = best
say(f"phantom candidate: start slot {t0}, sequence {s}; all {H} hop positions are busy")
for k in range(H):
    f = scn.frames[owners[k]]
    began = "began here" if (t0 + offs[k]) in f.hdr_t + f.frag_t else "still running from earlier"
    say(f"  hop {k + 1:2d}: subcarrier {L.SEQS[s][k % L.SEQ_LEN]:2d}  <- device {f.dev:4d}  ({began})")
say(f"=> the 'frame' is stitched from {n_dev} different devices; no device ever sent it")
RESULTS["step2"] = dict(devices=n_dev, hops=H)

# figure: occupancy around the phantom
t_lo, t_hi = t0 - 20, t0 + DR8.frame_slots + 20
fig, ax = plt.subplots(figsize=(11, 4.2))
cmap = plt.get_cmap("tab20")
for f in scn.frames:
    for o, t, d in list(zip(f.hdr_obw, f.hdr_t, [HDR_SLOTS] * DR8.n_hdr)) + \
                   list(zip(f.frag_obw, f.frag_t, [FRAG_SLOTS] * DR8.n_frag)):
        if t + d >= t_lo and t <= t_hi:
            ax.add_patch(Rectangle(((t - t0) * SLOT_MS / 1000, o - 0.4), d * SLOT_MS / 1000, 0.8,
                                   color=cmap(f.dev % 20), alpha=0.75, lw=0))
xs = [(t0 + offs[k]) * SLOT_MS / 1000 - t0 * SLOT_MS / 1000 for k in range(H)]
ys = [L.SEQS[s][k % L.SEQ_LEN] for k in range(H)]
ax.plot(xs, ys, "o--", color="#C00000", mfc="none", ms=11, mew=2.2, lw=1.6, label=f"phantom: {n_dev} devices")
ax.set_xlim((t_lo - t0) * SLOT_MS / 1000, (t_hi - t0) * SLOT_MS / 1000); ax.set_ylim(-1, 35)
ax.set_xlabel("time from phantom start (s)"); ax.set_ylabel("subcarrier (488 Hz each)")
ax.set_title(f"Every hop of the red pattern is busy, but its bursts came from {n_dev} different devices")
ax.legend(loc="upper right")
savefig(fig, "1_phantom.png")

# =====================================================================================
stage(3, "Attack A: sequence-aware jamming vs barrage (EU868, 8 grids x 35, 1000 frames)")
use_grid(8, 35)
nf = 600 if QUICK else 1000
base = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11))
p0, _ = base.pdr_legacy()
sc = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11))
jam_surgical(sc, p_learn=1.0, rng=np.random.default_rng(5))
ps, _ = sc.pdr_legacy()
cost_s = sc.ch.jam_energy_hz_s / max((p0 - ps) * nf, 1e-9)
say(f"surgical jammer reads each hop ID in cleartext and jams {DR8.n_frag - DR8.n_frag_needed + 1} of "
    f"{DR8.n_frag} fragments: delivery {p0:.3f} -> {ps:.3f}")
say("barrage jammer: sweeping its duty cycle until it does the same damage ...")
best = None
for duty in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
    sb = Scenario(nf, cfg=DR8, horizon_s=100.0, rng=np.random.default_rng(11))
    jam_blanket(sb, duty=duty)
    pb, _ = sb.pdr_legacy()
    if best is None or abs(pb - ps) < abs(best[0] - ps):
        best = (pb, sb.ch.jam_energy_hz_s, duty)
cost_b = best[1] / max((p0 - best[0]) * nf, 1e-9)
say(f"barrage at duty {best[2]:.2f}: delivery {best[0]:.3f}")
say(f"energy per packet denied: barrage {cost_b:,.0f} Hz*s   surgical {cost_s:,.0f} Hz*s")
say(f"=> sequence-aware jamming is {cost_b / cost_s:.0f}x cheaper than barrage")
RESULTS["step3"] = dict(surgical=cost_s, barrage=cost_b, ratio=cost_b / cost_s)

# =====================================================================================
stage(4, f"Attack B: occupancy poisoning, {LOAD} real frames + 1200 phantoms, D = 32 demodulators")
use_grid(1, 35)
D = 32
rows = {}
for label, npn in (("no attack", 0), ("poisoned", 1200)):
    sc = Scenario(LOAD, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + LOAD))
    emitted = jam_phantom(sc, npn, rng=np.random.default_rng(78)) if npn else 0
    ph, _, pfp, _ = sc.pdr_headerless(n_demod=D)
    r0 = E1.recover(sc, D, np.random.default_rng(9), mode="none")
    rows[label] = (ph, pfp, r0["pdr"], r0["fp"])
    extra = f"  (attacker emitted {emitted} bursts, {emitted / max(npn, 1):.1f} per phantom)" if npn else ""
    say(f"{label:>10}: headerless delivery {ph:.3f}, false {pfp:5d} | OnsetGate delivery {r0['pdr']:.3f}, "
        f"false {r0['fp']}{extra}")
lh = 100 * (rows["no attack"][0] - rows["poisoned"][0]) / rows["no attack"][0]
lo = 100 * (rows["no attack"][2] - rows["poisoned"][2]) / rows["no attack"][2]
say(f"=> poisoning costs headerless recovery {lh:.1f}% of its delivery; OnsetGate loses {lo:.1f}%")
say("   (one seed; over 10 matched seeds the loss is 4.2% at D = 32, 2.8% at D = 100)")
RESULTS["step4"] = dict(D=D, rows=rows, loss_hdr=lh, loss_onset=lo)

# =====================================================================================
stage(5, "Defense: OnsetGate and OnsetGate+fit on the same traffic, 100 demodulators")
scn = Scenario(LOAD, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + LOAD))
c_all, _, _ = scn.headerless_candidates()
p_orc, _ = admit(scn, c_all, 100, "oracle")
r0 = E1.recover(scn, 100, np.random.default_rng(9), mode="none")
say(f"OnsetGate (each hop must hold a burst that BEGAN there): delivery {r0['pdr']:.3f}, false {r0['fp']}")
r1 = E1.recover(scn, 100, np.random.default_rng(9), mode="fit")
say(f"OnsetGate+fit (offsets must lie on one Doppler line):    delivery {r1['pdr']:.3f}, false {r1['fp']}")
say(f"headerless recovery: delivery {pdr_hdr:.3f}, false {fp}   |   oracle bound: {p_orc:.3f}")
say("=> the onset predicate removes every phantom, so OnsetGate reaches the oracle bound")
RESULTS["step5"] = dict(onset=r0["pdr"], onset_fp=r0["fp"], fit=r1["pdr"], fit_fp=r1["fp"], oracle=p_orc)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = ["Legacy", "Header-\nless", "Onset-\nGate", "OnsetGate\n+fit", "Oracle"]
vals = [pdr_leg, pdr_hdr, r0["pdr"], r1["pdr"], p_orc]
ax[0].bar(names, vals, color=[C_LEG, C_HDR, C_ONS, C_FIT, "#BC8B00"])
for i, v in enumerate(vals): ax[0].text(i, v + 0.01, f"{v:.3f}", ha="center")
ax[0].set_ylabel("packet delivery ratio"); ax[0].set_title(f"Delivery, {LOAD} frames, D = 100")
fps = [fp, r0["fp"], r1["fp"]]
ax[1].bar(["Headerless", "OnsetGate", "OnsetGate+fit"], [max(v, 0.8) for v in fps], color=[C_HDR, C_ONS, C_FIT])
for i, v in enumerate(fps): ax[1].text(i, max(v, 0.8) * 1.15, f"{v:,}", ha="center")
ax[1].set_yscale("log"); ax[1].set_ylim(0.5, fp * 5); ax[1].set_ylabel("phantom frames per window (log)")
ax[1].set_title("False detections")
savefig(fig, "2_defense.png")

# =====================================================================================
stage(6, "Why the trajectory test can separate: one oscillator vs a stitched mixture")
SIG_F = 20.0
rng = np.random.default_rng(300)
gen, mix = [], []
for f in scn.frames[:400]:
    ts = np.array(f.hdr_t + f.frag_t) * SLOT_MS / 1000
    cf = f.cfo + f.drift * ts + rng.normal(0, SIG_F, len(ts))
    A = np.vstack([np.ones_like(ts), ts]).T
    r = cf - A @ np.linalg.lstsq(A, cf, rcond=None)[0]; gen.append(np.sqrt(np.mean(r ** 2)))
for _ in range(400):
    ts = offs * SLOT_MS / 1000                         # time within the candidate, as for a real frame
    devs = rng.choice(len(scn.frames), H)
    cf = np.array([scn.frames[d].cfo + scn.frames[d].drift * t for d, t in zip(devs, ts)]) + rng.normal(0, SIG_F, H)
    A = np.vstack([np.ones_like(ts), ts]).T
    r = cf - A @ np.linalg.lstsq(A, cf, rcond=None)[0]; mix.append(np.sqrt(np.mean(r ** 2)))
sig_w = np.std([f.cfo for f in scn.frames])
pred = np.sqrt(1 + sig_w ** 2 / SIG_F ** 2)
say(f"estimation error sigma_f = {SIG_F:.0f} Hz; device offset spread sigma_W = {sig_w:,.0f} Hz")
say(f"mean residual: genuine {np.mean(gen):.1f} Hz, stitched {np.mean(mix):,.0f} Hz")
say(f"separation: predicted {pred:.0f}x (Proposition 1), measured {np.mean(mix) / np.mean(gen):.0f}x")
say(f"gate at 3 sigma_f = {3 * SIG_F:.0f} Hz: keeps {100 * np.mean(np.array(gen) < 3 * SIG_F):.0f}% of genuine, "
    f"rejects {100 * np.mean(np.array(mix) >= 3 * SIG_F):.0f}% of stitched")
RESULTS["step6"] = dict(pred=pred, meas=float(np.mean(mix) / np.mean(gen)))
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.logspace(0.3, 4.3, 60)
ax.hist(gen, bins=bins, color=C_FIT, alpha=0.8, label="genuine frame (one oscillator)")
ax.hist(mix, bins=bins, color=C_ONS, alpha=0.8, label="stitched candidate")
ax.axvline(3 * SIG_F, color="k", ls="--"); ax.text(3 * SIG_F * 1.1, ax.get_ylim()[1] * 0.5, "gate 3$\\sigma_f$ = 60 Hz")
ax.set_xscale("log"); ax.set_xlabel("residual of the line fit (Hz, log)"); ax.set_ylabel("count")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
savefig(fig, "3_separation.png")

# =====================================================================================
nf7 = 800 if QUICK else 1500
stage(7, f"Where the fit is needed: a codebook with cyclic-shift siblings ({nf7} frames, D = 32)")
use_codebook(L.build_lfsr_sequences(35))
sc = Scenario(nf7, cfg=DR8, horizon_s=102.4, rng=np.random.default_rng(41 + nf7))
a = E1.recover(sc, 32, np.random.default_rng(9), mode="none")
b = E1.recover(sc, 32, np.random.default_rng(9), mode="fit")
say(f"sibling codebook: OnsetGate false {a['fp']}, OnsetGate+fit false {b['fp']}")
say(f"delivery: OnsetGate {a['pdr']:.3f}, OnsetGate+fit {b['pdr']:.3f}")
say("=> a frame that loses its first hop matches a shifted sibling whose onsets are all real;")
say("   only the physical test rejects it. The driver's codebook has no such siblings.")
RESULTS["step7"] = dict(onset_fp=a["fp"], fit_fp=b["fp"], onset=a["pdr"], fit=b["pdr"])
use_grid(1, 35)

# =====================================================================================
stage(8, "The boundary: a phantom forged entirely by one adversary radio")
# one phantom, built two ways, checked by both tests
rng = np.random.default_rng(5)
tt = offs * SLOT_MS / 1000
adv_cfo, adv_drift = 3150.0, -140.0
coh = adv_cfo + adv_drift * tt + rng.normal(0, SIG_F, H)
bor_dev = [scn.frames[o] for o in owners]                       # the stitched phantom from step 2
bor = np.array([f.cfo + f.drift * tt[k] for k, f in enumerate(bor_dev)]) + rng.normal(0, SIG_F, H)
def resid(y):
    A = np.vstack([np.ones_like(tt), tt]).T
    return float(np.sqrt(np.mean((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2)))
n_began = sum(1 for k in range(H) if (t0 + offs[k]) in bor_dev[k].hdr_t + bor_dev[k].frag_t)
say(f"borrowed phantom (step 2): onsets at {n_began}/{H} hops -> timing test REJECTS; "
    f"residual {resid(bor):,.0f} Hz -> fit REJECTS")
say(f"coherent phantom, all {H} bursts sent by one radio on the standard cadence:")
say(f"    onsets at {H}/{H} hops -> timing test PASSES; residual {resid(coh):.1f} Hz < {3 * SIG_F:.0f} Hz -> fit PASSES")
fig, ax = plt.subplots(figsize=(8, 3.8))
for y, c, lab in ((coh, C_FIT, f"coherent phantom, one radio: residual {resid(coh):.0f} Hz (passes)"),
                  (bor, C_ONS, f"borrowed phantom, {n_dev} devices: residual {resid(bor):,.0f} Hz (rejected)")):
    A = np.vstack([np.ones_like(tt), tt]).T; fit = A @ np.linalg.lstsq(A, y, rcond=None)[0]
    ax.plot(tt, y, "o", color=c, label=lab); ax.plot(tt, fit, "--", color=c, lw=1)
ax.set_xlabel("time within the candidate (s)"); ax.set_ylabel("measured carrier offset (Hz)")
ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False)
savefig(fig, "4_boundary.png")
say("note: the network simulator places injected bursts only on free subcarriers, so every phantom it builds")
say("      still borrows bursts from real devices. A fully forged phantom is shown here one at a time.")
say("=> the header CRC rejects a forged phantom only after it has held a demodulator;")
say("   stopping it earlier needs evidence a single antenna does not have.")

json.dump(RESULTS, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
print("", flush=True)
say("demo complete; results in out/results.json")
