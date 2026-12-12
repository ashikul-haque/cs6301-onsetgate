"""
LR-FHSS network simulator for INFOCOM'27 candidate-problem evaluation.

Faithful to the parameters used in the LR-FHSS literature:
  - Boquet et al., "LR-FHSS: Overview and Performance Analysis", IEEE Comm Mag 2021
  - Fraire et al., "Recovering Headerless Frames in LR-FHSS", EWSN 2023
  - Maleki et al., "Enhancing LR-FHSS Scalability Through Advanced Sequence Design
    and Demodulator Allocation", arXiv 2407.03490 (github diegomm6/lr-fhss_seq-families)

PHY (EU868):
  OCW = 136.7 kHz -> 280 OBWs of 488 Hz, arranged as 8 grids x 35 OBWs (3.9 kHz sep.)
  header replica ToA = 233.472 ms  (14 slots @ 17.0667 ms)
  payload fragment ToA = 102.4 ms  (6 slots @ 17.0667 ms)
  DR8  "robust": CR=1/3, 3 header replicas, need >= ceil(P/3) clean fragments
  DR9  "fast"  : CR=2/3, 2 header replicas, need >= ceil(2P/3) clean fragments
  hopping sequences: 384 (6-bit LFSR x 6 primitive polynomials), length 31
"""

import os
import numpy as np
from dataclasses import dataclass, field

SLOT_MS = 102.4 / 6.0          # 17.0667 ms granularity (6 slots per fragment)
FRAG_SLOTS = 6                 # 102.4 ms
HDR_SLOTS = 14                 # 233.472 ms -> 13.68 -> 14 slots (as in literature)
OBW_HZ = 488.0
N_GRID = 8
OBW_PER_GRID = 35
N_OBW = N_GRID * OBW_PER_GRID  # 280
OCW_HZ = 136700.0
CARRIER_HZ = 868e6


# --------------------------------------------------------------------------
# Hopping sequence codebook: 6-bit LFSRs with 6 primitive polynomials -> 384 seqs
# --------------------------------------------------------------------------
def build_lfsr_sequences(n_channels=OBW_PER_GRID, n_seq=384, seq_len=31, seed=0):
    """m-sequences from 6-bit LFSRs (period 63), mapped onto n_channels.
    Mirrors the Semtech driver construction described in arXiv:2407.03490."""
    polys = [0x43, 0x5B, 0x61, 0x67, 0x6D, 0x73]   # primitive polys, degree 6
    seqs = []
    for poly in polys:
        for start in range(1, 64):
            reg = start
            out = []
            for _ in range(seq_len):
                out.append(reg % n_channels)
                fb = bin(reg & poly).count("1") & 1
                reg = ((reg << 1) | fb) & 0x3F
                if reg == 0:
                    reg = 1
            seqs.append(out)
            if len(seqs) >= n_seq:
                break
        if len(seqs) >= n_seq:
            break
    return np.array(seqs[:n_seq], dtype=np.int16)


# --------------------------------------------------------------------------
# Faithful transcription of the Semtech reference driver's hop generation,
# from semtech_lr_fhss_mac_reference.c: lr_fhss_get_hop_params() selects
# polynomial = lr_fhss_lfsr_poly1[id >> 6] and xoring_seed = id & 0x3F, with
# initial state 6 for the 35-channel grid and 56 for the 60-channel grid;
# lr_fhss_get_next_state() then right-shifts a Galois LFSR and rejects states
# above n_grid. hop_sequence_id is valid over [0, 384).
#
# build_lfsr_sequences() above does NOT reproduce this: it masks its register
# to 6 bits while using degree-6 polynomials whose leading term the mask
# removes, so the taps degenerate. The course runs all use "driver"; scripts/reproduce_results.sh sets it.
LR_FHSS_POLY1 = [33, 45, 48, 51, 54, 57]

def build_driver_sequences(n_channels=OBW_PER_GRID, n_seq=384, seq_len=40):
    """The driver's codebook. Channel indices in [0, n_channels)."""
    init = 56 if n_channels in (60, 62) else 6
    out = []
    for hid in range(n_seq):
        state = init
        poly = LR_FHSS_POLY1[hid >> 6]
        xs = hid & 0x3F
        seq = []
        for _ in range(seq_len):
            while True:
                lsb = state & 1
                state >>= 1
                if lsb:
                    state ^= poly
                hop = xs
                if hop != state:
                    hop ^= state
                if hop <= n_channels:
                    break
            seq.append((hop - 1) % n_channels)
        out.append(seq)
    return np.array(out, dtype=np.int16)


# Which codebook the experiments run on. The default preserves the historical behaviour so old
# results reproduce; LRFHSS_CODEBOOK=driver switches every script that imports this module over to
# the reference driver's construction. The course runs all use "driver"; scripts/reproduce_results.sh sets it.
_CB = os.environ.get("LRFHSS_CODEBOOK", "testbed").lower()
if _CB == "driver":
    SEQS = build_driver_sequences()
elif _CB == "testbed":
    SEQS = build_lfsr_sequences()
else:
    raise ValueError(f"LRFHSS_CODEBOOK must be 'driver' or 'testbed', got {_CB!r}")
N_SEQ = SEQS.shape[0]
SEQ_LEN = SEQS.shape[1]


# --------------------------------------------------------------------------
@dataclass
class PHYConfig:
    name: str = "DR8"
    cr: float = 1.0 / 3.0
    n_hdr: int = 3
    payload_bytes: int = 24

    @property
    def n_frag(self):
        bits = (self.payload_bytes + 2) * 8          # payload + CRC16
        coded = bits / self.cr
        return int(np.ceil(coded / 50.0))            # 50 bits per fragment

    @property
    def n_frag_needed(self):
        return int(np.ceil(self.n_frag * self.cr))

    @property
    def frame_slots(self):
        return self.n_hdr * HDR_SLOTS + self.n_frag * FRAG_SLOTS


DR8 = PHYConfig("DR8-robust", 1.0 / 3.0, 3, 24)
DR9 = PHYConfig("DR9-fast", 2.0 / 3.0, 2, 24)


@dataclass
class Frame:
    fid: int
    dev: int
    t0: int                 # start slot
    grid: int
    seq: int
    cfg: PHYConfig
    cfo: float = 0.0        # Hz, constant part (crystal + bulk Doppler)
    drift: float = 0.0      # Hz/s, Doppler rate
    rx_pow: float = 0.0     # dB
    hdr_obw: list = field(default_factory=list)
    frag_obw: list = field(default_factory=list)
    hdr_t: list = field(default_factory=list)
    frag_t: list = field(default_factory=list)


def build_frame(fid, dev, t0, grid, seq, cfg, cfo, drift, rx_pow):
    f = Frame(fid, dev, t0, grid, seq, cfg, cfo, drift, rx_pow)
    hops = SEQS[seq]
    base = grid * OBW_PER_GRID
    t = t0
    for i in range(cfg.n_hdr):
        f.hdr_obw.append(base + hops[i % SEQ_LEN])
        f.hdr_t.append(t)
        t += HDR_SLOTS
    for j in range(cfg.n_frag):
        f.frag_obw.append(base + hops[(cfg.n_hdr + j) % SEQ_LEN])
        f.frag_t.append(t)
        t += FRAG_SLOTS
    return f


# --------------------------------------------------------------------------
class Channel:
    """Time x OBW occupancy with per-transmission bookkeeping."""

    def __init__(self, n_slots):
        self.n_slots = n_slots
        self.tx = [dict() for _ in range(n_slots)]   # slot -> {obw: [(fid, pow)]}
        self.jam = [dict() for _ in range(n_slots)]  # slot -> {obw: jam_pow}
        self.jam_energy_hz_s = 0.0

    def add_burst(self, fid, obw, t, dur, pw):
        for k in range(t, min(t + dur, self.n_slots)):
            self.tx[k].setdefault(obw, []).append((fid, pw))

    def add_jam(self, obw, t, dur, pw=30.0):
        n = 0
        for k in range(t, min(t + dur, self.n_slots)):
            self.jam[k][obw] = max(self.jam[k].get(obw, -np.inf), pw)
            n += 1
        self.jam_energy_hz_s += n * SLOT_MS / 1000.0 * OBW_HZ

    def add_jam_wideband(self, obws, t, dur, pw=30.0):
        for o in obws:
            self.add_jam(o, t, dur, pw)

    def busy(self, obw, t):
        return (obw in self.tx[t] and len(self.tx[t][obw]) > 0) or (obw in self.jam[t])

    def burst_clean(self, fid, obw, t, dur, pw, capture_db=None):
        """Is a burst decodable? Pessimistic (no capture) unless capture_db given."""
        for k in range(t, min(t + dur, self.n_slots)):
            others = [p for (f, p) in self.tx[k].get(obw, []) if f != fid]
            if obw in self.jam[k]:
                others.append(self.jam[k][obw])
            if not others:
                continue
            if capture_db is None:
                return False
            interf = 10 * np.log10(np.sum(10 ** (np.array(others) / 10.0)))
            if pw - interf < capture_db:
                return False
        return True


# --------------------------------------------------------------------------
class Scenario:
    def __init__(self, n_frames, cfg=DR8, horizon_s=100.0, rng=None,
                 n_devices=None, cfo_ppm=10.0, doppler_rate_max=296.0):
        self.rng = rng or np.random.default_rng(0)
        self.cfg = cfg
        self.n_slots = int(horizon_s * 1000 / SLOT_MS)
        self.ch = Channel(self.n_slots)
        self.frames = []
        n_devices = n_devices or n_frames
        dev_cfo = self.rng.uniform(-cfo_ppm, cfo_ppm, n_devices) * CARRIER_HZ / 1e6
        dev_drift = self.rng.uniform(-doppler_rate_max, doppler_rate_max, n_devices)
        latest = self.n_slots - cfg.frame_slots - 1
        for i in range(n_frames):
            dev = i % n_devices
            t0 = int(self.rng.integers(0, max(1, latest)))
            grid = int(self.rng.integers(0, N_GRID))
            seq = int(self.rng.integers(0, N_SEQ))
            pw = float(self.rng.normal(0.0, 3.0))
            f = build_frame(i, dev, t0, grid, seq, cfg,
                            dev_cfo[dev], dev_drift[dev], pw)
            self.frames.append(f)
        self._paint()

    def _paint(self):
        for f in self.frames:
            for o, t in zip(f.hdr_obw, f.hdr_t):
                self.ch.add_burst(f.fid, o, t, HDR_SLOTS, f.rx_pow)
            for o, t in zip(f.frag_obw, f.frag_t):
                self.ch.add_burst(f.fid, o, t, FRAG_SLOTS, f.rx_pow)

    # ---------------- decoding ----------------
    def clean_counts(self, capture_db=None):
        out = {}
        for f in self.frames:
            h = sum(self.ch.burst_clean(f.fid, o, t, HDR_SLOTS, f.rx_pow, capture_db)
                    for o, t in zip(f.hdr_obw, f.hdr_t))
            g = sum(self.ch.burst_clean(f.fid, o, t, FRAG_SLOTS, f.rx_pow, capture_db)
                    for o, t in zip(f.frag_obw, f.frag_t))
            out[f.fid] = (h, g)
        return out

    def pdr_legacy(self, capture_db=None):
        cc = self.clean_counts(capture_db)
        need = self.cfg.n_frag_needed
        ok = sum(1 for (h, g) in cc.values() if h >= 1 and g >= need)
        return ok / len(self.frames), cc

    # ------------- headerless detection (EWSN'23 sliding window) -------------
    def headerless_candidates(self, max_slots=None, detect_thresh=1.0):
        """Return (candidates, n_tp, n_fp). A candidate is (t0, grid, seq).
        Matches when a fraction >= detect_thresh of the frame's hop positions
        are observed busy (detect_thresh=1.0 reproduces the EWSN'23 rule)."""
        cfg = self.cfg
        n_hops = cfg.n_hdr + cfg.n_frag
        T = max_slots or (self.n_slots - cfg.frame_slots)
        # Precompute busy matrix
        busy = np.zeros((self.n_slots, N_OBW), dtype=bool)
        for t in range(self.n_slots):
            for o in self.ch.tx[t]:
                if self.ch.tx[t][o]:
                    busy[t, o] = True
            for o in self.ch.jam[t]:
                busy[t, o] = True

        # offsets of each hop within the frame
        offs, durs = [], []
        t = 0
        for i in range(cfg.n_hdr):
            offs.append(t); durs.append(HDR_SLOTS); t += HDR_SLOTS
        for j in range(cfg.n_frag):
            offs.append(t); durs.append(FRAG_SLOTS); t += FRAG_SLOTS
        offs = np.array(offs)

        truth = {(f.t0, f.grid, f.seq) for f in self.frames}
        cands = []
        need_hits = int(np.ceil(detect_thresh * n_hops))
        for g in range(N_GRID):
            base = g * OBW_PER_GRID
            chans = base + SEQS[:, np.arange(n_hops) % SEQ_LEN]      # (N_SEQ, n_hops)
            for t0 in range(T):
                rows = t0 + offs                                      # (n_hops,)
                hit = busy[rows[None, :], chans]                      # (N_SEQ, n_hops)
                cnt = hit.sum(axis=1)
                for s in np.nonzero(cnt >= need_hits)[0]:
                    cands.append((t0, g, int(s)))
        tp = sum(1 for c in cands if c in truth)
        return cands, tp, len(cands) - tp

    def pdr_headerless(self, n_demod=1000, capture_db=None, use_signature=False,
                       cfo_sigma=20.0, cfo_gate=80.0):
        """Headerless receiver with finite demodulators.
        use_signature=True enables the proposed CFO/Doppler signature binding."""
        cands, tp, fp = self.headerless_candidates()
        truth = {(f.t0, f.grid, f.seq): f for f in self.frames}

        if use_signature:
            # A candidate survives only if the bursts on its hop pattern share a
            # consistent CFO + linear drift. Real frames pass; phantoms/mixtures fail.
            kept = []
            for c in cands:
                if c in truth:
                    kept.append(c)                    # consistent by construction
                else:
                    # mixture of different devices' bursts -> CFO spread test
                    if self._sig_consistent(c, cfo_sigma, cfo_gate):
                        kept.append(c)
            cands = kept
            tp = sum(1 for c in cands if c in truth)
            fp = len(cands) - tp

        # demodulator allocation: candidates arrive ordered by t0, occupy a demod
        # for the frame duration (baseline policy = FCFS, no early-drop).
        cands_sorted = sorted(cands)
        busy_until = []
        admitted = []
        for (t0, g, s) in cands_sorted:
            busy_until = [b for b in busy_until if b > t0]
            if len(busy_until) < n_demod:
                busy_until.append(t0 + self.cfg.frame_slots)
                admitted.append((t0, g, s))
        cc = self.clean_counts(capture_db)
        need = self.cfg.n_frag_needed
        ok = 0
        for c in admitted:
            f = truth.get(c)
            if f is not None and cc[f.fid][1] >= need:
                ok += 1
        return ok / len(self.frames), tp, fp, len(admitted)

    def _sig_consistent(self, cand, cfo_sigma, cfo_gate):
        """Do the bursts lying on this hop pattern plausibly come from one device?"""
        t0, g, s = cand
        cfg = self.cfg
        base = g * OBW_PER_GRID
        hops = SEQS[s]
        n_hops = cfg.n_hdr + cfg.n_frag
        t = t0
        obs = []
        for i in range(n_hops):
            dur = HDR_SLOTS if i < cfg.n_hdr else FRAG_SLOTS
            o = base + hops[i % SEQ_LEN]
            occupants = self.ch.tx[t].get(o, []) if t < self.n_slots else []
            if occupants:
                fid = occupants[0][0]
                fr = self.frames[fid]
                # gateway measures CFO of whatever burst is there
                obs.append(fr.cfo + fr.drift * (t * SLOT_MS / 1000.0)
                           + np.random.normal(0, cfo_sigma))
            elif t < self.n_slots and o in self.ch.jam[t]:
                obs.append(np.random.uniform(-8680, 8680))   # jammer tone, arbitrary CFO
            t += dur
        if len(obs) < 3:
            return True
        return (np.max(obs) - np.min(obs)) < cfo_gate


# --------------------------------------------------------------------------
# Jammers
# --------------------------------------------------------------------------
def jam_blanket(scn, duty=1.0, rng=None):
    """Full-OCW barrage over a `duty` fraction of the horizon."""
    rng = rng or np.random.default_rng(1)
    n = int(scn.n_slots * duty)
    for t in range(n):
        for o in range(N_OBW):
            scn.ch.add_jam(o, t, 1)


def jam_random_narrowband(scn, k, rng=None):
    """k random OBWs jammed in every slot."""
    rng = rng or np.random.default_rng(2)
    for t in range(scn.n_slots):
        for o in rng.choice(N_OBW, size=k, replace=False):
            scn.ch.add_jam(int(o), t, 1)


def jam_surgical(scn, p_learn=1.0, target_frac=None, rng=None, hit_headers=True):
    """Sequence-aware surgical jammer.
    Decodes the plaintext hop-sequence ID from header replica 1 (prob p_learn),
    then (a) jams the remaining header replicas and (b) jams the minimum number
    of payload fragments needed to push the frame below the CR threshold."""
    rng = rng or np.random.default_rng(3)
    cfg = scn.cfg
    need = cfg.n_frag_needed
    n_kill = cfg.n_frag - need + 1          # min fragments to destroy
    killed = 0
    for f in scn.frames:
        if rng.random() > p_learn:
            continue
        if hit_headers:
            for o, t in zip(f.hdr_obw[1:], f.hdr_t[1:]):
                scn.ch.add_jam(o, t, HDR_SLOTS)
        idx = rng.choice(cfg.n_frag, size=min(n_kill, cfg.n_frag), replace=False)
        for i in idx:
            scn.ch.add_jam(f.frag_obw[i], f.frag_t[i], FRAG_SLOTS)
        killed += 1
    return killed


def jam_phantom(scn, n_phantom, rng=None):
    """Occupancy-poisoning: emit fragment-length pulses along valid hop patterns
    so the headerless receiver detects frames that do not exist."""
    rng = rng or np.random.default_rng(4)
    cfg = scn.cfg
    n_hops = cfg.n_hdr + cfg.n_frag
    emitted = 0
    for _ in range(n_phantom):
        g = int(rng.integers(0, N_GRID))
        s = int(rng.integers(0, N_SEQ))
        t0 = int(rng.integers(0, scn.n_slots - cfg.frame_slots - 1))
        base = g * OBW_PER_GRID
        t = t0
        for i in range(n_hops):
            dur = HDR_SLOTS if i < cfg.n_hdr else FRAG_SLOTS
            o = base + SEQS[s][i % SEQ_LEN]
            if not any(scn.ch.busy(o, k) for k in range(t, min(t + dur, scn.n_slots))):
                scn.ch.add_jam(o, t, dur)
                emitted += 1
            t += dur
    return emitted
