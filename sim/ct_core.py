"""Continuous-time LR-FHSS channel for the EWSN experiments.

No slot grid: frame starts, burst onsets and the onset tolerance tau are real-valued seconds.
One 35-OBW grid, DR8 frame of 3 header replicas (233.472 ms) and 13 fragments (102.4 ms), need 5
clean fragments (the network-level rule used in the earlier experiments; lrfhss_fec.py gives the
exact rule for the 14-fragment frame).

Hop patterns
  public : sequence s of the Semtech driver codebook (384 sequences), sequence id in the header
  keyed  : 16 channels drawn from a PRF of (device key, frame counter); nothing on air names them

Receiver (OnsetGate over an expected pattern set)
  a candidate is (pattern id, start t) such that every hop k has a measured onset on its channel
  within +/-tau of t + off_k; candidates for the same pattern id within one frame duration are
  merged, and each admitted candidate holds one of D demodulators for the frame duration (FCFS).
"""
import hashlib
import numpy as np
import lrfhss_sim as L

HDR_S, FRAG_S = 0.233472, 0.1024
import os as _os
N_HDR = 3
N_FRAG = int(_os.environ.get("CT_NFRAG", "14"))   # 14 = 24-byte DR8 payload in the driver
NEED = 6 if N_FRAG == 14 else 5                        # >= 6 clean of 14 decodes 0.99 (E42)
NH = N_HDR + N_FRAG
OFFS = np.concatenate([np.arange(N_HDR) * HDR_S, N_HDR * HDR_S + np.arange(N_FRAG) * FRAG_S])
DURS = np.array([HDR_S] * N_HDR + [FRAG_S] * N_FRAG)
FRAME_S = N_HDR * HDR_S + N_FRAG * FRAG_S
N_CH = 35
DRIVER = L.build_driver_sequences(n_channels=N_CH)[:, :NH].astype(np.int64)
BIG = 1.0e5


def keyed_pattern(dev, fcnt, n_ch=N_CH):
    """PRF(K_dev, fcnt) -> 16 channels. SHA-512 stands in for AES-CMAC under the session key."""
    h = hashlib.sha512(f"K{dev}|{fcnt}".encode()).digest()
    return np.frombuffer(h[:NH * 2], dtype=np.uint16).astype(np.int64) % n_ch


class Air:
    def __init__(self, horizon_s, rng, sigma_on=0.3e-3):
        self.H, self.rng, self.sigma_on = horizon_s, rng, sigma_on
        self.b_t, self.b_e, self.b_c, self.b_fid, self.b_pw, self.b_hop = [], [], [], [], [], []
        self.frames = []          # dicts: fid, t0, pid, pat, pw

    def add_frame(self, t0, pid, pat, pw=0.0):
        fid = len(self.frames)
        self.frames.append(dict(fid=fid, t0=t0, pid=pid, pat=pat, pw=pw))
        for k in range(NH):
            self.add_burst(t0 + OFFS[k], DURS[k], int(pat[k]), fid, pw, k)
        return fid

    def add_burst(self, t, dur, ch, fid=-1, pw=0.0, hop=-1):
        self.b_t.append(t); self.b_e.append(t + dur); self.b_c.append(ch)
        self.b_fid.append(fid); self.b_pw.append(pw); self.b_hop.append(hop)

    def finalize(self, onset_margin_db=None):
        """onset_margin_db: if set, a burst's onset is observed only when its power is at least
        -margin dB relative to the bursts already on that channel at that instant (a weak start on
        top of a strong burst is not seen). None observes every onset."""
        self.t = np.array(self.b_t); self.e = np.array(self.b_e); self.c = np.array(self.b_c)
        self.fid = np.array(self.b_fid); self.pw = np.array(self.b_pw); self.hop = np.array(self.b_hop)
        vis = np.ones(self.t.size, bool)
        if onset_margin_db is not None:
            maxdur = float(np.max(self.e - self.t))
            for ch in np.unique(self.c):
                idx = np.nonzero(self.c == ch)[0]
                idx = idx[np.argsort(self.t[idx])]
                ts, es, pw = self.t[idx], self.e[idx], self.pw[idx]
                lo = np.searchsorted(ts, ts - maxdur)
                for a in range(idx.size):
                    w = np.arange(lo[a], a)
                    w = w[es[w] > ts[a]]
                    if w.size and pw[a] - 10 * np.log10(np.sum(10 ** (pw[w] / 10))) < -onset_margin_db:
                        vis[idx[a]] = False
        self.onset_vis = vis
        # occupancy index: per channel, bursts sorted by start with the running maximum of their ends
        o = np.lexsort((self.t, self.c))
        self.occ_key = self.c[o] * BIG + self.t[o]
        self.occ_c = self.c[o]
        pm = np.empty(o.size)
        for ch in np.unique(self.c):
            sel = np.nonzero(self.occ_c == ch)[0]
            pm[sel] = np.maximum.accumulate(self.e[o][sel])
        self.occ_pmax = pm
        on = self.t + self.rng.normal(0, self.sigma_on, self.t.size)
        key = (self.c * BIG + on)[vis]
        self.okey = np.sort(key)
        return self

    def ongoing(self, ch, x, guard):
        """Is channel ch occupied at time x by a burst that started before x - guard?"""
        i = np.searchsorted(self.occ_key, ch * BIG + x - guard) - 1
        ok = i >= 0
        i = np.maximum(i, 0)
        return ok & (self.occ_c[i] == ch) & (self.occ_pmax[i] > x)

    def search_om(self, pats, tau, m_min, merge_s=None):
        """Onset-or-masked OnsetGate: hop k is satisfied by an observed onset within tau, or by an
        ongoing burst on its channel that could hide the onset. At least m_min hops need a real onset.
        Anchors on each of the first NH - m_min + 1 hops."""
        if merge_s is None:
            merge_s = 2 * tau + 2e-3
        allc = []
        for a in range(NH - m_min + 1):
            first = {}
            for m in range(pats.shape[0]):
                first.setdefault(int(pats[m, a]), []).append(m)
            T, M = [], []
            for ch, ms in first.items():
                lo, hi = np.searchsorted(self.okey, [ch * BIG, (ch + 1) * BIG])
                ts = self.okey[lo:hi] - ch * BIG - OFFS[a]
                if ts.size:
                    T.append(np.repeat(ts, len(ms))); M.append(np.tile(ms, ts.size))
            if not T:
                continue
            t0 = np.concatenate(T); m = np.concatenate(M)
            n_on = np.zeros(t0.size, int)
            for k in range(NH):
                x = t0 + OFFS[k]
                target = pats[m, k] * BIG + x
                i = np.minimum(np.searchsorted(self.okey, target - tau), self.okey.size - 1)
                on = np.abs(self.okey[i] - target) <= tau
                sat = on | self.ongoing(pats[m, k], x, tau)
                n_on += on
                keep = sat & (n_on + (NH - 1 - k) >= m_min)
                t0, m, n_on = t0[keep], m[keep], n_on[keep]
                if t0.size == 0:
                    break
            allc += list(zip(m.tolist(), t0.tolist()))
        allc.sort(key=lambda x: (x[0], x[1]))
        out, last = [], {}
        for mm, tt in allc:
            if mm in last and tt - last[mm] < merge_s:
                continue
            last[mm] = tt
            out.append((mm, tt))
        return out

    def search_miss(self, pats, tau, miss, merge_s=None):
        """OnsetGate that tolerates up to `miss` hops without an observed onset. Anchors on each of
        the first miss+1 hops, counts matching hops, keeps candidates with >= NH - miss matches."""
        if miss == 0:
            return self.search(pats, tau, merge_s)
        if merge_s is None:
            merge_s = 2 * tau + 2e-3
        allc = []
        for a in range(miss + 1):
            first = {}
            for m in range(pats.shape[0]):
                first.setdefault(int(pats[m, a]), []).append(m)
            T, M = [], []
            for ch, ms in first.items():
                lo, hi = np.searchsorted(self.okey, [ch * BIG, (ch + 1) * BIG])
                ts = self.okey[lo:hi] - ch * BIG - OFFS[a]
                if ts.size:
                    T.append(np.repeat(ts, len(ms))); M.append(np.tile(ms, ts.size))
            if not T:
                continue
            t0 = np.concatenate(T); m = np.concatenate(M)
            cnt = np.zeros(t0.size, int)
            for k in range(NH):
                target = pats[m, k] * BIG + t0 + OFFS[k]
                i = np.minimum(np.searchsorted(self.okey, target - tau), self.okey.size - 1)
                cnt += np.abs(self.okey[i] - target) <= tau
                keep = cnt + (NH - 1 - k) >= NH - miss
                t0, m, cnt = t0[keep], m[keep], cnt[keep]
            allc += list(zip(m.tolist(), t0.tolist()))
        allc.sort(key=lambda x: (x[0], x[1]))
        out, last = [], {}
        for mm, tt in allc:
            if mm in last and tt - last[mm] < merge_s:
                continue
            last[mm] = tt
            out.append((mm, tt))
        return out

    # ------------------------------------------------------------------ search
    def search(self, pats, tau, merge_s=None):
        """pats: (M, NH) expected patterns. Returns list of (pattern index, start time).
        merge_s: candidates of one pattern closer than this are one frame. Keyed patterns are unique
        per (device, counter), so the whole frame duration is used; public sequences repeat across
        devices, so only a few ms."""
        if merge_s is None:
            merge_s = 2 * tau + 2e-3
        first = {}
        for m in range(pats.shape[0]):
            first.setdefault(int(pats[m, 0]), []).append(m)
        A_t, A_m = [], []
        for ch, ms in first.items():
            lo, hi = np.searchsorted(self.okey, [ch * BIG, (ch + 1) * BIG])
            ts = self.okey[lo:hi] - ch * BIG
            if ts.size == 0:
                continue
            A_t.append(np.repeat(ts, len(ms))); A_m.append(np.tile(ms, ts.size))
        if not A_t:
            return []
        t0 = np.concatenate(A_t); m = np.concatenate(A_m)
        for k in range(1, NH):
            target = pats[m, k] * BIG + t0 + OFFS[k]
            i = np.searchsorted(self.okey, target - tau)
            i = np.minimum(i, self.okey.size - 1)
            ok = np.abs(self.okey[i] - target) <= tau
            t0, m = t0[ok], m[ok]
            if t0.size == 0:
                return []
        # merge candidates of the same pattern within one frame duration
        order = np.lexsort((t0, m))
        out, last = [], {}
        for j in order:
            mm, tt = int(m[j]), float(t0[j])
            if mm in last and tt - last[mm] < merge_s:
                continue
            last[mm] = tt
            out.append((mm, tt))
        return out

    # ------------------------------------------------------------------ decoding
    def clean_mask(self, capture_db=None, partial_r=None):
        """Per burst: usable fraction of the burst (1 clean, 0 lost). With partial_r=None a burst is
        lost on any overlap (or on SIR < capture_db). With partial_r=True the burst keeps the part
        before the first overlapping onset (the soft decoder's erasure model)."""
        n = self.t.size
        frac = np.ones(n)
        maxdur = float(np.max(self.e - self.t))
        for ch in np.unique(self.c):
            idx = np.nonzero(self.c == ch)[0]
            idx = idx[np.argsort(self.t[idx])]
            ts, es, pw = self.t[idx], self.e[idx], self.pw[idx]
            lo = np.searchsorted(ts, ts - maxdur, side="left")
            hi = np.searchsorted(ts, es, side="left")
            for a in range(idx.size):
                w = np.arange(lo[a], hi[a])
                w = w[(w != a) & (es[w] > ts[a])]
                if w.size == 0:
                    continue
                if capture_db is not None:
                    interf = 10 * np.log10(np.sum(10 ** (pw[w] / 10)))
                    if pw[a] - interf >= capture_db:
                        continue
                if partial_r:
                    first = max(ts[a], np.min(ts[w]))
                    frac[idx[a]] = (first - ts[a]) / (es[a] - ts[a])
                else:
                    frac[idx[a]] = 0.0
        return frac

    def decodable(self, capture_db=None):
        frac = self.clean_mask(capture_db)
        ok = np.zeros(len(self.frames), bool)
        for f in self.frames:
            sel = (self.fid == f["fid"]) & (self.hop >= N_HDR)
            ok[f["fid"]] = (frac[sel] >= 1.0).sum() >= NEED
        return ok


def deliver(air, cands, pid_of_pattern, D, tau, ok):
    """FCFS over candidates. A delivery is an admitted candidate that is a real, decodable frame."""
    real = {}
    for f in air.frames:
        real.setdefault(f["pid"], []).append(f)
    busy, n_ok, n_false, admitted = [], 0, 0, 0
    for m, t in sorted(cands, key=lambda x: x[1]):
        busy = [b for b in busy if b > t]
        if len(busy) >= D:
            continue
        busy.append(t + FRAME_S); admitted += 1
        hit = [f for f in real.get(pid_of_pattern[m], []) if abs(f["t0"] - t) <= tau + 5 * air.sigma_on]
        if hit:
            n_ok += int(ok[hit[0]["fid"]])
        else:
            n_false += 1
    return n_ok, n_false, admitted


# ---------------------------------------------------------------------- codec-based decoding
_CODEC = {}


def decodable_codec(air, partial=False, interleaver="driver", capture_db=None, rng=None):
    """Decode every frame with the transcribed driver codec (lrfhss_fec.py), noiseless erasures.
    The codec frame has 14 fragments; frames in this module have N_FRAG fragments, so fragment j of
    the codec maps to fragment j of the frame (N_FRAG must be 14 for an exact match).
    partial=False: a touched fragment is erased whole. partial=True: bits after the first
    overlapping onset are erased, bits before it are kept."""
    from lrfhss_fec import Codec
    rng = rng or np.random.default_rng(0)
    if "c" not in _CODEC:
        _CODEC["c"] = Codec(24, "1/3")
        _CODEC["drv"] = _CODEC["c"].perm.copy()
    cd = _CODEC["c"]
    assert N_FRAG == cd.n_frag, (N_FRAG, cd.n_frag)
    frac = air.clean_mask(capture_db, partial_r=partial)
    ok = np.zeros(len(air.frames), bool)
    for f in air.frames:
        sel = np.nonzero((air.fid == f["fid"]) & (air.hop >= N_HDR))[0]
        fr = np.ones(N_FRAG)
        fr[air.hop[sel] - N_HDR] = frac[sel]
        if (fr >= 1.0).sum() == N_FRAG:
            ok[f["fid"]] = True
            continue
        cd.perm = _CODEC["drv"] if interleaver == "driver" else rng.permutation(cd.n_coded)
        pl = rng.integers(0, 256, cd.nb).tolist()
        air_bits, _ = cd.encode(pl)
        llr = 8.0 * (1 - 2.0 * air_bits)
        keep_ms = fr[cd.frag_of] * FRAG_S * 1e3
        llr[cd.time_ms >= keep_ms] = 0.0
        ok[f["fid"]] = cd.decode(llr)[1]
    cd.perm = _CODEC["drv"]
    return ok
