"""LR-FHSS payload coding chain, transcribed from semtech_lr_fhss_mac_reference.c.

Whitening -> CRC16 -> rate-1/3 convolutional code (K=7, 64 states, 6 zero tail bits)
-> optional puncturing (CR 2/3) -> payload interleaver -> 48-bit fragments with 2 guard bits.

Decoder: soft-input Viterbi over the same trellis. Erased bits carry LLR 0, so a fragment that is
partly overwritten contributes the bits that arrived before the overlap.
Bit time: 50 bits per 102.4 ms fragment, 2.048 ms per bit.
"""
import numpy as np

FRAG_BITS = 48          # payload bits per fragment (plus 2 guard bits on air)
BIT_MS = 102.4 / 50.0

# lr_fhss_viterbi_1_3_table[state][bit] -> 3 output bits, MSB first
_T13 = [(0, 7), (3, 4), (7, 0), (4, 3), (6, 1), (5, 2), (1, 6), (2, 5), (1, 6), (2, 5), (6, 1),
        (5, 2), (7, 0), (4, 3), (0, 7), (3, 4), (4, 3), (7, 0), (3, 4), (0, 7), (2, 5), (1, 6),
        (5, 2), (6, 1), (5, 2), (6, 1), (2, 5), (1, 6), (3, 4), (0, 7), (4, 3), (7, 0), (7, 0),
        (4, 3), (0, 7), (3, 4), (1, 6), (2, 5), (6, 1), (5, 2), (6, 1), (5, 2), (1, 6), (2, 5),
        (0, 7), (3, 4), (7, 0), (4, 3), (3, 4), (0, 7), (4, 3), (7, 0), (5, 2), (6, 1), (2, 5),
        (1, 6), (2, 5), (1, 6), (5, 2), (6, 1), (4, 3), (7, 0), (3, 4), (0, 7)]
T13 = np.array(_T13, dtype=np.int64)
OUT_BITS = np.stack([(T13 >> 2) & 1, (T13 >> 1) & 1, T13 & 1], axis=-1)   # (64, 2, 3)
PUNCT_23 = [1, 1, 0, 0, 1, 0]


def _bits(byts):
    return np.unpackbits(np.frombuffer(bytes(byts), dtype=np.uint8))


def whiten(data):
    lfsr, out = 0xFF, []
    for b in data:
        u = b ^ lfsr
        out.append(((u & 0x0F) << 4) | ((u & 0xF0) >> 4))
        fb = ((lfsr & 0x80) >> 7) ^ ((lfsr & 0x20) >> 5) ^ ((lfsr & 0x10) >> 4) ^ ((lfsr & 0x8) >> 3)
        lfsr = ((lfsr << 1) | fb) & 0xFF
    return out


_CRC16_POLY = 0x755B   # lut[1] = 30043 in the driver


def crc16(data):
    # bitwise form of the driver's table-driven CRC (init 0xFFFF, no reflection, no final xor);
    # validated against the table in the driver by check_crc_table()
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ _CRC16_POLY) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def conv_encode(bits):
    s, out = 0, []
    for b in bits:
        out.extend(OUT_BITS[s, b])
        s = (2 * s + int(b)) % 64
    return np.array(out, dtype=np.uint8)


def interleave_perm(n):
    """perm[j] = index of the coded bit placed at payload position j (guard bits excluded)."""
    step = 0
    while step * step < n:
        step += 1
    step_v, step = step >> 1, step << 1
    pos = st = st0 = 0
    perm = []
    for _ in range(n):
        perm.append(pos)
        pos += step
        if pos >= n:
            st += step_v
            if st >= step:
                st0 += 1
                st = st0
            pos = st
    perm = np.array(perm)
    assert len(set(perm.tolist())) == n, "interleaver is not a permutation"
    return perm


class Codec:
    def __init__(self, payload_bytes=24, cr="1/3"):
        self.nb = payload_bytes
        self.cr = cr
        self.n_info = 8 * (payload_bytes + 2) + 6
        n13 = 3 * self.n_info
        if cr == "1/3":
            self.keep = np.arange(n13)
        else:
            m = np.array(PUNCT_23 * (n13 // 6 + 1))[:n13]
            self.keep = np.nonzero(m)[0]
        self.n_coded = len(self.keep)
        self.perm = interleave_perm(self.n_coded)
        self.n_frag = int(np.ceil(self.n_coded / FRAG_BITS))
        # on-air position of each payload bit: fragment index and bit index inside it (after guards)
        j = np.arange(self.n_coded)
        self.frag_of = j // FRAG_BITS
        self.time_ms = (2 + j % FRAG_BITS) * BIT_MS          # offset from the fragment start

    def encode(self, payload):
        w = whiten(payload)
        c = crc16(w)
        info = np.concatenate([_bits(w + [c >> 8, c & 0xFF]), np.zeros(6, np.uint8)])
        coded13 = conv_encode(info)
        coded = coded13[self.keep]
        return coded[self.perm], info           # on-air payload bits, info bits

    def decode(self, llr_air):
        """llr_air: LLR per on-air payload bit (positive = bit 0). Returns (info_bits, crc_ok)."""
        llr = np.zeros(self.n_coded)
        llr[self.perm] = llr_air
        full = np.zeros(3 * self.n_info)
        full[self.keep] = llr
        L3 = full.reshape(self.n_info, 3)
        sgn = 1.0 - 2.0 * OUT_BITS                       # (64, 2, 3): +1 for bit 0
        pm = np.full(64, -1e18); pm[0] = 0.0
        prev_state = np.zeros((self.n_info, 64), np.int64)
        prev_bit = np.zeros((self.n_info, 64), np.int8)
        src = np.arange(64)
        for i in range(self.n_info):
            bm = (sgn * L3[i]).sum(-1)                   # (64, 2) branch metric
            cand = pm[:, None] + bm                      # from state s with input b
            dst = (2 * src[:, None] + np.array([0, 1])) % 64
            new = np.full(64, -1e18)
            ps = np.zeros(64, np.int64); pb = np.zeros(64, np.int8)
            flat_d, flat_c = dst.ravel(), cand.ravel()
            order = np.argsort(flat_c)                   # ascending, so the best write wins
            new[flat_d[order]] = flat_c[order]
            ps[flat_d[order]] = (order // 2)
            pb[flat_d[order]] = (order % 2)
            pm, prev_state[i], prev_bit[i] = new, ps, pb
        s = 0                                            # trellis terminated by 6 zero bits
        bits = np.zeros(self.n_info, np.uint8)
        for i in range(self.n_info - 1, -1, -1):
            bits[i] = prev_bit[i, s]
            s = prev_state[i, s]
        data = np.packbits(bits[:8 * (self.nb + 2)]).tolist()
        ok = crc16(data[:self.nb]) == (data[self.nb] << 8 | data[self.nb + 1])
        return bits, ok


def check_crc_table(path="../third_party/semtech/lr_fhss_mac.c"):
    import re
    src = open(path).read()
    blk = src[src.index("lr_fhss_payload_crc16_lut[256]"):]
    blk = blk[blk.index("{") + 1:blk.index("};")]
    lut = [int(x) for x in re.findall(r"\b\d+\b", re.sub(r"//.*", "", blk))]
    assert len(lut) == 256, len(lut)

    def crc_tab(data):
        c = 65535
        for b in data:
            c = ((c << 8) ^ lut[((c >> 8) ^ b) & 0xFF]) & 0xFFFF
        return c
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = rng.integers(0, 256, 24).tolist()
        assert crc_tab(d) == crc16(d)
    return True


if __name__ == "__main__":
    check_crc_table()
    cd = Codec(24)
    rng = np.random.default_rng(1)
    pl = rng.integers(0, 256, 24).tolist()
    air, info = cd.encode(pl)
    llr = 4.0 * (1 - 2.0 * air)
    bits, ok = cd.decode(llr)
    print("n_coded", cd.n_coded, "n_frag", cd.n_frag, "clean decode ok:", ok,
          "bit errors:", int((bits != info).sum()))
