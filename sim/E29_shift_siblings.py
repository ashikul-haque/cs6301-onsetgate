"""E29: does the codebook admit shifted matches over a frame?

The paper's explanation for why the trajectory test pays on one codebook and not the other is
structural aliasing: a frame that loses its leading hop fits a sequence that is a cyclic shift of
its own, whose every onset is real, so the onset predicate admits it and only a physical test
rejects it. This counts those pairs directly, over every cyclic shift and both grid sizes.
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np
import lrfhss_sim as L

H = 16   # DR8: 3 header replicas + 13 fragments
out = {}
print(f"E29  shifted-frame matches over all cyclic shifts, {H}-hop DR8 frame", flush=True)
print(f"{'grid':>6} {'codebook':>9} {'seqs':>6} {'matches':>9}", flush=True)
for nc in (35, 60):
    for name, cb in (("testbed", L.build_lfsr_sequences(n_channels=nc)),
                     ("driver", L.build_driver_sequences(n_channels=nc))):
        S, SL = cb.shape
        frames = {tuple(cb[s][i % SL] for i in range(H)) for s in range(S)}
        hits = 0
        for sh in range(1, SL):
            hits += sum(1 for s in range(S)
                        if tuple(cb[s][(i + sh) % SL] for i in range(H)) in frames)
        print(f"{nc:>6} {name:>9} {S:>6} {hits:>9}", flush=True)
        out[f"{name}_{nc}"] = dict(sequences=int(S), shifted_matches=int(hits))
json.dump(out, open("E29_shift_siblings.json", "w"), indent=1)
print("\nwrote E29_shift_siblings.json", flush=True)
