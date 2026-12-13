"""Render the demo video from a real run of run_demo.py.

The terminal panel replays out/demo_log.txt line by line, slowed down so it can be read; every
line keeps the elapsed time the simulator printed. Each figure appears when the run wrote it.

Usage:  python3 run_demo.py > out/demo_log.txt
        .venv/bin/python make_video.py            (writes out/demo_video.mp4)
"""
import os, re
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
W, Hh, FPS = 1920, 1080, 10
# macOS fonts when present (the submitted video used them), otherwise DejaVu, which the Docker
# image installs (fonts-dejavu-core) and most Linux systems ship.
_MAC = os.path.exists("/System/Library/Fonts/Menlo.ttc")
_DJV = "/usr/share/fonts/truetype/dejavu/"
if _MAC:
    MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 19)
    MONO_B = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 19, index=1)
    SANS = lambda n, b=False: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", n, index=1 if b else 0)
else:
    MONO = ImageFont.truetype(_DJV + "DejaVuSansMono.ttf", 18)
    MONO_B = ImageFont.truetype(_DJV + "DejaVuSansMono-Bold.ttf", 18)
    SANS = lambda n, b=False: ImageFont.truetype(_DJV + ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), n)
ORANGE, NAVY, BG, TERM = (255, 102, 0), (31, 78, 121), (255, 255, 255), (24, 26, 31)

CAPTION = {
 1: "A congested network: 800 devices on one grid. Headerless recovery finds every real frame, plus five phantom frames for each one.",
 2: "One phantom traced back: its 16 busy hop positions were filled by different devices, and most bursts began earlier, not at the hop.",
 3: "Attack A reads the cleartext hop ID and jams only 9 of 13 fragments. It denies packets for 20x less energy than barrage.",
 4: "Attack B injects phantom patterns. They take demodulators from real frames; OnsetGate admits none and loses nothing.",
 5: "The onset predicate removes every phantom, so OnsetGate reaches the oracle bound. The fit has nothing left to remove here.",
 6: "Why the trajectory fit works: one oscillator leaves a 20 Hz residual, a stitched mixture about 4,700 Hz. The analysis predicts the ratio.",
 7: "On a codebook with cyclic-shift siblings, the onset test leaves false matches that only the physical fit removes.",
 8: "The boundary: a phantom that one radio transmits entirely by itself passes both tests. A single antenna cannot stop it.",
}
STEP_TITLE = {1: "A congested LR-FHSS network", 2: "Who sent that fragment?", 3: "Attack A: sequence-aware jamming",
 4: "Attack B: occupancy poisoning", 5: "Defense: OnsetGate and OnsetGate+fit", 6: "Why the trajectory test separates",
 7: "Where the fit is needed", 8: "The boundary: a fully forged phantom"}


def card_for(step, text):
    g = lambda p: (re.search(p, text) or [None, None])[1] if re.search(p, text) else None
    if step == 1 and g(r"=> ([\d.]+) phantom"): return (g(r"=> ([\d.]+) phantom") + " phantoms", "for every frame actually sent")
    if step == 2 and g(r"stitched from (\d+)"): return (g(r"stitched from (\d+)") + " devices", "in one recovered 'frame'")
    if step == 3 and g(r"is (\d+)x cheaper"): return (g(r"is (\d+)x cheaper") + "x cheaper", "energy per packet denied, vs barrage")
    if step == 4 and g(r"headerless recovery ([\d.]+)%"):
        return (g(r"headerless recovery ([\d.]+)%") + "%  vs  " + g(r"OnsetGate loses ([\d.]+)%") + "%", "delivery lost: headerless vs OnsetGate")
    if step == 5 and g(r"false (\d+)   \|"): return (g(r"false (\d+)   \|") + "  ->  0", "phantoms: headerless vs OnsetGate")
    if step == 6 and g(r"measured (\d+)x"): return (g(r"measured (\d+)x") + "x  vs  " + g(r"predicted (\d+)x") + "x", "separation: measured vs Proposition 1")
    if step == 7 and g(r"OnsetGate false (\d+)"): return (g(r"OnsetGate false (\d+)") + "  ->  " + g(r"fit false (\d+)"), "false matches: onset only vs + fit")
    if step == 8 and "PASSES" in text: return ("passes both tests", "one radio, one oscillator, standard cadence")
    return None


def wrap(text, font, width, draw):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if draw.textlength(t, font=font) <= width: cur = t
        else: lines.append(cur); cur = w_
    return lines + [cur]


def frame(step, lines, fig, title_card=None):
    im = Image.new("RGB", (W, Hh), BG); d = ImageDraw.Draw(im)
    if title_card:
        d.text((W // 2, 380), title_card[0], font=SANS(64, True), fill=ORANGE, anchor="mm")
        for k, t in enumerate(title_card[1:]):
            d.text((W // 2, 480 + 56 * k), t, font=SANS(34), fill=NAVY, anchor="mm")
        return np.asarray(im)
    d.rectangle([0, 0, W, 8], fill=ORANGE)
    d.text((40, 30), f"Step {step} of 8", font=SANS(26, True), fill=ORANGE)
    d.text((200, 30), STEP_TITLE.get(step, ""), font=SANS(26, True), fill=NAVY)
    for k, t in enumerate(wrap(CAPTION.get(step, ""), SANS(26), W - 80, d)[:2]):
        d.text((40, 74 + 34 * k), t, font=SANS(26), fill=(40, 40, 40))
    tx0, ty0, tx1, ty1 = 30, 160, 1130, 1050
    d.rounded_rectangle([tx0, ty0, tx1, ty1], 14, fill=TERM)
    for c, x in zip(((255, 95, 86), (255, 189, 46), (39, 201, 63)), (54, 80, 106)):
        d.ellipse([x - 7, ty0 + 16, x + 7, ty0 + 30], fill=c)
    d.text((140, ty0 + 12), "python3 run_demo.py", font=MONO, fill=(170, 170, 170))
    y = ty0 + 50; maxl = 38; shown = []
    for ln in lines:
        cur = ""
        for w_ in ln.split(" "):
            t = (cur + " " + w_) if cur != "" else w_
            if d.textlength(t, font=MONO) <= tx1 - tx0 - 40 or cur == "": cur = t
            else: shown.append(cur); cur = "          " + w_
        shown.append(cur)
    for ln in shown[-maxl:]:
        col, f = (220, 220, 220), MONO
        if "=>" in ln: col, f = (255, 170, 80), MONO_B
        elif "STEP" in ln: col, f = (120, 180, 255), MONO_B
        elif "REJECTS" in ln or "PHANTOMS" in ln: col = (255, 130, 120)
        elif "PASSES" in ln: col = (130, 220, 140)
        d.text((tx0 + 20, y), ln, font=f, fill=col); y += 22.6
    c = card_for(step, "\n".join(lines))
    if c:
        d.rounded_rectangle([1160, 160, W - 30, 380], 16, fill=(253, 233, 217), outline=ORANGE, width=3)
        d.text(((1160 + W - 30) // 2, 245), c[0], font=SANS(64, True), fill=ORANGE, anchor="mm")
        d.text(((1160 + W - 30) // 2, 325), c[1], font=SANS(28), fill=NAVY, anchor="mm")
    if fig:
        img = Image.open(fig).convert("RGB")
        bw, bh = W - 1190, 640
        s = min(bw / img.width, bh / img.height); img = img.resize((int(img.width * s), int(img.height * s)))
        im.paste(img, (1160 + (bw - img.width) // 2, 400 + (bh - img.height) // 2))
    d.text((W - 40, Hh - 26), "simulation replay of a real run; times in brackets are the simulator's own",
           font=SANS(18), fill=(128, 128, 128), anchor="rm")
    return np.asarray(im)


log = open(os.path.join(OUT, "demo_log.txt")).read().splitlines()
writer = imageio.get_writer(os.path.join(OUT, "demo_video.mp4"), fps=FPS, codec="libx264", quality=8,
                            macro_block_size=8)
hold = lambda arr, sec: [writer.append_data(arr) for _ in range(int(sec * FPS))]
hold(frame(0, [], None, ("Demo: OnsetGate in Simulation",
                        "Who Sent That Fragment? Securing Headerless Frame Recovery in Satellite IoT",
                        "Md Ashikul Haque  ·  Josh Mckone  ·  Sahas Sharma",
                        "python3 run_demo.py  ·  driver codebook  ·  recorded December 1, 2026")), 5)
step, buf, fig = 0, [], None
for ln in log:
    m = re.search(r"STEP (\d+)\. (.*)", ln)
    if m:
        if step: hold(frame(step, buf, fig), 3.5)
        step = int(m.group(1)); buf, fig = [], None
    if ln.startswith("=" * 10): continue
    buf.append(ln)
    if "figure written:" in ln:
        fig = os.path.join(HERE, ln.split("figure written:")[1].strip())
    if not step: continue
    pause = 0.35 if "hop " in ln and "<-" in ln else 1.4
    if "=>" in ln: pause = 3.5
    if "figure written" in ln: pause = 5.0
    hold(frame(step, buf, fig), pause)
hold(frame(step, buf, fig), 4)
hold(frame(0, [], None, ("End of demo", "Code: demo/run_demo.py  ·  figures and results in demo/out/")), 3)
writer.close()
print("wrote out/demo_video.mp4")
