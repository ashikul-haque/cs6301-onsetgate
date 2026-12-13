# OnsetGate: Securing Headerless Frame Recovery in Satellite IoT

CS 6301.002 final project, Fall 2026.
Group: Md Ashikul Haque (dal949726), Josh Mckone (jam190005), Sahas Sharma (sxs210541).

LR-FHSS gateways recover frames that lost every header by searching the public set of 384
hopping sequences for a hop pattern whose subcarriers are all busy. Nothing checks that one device
sent that pattern. This package contains our simulator, two attacks that follow from the public
sequence (sequence-aware jamming and occupancy poisoning), our defense (OnsetGate and
OnsetGate+fit), the 8-step demo we presented, and every experiment behind the report.

The report is [`report/report.pdf`](report/report.pdf). Everything runs in simulation: **no radio
hardware is needed.** Over-the-air validation is future work, and the project does not include a
defense against the jamming attack (Attack A); it measures that attack only.

## 1. Quick start with Docker (recommended)

Requirements: Docker (any recent version, Linux, macOS or Windows; about 600 MB of disk for the image).

Get the code either from the repository or from the submitted zip (same content):

```bash
git clone https://github.com/ashikul-haque/cs6301-onsetgate.git   # or: unzip cs6301-onsetgate.zip
cd cs6301-onsetgate
docker build -t onsetgate .
mkdir -p out
docker run --rm -v "$PWD/out:/project/demo/out" onsetgate
```

The last command runs the demo (about 40 s) and prints each step. Its last lines should read

```
Comparing out/results.json with results/reference/demo/results.json:
    MATCH: every value equals the reference
```

The four figures, `results.json` and the log are then in `./out/`.

If `./out/` stays empty although the comparison printed `MATCH`, Docker could not share that folder
with its VM. Docker Desktop and colima share only some folders by default (colima shares your home
directory), so clone or unzip the package somewhere under your home directory, or add the folder in
Docker's file-sharing settings.

To rerun experiments in the container (see Section 3 for names and run times):

```bash
mkdir -p results/reproduced
docker run --rm -v "$PWD/results/reproduced:/project/results/reproduced" onsetgate \
       scripts/reproduce_results.sh E3 E24 E29 E36
```

Each experiment prints `MATCH` when every number equals the copy in `results/reference/`.

## 2. Running without Docker

Requirements: Python 3.9 to 3.12 and `pip`. Tested on macOS 15 (Python 3.9.6) and in the Docker
image (Debian, Python 3.11).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python scripts/run_demo.sh            # the 8-step demo, writes demo/out/
PYTHON=.venv/bin/python scripts/run_demo.sh --video    # also rebuilds demo/out/demo_video.mp4
PYTHON=.venv/bin/python scripts/reproduce_results.sh   # every experiment (about 10 hours, mostly E35; see below)
```

`requirements.txt` pins the versions that produced the reference results (NumPy 2.0.2,
Matplotlib 3.9.4). Other NumPy versions run correctly, but a different random-number stream can
change the last digits, in which case `compare_results.py` reports the differing entries.

## 3. What reproduces what

All experiments except E18 use Semtech's reference-driver codebook (`LRFHSS_CODEBOOK=driver`).
E18 uses the cyclic-shift codebook (`LRFHSS_CODEBOOK=testbed`), because it measures the
trajectory test where it matters (report Section VII-G). The scripts set both, with fixed seeds. Run times were measured on an Apple M-series laptop with several experiments running at once, so a
lone run is somewhat faster; the Docker image on the same machine takes about the same. All of them
together take about 10 hours run one after another, most of it E35. Leave E35 out for a run of about 2.5 hours.

| Name | Script (`sim/`) | Report | What it measures | Run time |
|---|---|---|---|---|
| demo | `../demo/run_demo.py` | Figs. 1, 3, 4, 5 | the 8 presentation steps, one seed | 40 s |
| E3 | `E3_separation_model.py` | VII-F, Prop. 1 | predicted vs measured fit separation | 1 s |
| E23 | `E23_driver_main.py` | Table III | delivery and false detections, 200 to 2500 frames, 10 seeds | 15 min |
| E24 | `E24_jamming_matched.py` | VII-D | Attack A vs barrage, EU868 and US915 | 2 min |
| E26 | `E26_onset_tolerance.py` | VII-I | onset matching widened by 1 and 2 slots | 2.5 min |
| E29 | `E29_shift_siblings.py` | VII-G | shifted-sequence matches in two codebooks | 1 s |
| E31 | `E31_capture_sensitivity.py` | VII-I | capture margins 6, 3, 0 dB | 45 s |
| E33 | `E33_single_radio_adversary.py` | VII-G | fit on a codebook with shifted sequences, one-radio attacker | 21 min |
| E34 | `E34_earlydrop_baseline.py` | Table IV | Early-Drop under poisoning | 3 min |
| E36 | `E36_poison_budget_matched.py` | Table IV | poisoning vs demodulator budget, 10 seeds | 7 min |
| E40a | `E40a_fp_decompose.py` | VII-C | self-alias vs foreign false detections | 30 s |
| E40b | `E40b_nms_baseline.py` | VII-C | headerless recovery with duplicate merging | 1 min |
| E44 | `E44_capture.py` | VII-I | onsets hidden under capture; onset-or-occupied rule | 1 min |
| E27 | `E27_codebook_crossover.py` | VII-G | fit on shifted vs Semtech codebook, 1500 frames, 10 seeds | 39 min |
| E18 | `E18_sigmaf_falsepos.py` | VII-G | fit at sigma_f from 20 to 400 Hz, on the cyclic-shift codebook | 36 min |
| E30 | `E30_reproduce_fraire.py` | IX | our baseline at the published operating point | 1 s |
| E35 | `E35_fraire_random_seq.py` | IX | same, with 512 random sequences per run | about 8 h (measured while sharing the CPU with five other runs) |

`scripts/reproduce_results.sh` with no arguments runs all of them in this order; give names to run
a subset. Logs go to `results/reproduced/<script>.log`. The script docstrings record why each
experiment exists; a few mention internal names from earlier drafts (SigBind = OnsetGate+fit).

## 4. Package layout

```
sim/                 simulator and experiments (all written for this project)
  lrfhss_sim.py        network, LR-FHSS PHY, Semtech codebook port, jammers, collision model
  E1_mechanism_ablation.py, E2_stronger_baseline.py   receivers and admission rules
  ct_core.py           continuous-time variant used by E44
  E*.py                one script per experiment, each writes E*.json
demo/
  run_demo.py          the 8-step demo shown in the presentation
  make_video.py        rebuilds the demo video from demo/out/demo_log.txt
  slides/LR-FHSS_Final.pdf   final presentation slides
scripts/
  run_demo.sh          run the demo and compare with the reference
  reproduce_results.sh run experiments and compare with the reference
  compare_results.py   number-by-number JSON comparison
results/reference/   JSON, figures, log and video exactly as used in the report
report/              report source (main.tex), figures, bibliography, report.pdf
third_party/semtech/ Semtech's lr_fhss_mac.c, the reference for our codebook port
Dockerfile           the demo environment
```

## 5. The demo, step by step

`run_demo.py` prints each step with its elapsed time:

1. A congested network of 800 devices: headerless recovery finds every real frame plus about 4000 false candidates.
2. One false candidate traced back: its 16 busy hop positions came from 11 devices (Fig. 1 of the report).
3. Attack A: the sequence-aware jammer denies every frame for 20x less energy than barrage.
4. Attack B: 1200 injected phantoms at D = 32; headerless recovery loses delivery, OnsetGate loses none.
5. OnsetGate and OnsetGate+fit against the oracle bound.
6. Proposition 1: predicted and measured separation of the line-fit residual.
7. A codebook with cyclic-shift sequences, where the fit is needed.
8. The boundary: a phantom that one radio forges entirely passes both tests.

`--quick` halves the loads (about 15 s); its numbers will not match the reference.

Note for reading step 1: Section VII-C of the report shows that almost all of the false candidates
in steps 1 and 5 are the same real frame matched again at a later slot, and that a duplicate-merging
rule gives headerless recovery the same delivery as OnsetGate without an attack. The demo prints the
counts without that breakdown; `E40a` and `E40b` produce it.

## 6. External code, tools and data

| Item | Use | License / source |
|---|---|---|
| `third_party/semtech/lr_fhss_mac.c` | reference for the hop-sequence generator we ported to Python in `sim/lrfhss_sim.py:build_driver_sequences` (not compiled or linked) | Semtech, Clear BSD License, from https://github.com/Lora-net/sx126x_driver (v2.5.0) |
| NumPy, Matplotlib | simulation and figures | BSD / PSF-based, from PyPI |
| Pillow, imageio, imageio-ffmpeg | video rebuild only (`make_video.py`); imageio-ffmpeg downloads an ffmpeg binary | HPND, BSD-2, BSD-2 (ffmpeg: LGPL/GPL) |
| `python:3.11-slim`, `fonts-dejavu-core` | Docker base image and fonts for the video | Docker Official Image; DejaVu fonts license |

No datasets are used: every input is generated by the simulator from fixed seeds. The algorithms
we compare against (headerless recovery of Fraire et al., Early-Drop of Maldonado et al.) are our own
reimplementations from their papers, cited in the report.

## 7. Building the report

```bash
cd report
pdflatex main && bibtex main && pdflatex main && pdflatex main   # needs TeX Live with IEEEtran
python3 mkfig_gap.py                                             # regenerates figs/fig_gap.pdf
```

The other report figures are copies of the demo output in `results/reference/demo/`.

## 8. Hardware

None. All results are from simulation; radio-hardware validation is future work (report Section X).
