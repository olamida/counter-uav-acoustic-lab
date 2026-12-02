# counter-uav-acoustic-lab

![ci](https://github.com/olamida/counter-uav-acoustic-lab/actions/workflows/ci.yml/badge.svg)

**Question:** can a few microphones and a tiny integer-only model detect and bear on a small quadcopter well enough to protect a pipeline or substation, without
firing on trucks and birds, and what does that cost in compute on a microcontroller? Synthetic acoustics, no hardware.

![Detection, range, false alarms and bearing](figures/fig_hero.png)

## At a glance

![Infographic summarising the counter-uav-acoustic-lab results](figures/infographic.png)

![Animation: Scripted scene built from the repo's synthetic acoustics: the spectrogram, three detector lamps and a bearing dial.](figures/anim_listening.gif)

*Scripted scene built from the repo's synthetic acoustics: the spectrogram, three detector lamps and a bearing dial. Regenerate with `python experiments/make_media.py`.*

## Research context
**Problem.** Small commercial drones can be used to surveil or attack unguarded infrastructure. Radar and optical systems are costly and need power and
line of sight; an acoustic node is cheap, passive and can run for long periods on a small battery, but it has to separate rotor sound from wind, vehicles and birds
using a few thousand operations per frame. This repo asks where that trade-off sits, in a model whose every assumption is visible.

**Methods used.** Harmonic-structure detection (a harmonic-comb score in the spirit of the harmonic product spectrum), a classical energy detector as baseline,
a 12-16-8-4 MLP with integer-only int8 inference (TFLite-style quantisation, see Jacob et al. 2018), and time-delay bearing estimation with GCC-PHAT
(Knapp & Carter 1976) plus least-squares azimuth.

**Industry tools this maps to (next steps, not used here).** Edge Impulse or TFLite Micro for the model, CMSIS-NN or a vendor matrix accelerator for the kernels,
Zephyr or FreeRTOS for the frame loop, GNU Radio or MATLAB for richer signal models. The int8 C code here is the part that moves to a Cortex-M board unchanged.

**Open questions.** (1) Do these margins survive real recordings with Doppler, multipath and wind gusts? (2) Can a fixed threshold be held across seasons and sites?
(3) What is the end-to-end energy per detection decision on a real MCU?

## Method
* **Source model.** Four rotors, each a blade-passing fundamental with up to 10 harmonics and slow RPM wander (f0 100 to 280 Hz). Source level **assumed** 80 dB SPL at 1 m.
* **Propagation.** Spherical spreading (6 dB per doubling) and a *simplified* atmospheric absorption term (not ISO 9613-1).
* **Distractors.** Wind-shaped ambient noise, vehicle engines (harmonic series from 20 to 55 Hz plus road noise) and bird chirps (1.5 to 3.8 kHz sweeps).
* **Detectors**, all thresholds set on background-only frames for a **0.1% per-frame false-alarm rate**: energy; harmonic-comb score; float MLP; int8 MLP.
  Frame = 1024 samples at 8 kHz (128 ms); 12 features per frame.
* **Bearing.** Circular arrays of 3 to 6 microphones, radius 0.05 to 0.4 m, far-field source, GCC-PHAT pairwise delays.

## Results (`results/*.csv`, seeded, about 3 minutes to regenerate)
1. **At equal false-alarm rate on noise alone, the plain energy detector is as sensitive as the MLP** (Pd at -5 dB SNR: energy 0.654, int8 MLP 0.648, comb 0.498; `e1_pd_vs_snr.csv`).
2. **The energy detector is useless around vehicles and birds.** With a vehicle 10 dB above ambient it flagged 100% of frames (`e3_false_alarms.csv`), with a bird at +10 dB 74.7%.
   The comb score flagged 0.15% and 0.3%; the int8 MLP 0.2% and 0.0%. The extra structure, not extra sensitivity, is what the classifier buys.
3. **Range for Pd = 0.9 (assumed 80 dB SPL at 1 m)** at 50 dB SPL ambient: energy 39 m, int8 MLP 38 m, comb 33 m; at 40 dB: 121, 122, 88 m; at 60 dB: 12, 10, below 10 m (`e2_detection_range.csv`). Ambient noise moves the range by an order of magnitude.
4. **int8 costs nothing measurable here:** 4-class accuracy 0.9128 float vs 0.9130 int8; drone recall 0.847 in both (`e4_quantisation.csv`).
   The C implementation matched the NumPy integer reference on all 1000 frames checked (`e4_bitexact.csv`).
5. **Footprint:** 352 MACs per frame; Cortex-M33 936 B flash, 32 B RAM; Cortex-M0+ 872 B with three 64-bit helper calls (`e4_footprint.csv`). Byte counts depend on the clang version; a different build can shift them by a few bytes.
6. **Bearing** (4 microphones, r = 0.1 m): median error 4.3 deg at 0 dB SNR and 1.5 deg at 10 dB (`e5_bearing.csv`). A bigger aperture gives a better median (r = 0.4 m: 0.5 deg at 10 dB)
   **but heavy tails**: its RMS error stays at 41.9 deg because of ambiguous correlation peaks. Report medians and tails together.

## Limitations
* **All acoustics are synthetic.** The 80 dB SPL source level, the absorption law, the distractor models and the wind model are assumptions; real drones, wind gusts, reverberation and Doppler will differ, and results here are not performance claims for any real system.
* One frame is classified at a time; no tracking or temporal smoothing (which would cut false alarms), no multiple drones, no moving-source bearing.
* The model is trained and tested on the same synthetic generator (different seeds); this does not measure generalisation to real recordings.
* The 0.1% per-frame false-alarm target is about 28 false alarms per hour at 7.8 frames per second; real systems need far lower rates, achieved by temporal logic that is not implemented here.
* Footprint is for the inference kernel only, not feature extraction (an FFT, band sums and the comb search), which dominates compute on a real node.

## Reproduce
```bash
pip install numpy matplotlib pytest
PYTHONPATH=src python -m pytest -q tests                     # 14 passed (C bit-exactness needs gcc)
python experiments/run_experiments.py && python experiments/make_figures.py
```
Footprint rows need `clang` and `llvm-size`; they are skipped otherwise.

## How this connects
`tinyml-edge-lab` (same quantisation scheme), `iot-energy-lab` (energy per decision), `gps-denied-nav-lab` and `stc-corridors` (the platform the sensor would protect or cue).

## References
* Knapp, C. H. and Carter, G. C. (1976). The generalized correlation method for estimation of time delay. *IEEE Trans. Acoustics, Speech, and Signal Processing* 24(4).
* Jacob, B. et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR*. [paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)
* Bernardini, A. et al. (2017). Drone detection by acoustic signature identification. *Electronic Imaging* 29(10). [listing](https://library.imaging.org/ei/articles/29/10/art00009)

MIT licensed.
