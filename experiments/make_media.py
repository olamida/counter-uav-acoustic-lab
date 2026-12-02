"""Infographic + animation for counter-uav-acoustic-lab. Animation replays a scripted scene built from the repo's own synthetic acoustics, with
thresholds calibrated on background frames (0.1% per-frame false-alarm target) and the int8 MLP trained as in the tests."""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from media_kit import *
from cuas.acoustics import make_frame, DroneTones, FS, N
from cuas.features import features, periodogram
from cuas.array import circular_array, estimate_azimuth
from cuas.data import make_dataset
from cuas import mlp
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
rd = lambda n: list(csv.DictReader(open(os.path.join(RES, n))))
fa = {(r["source"], r["snr_db"], r["detector"]): r for r in rd("e3_false_alarms.csv")}
rng_rows = [r for r in rd("e2_detection_range.csv") if r["ambient_db_spl"] == "50"]; fp = [r for r in rd("e4_footprint.csv") if "M33" in r["target"]][0]


def info():
    g = lambda src, d: float(fa[(src, "10.0", d)]["per_frame_rate"]) if (src, "10.0", d) in fa else float(fa[(src, "10", d)]["per_frame_rate"])
    rg = {r["detector"]: r["range_m_at_pd_0p9"] for r in rng_rows}
    key = [k for k in fa if k[0] == "vehicle" and float(k[1]) == 10.0][0][1]
    ve = float(fa[("vehicle", key, "energy")]["per_frame_rate"]); vc = float(fa[("vehicle", key, "comb")]["per_frame_rate"]); vm = float(fa[("vehicle", key, "mlp_int8")]["per_frame_rate"])
    infographic(os.path.join(FIG, "infographic.png"), kicker="counter-uav-acoustic-lab  |  edge sensing",
        title="Can a few microphones and a tiny model hear a drone coming, without crying wolf at every truck?",
        story="A drone's rotors sing a musical chord: a base note and its overtones. Wind and engines are noisy but not musical in the same way. "
              "This lab builds a synthetic soundscape and compares three listeners: one that only measures loudness, one that looks for the chord, and a small integer-only neural network, with a microphone array to point toward the sound.",
        steps=[("Make the soundscape", "Rotor harmonics, wind, vehicles and birds, with sound fading by distance. All synthetic and clearly labelled."),
               ("Set one false-alarm budget", "Every detector is calibrated on background noise to the same 0.1% per-frame false-alarm rate."),
               ("Test and point", "Measure detection range, false alarms near trucks and birds, and bearing error with a 3 to 6 microphone ring.")],
        stats=[(f"{ve*100:.0f}% vs {vm*100:.1f}%", "frames flagged beside a vehicle 10 dB above ambient: loudness detector vs int8 model"),
               (f"{rg.get('int8_mlp', rg.get('mlp_int8', '?'))} m", f"detection range at 90% for the int8 model at 50 dB ambient (loudness detector: {rg.get('energy','?')} m)"),
               (f"{fp['flash_bytes']} B", f"flash for the whole int8 classifier on a Cortex-M33; {fp['macs_per_inference']} multiply-adds per frame")],
        caveat="All acoustics are synthetic: the 80 dB source level, the absorption law and the distractor models are assumptions, and there are no real recordings, Doppler, multipath or wind gusts. Frame-by-frame decisions, no tracking. Not a performance claim for any real system.",
        accent="teal", repo="github.com/olamida/counter-uav-acoustic-lab")


def anim():
    rng = np.random.default_rng(5); Xb = np.stack([make_frame("background", rng, 50)[0][0] for _ in range(1500)]); fb = features(Xb)
    thr_e, thr_c = np.quantile(fb["energy_db"], 0.999), np.quantile(fb["comb"], 0.999)
    Xd, yd = make_dataset(300, 7); mu, sd = Xd.mean(0), Xd.std(0) + 1e-9; p = mlp.train((Xd - mu) / sd, yd, seed=0, epochs=40); q = mlp.quantise_model(p, (Xd - mu) / sd)
    xy = circular_array(4, 0.1); tones = DroneTones(rng, f0=170.0); frames = []; meta = []
    for t in range(120):
        az = 0.6 + 1.2 * t / 119
        if t < 20: x, _ = make_frame("background", rng, 50, mic_xy=xy, azimuth=az); lab = "ambient"; rngm = None
        elif t < 40: x, _ = make_frame("vehicle", rng, 50, snr_db=10, mic_xy=xy, azimuth=az); lab = "vehicle passing"; rngm = None
        elif t < 55: x, _ = make_frame("bird", rng, 50, snr_db=10, mic_xy=xy, azimuth=az); lab = "bird"; rngm = None
        else:
            r = 120 - 95 * (t - 55) / 64; x, _ = make_frame("drone", rng, 50, range_m=r, tones=tones, t0=t * N / FS, mic_xy=xy, azimuth=az); lab = "drone approaching"; rngm = r
        frames.append(x); meta.append((lab, rngm, az))
    F = features(np.stack([x[0] for x in frames])); P = 10 * np.log10(periodogram(np.stack([x[0] for x in frames])) + 1e-12)
    z = (F["feat"] - mu) / sd; cls = mlp.int_logits(q, z).argmax(1); fmax = 3000; nb = int(fmax / (FS / N))
    fig, _, _ = stage(8.8, 4.9, "Listening for a quadcopter", "Scripted scene from the repo's synthetic acoustics at 50 dB ambient. 128 ms per frame.")
    ax = fig.add_axes([0.08, 0.25, 0.49, 0.54]); ax.set_xlabel("time [s]"); ax.set_ylabel("frequency [Hz]"); W = 50
    im = ax.imshow(np.zeros((nb, W)), origin="lower", aspect="auto", cmap="magma", extent=[0, W * N / FS, 0, fmax], vmin=np.percentile(P[:, :nb], 5), vmax=np.percentile(P[:, :nb], 99.5))
    side = fig.add_axes([0.62, 0.47, 0.35, 0.33]); side.axis("off"); side.set_xlim(0, 1); side.set_ylim(0, 1); lamps = []
    for k, nm in enumerate(("Loudness detector", "Harmonic-chord detector", "int8 neural network")):
        y = 0.80 - k * 0.14; side.text(0.0, y, nm, fontsize=10.5, va="center"); lamps.append(side.add_patch(Circle((0.93, y), 0.045, fc="#d8d2c4", ec="none")))
    scene = side.text(0, 0.22, "", fontsize=13, fontweight="bold", va="center"); rtxt = side.text(0, 0.05, "", fontsize=11, va="center", color=MUTED)
    ang = fig.add_axes([0.70, 0.12, 0.16, 0.26], projection="polar"); ang.set_theta_zero_location("N"); ang.set_theta_direction(-1); ang.set_yticks([]); ang.set_xticks([]); ang.set_ylim(0, 1); fig.text(0.62, 0.30, "bearing\n(microphone ring)", fontsize=9, color=MUTED, va="center")
    (arrow,) = ang.plot([], [], color=ACC["coral"], lw=3); ct = caption(fig, "")
    nfr = 60
    def upd(j):
        i = min(j * 2 + 1, 119)
        lo = max(0, i - W + 1); block = P[lo:i + 1, :nb].T; pad = np.full((nb, W - block.shape[1]), np.nan); im.set_data(np.ma.masked_invalid(np.hstack([pad, block])))
        e, c, m = F["energy_db"][i] > thr_e, F["comb"][i] > thr_c, cls[i] == 3
        for lamp, on in zip(lamps, (e, c, m)): lamp.set_facecolor(ACC["coral"] if on else "#d8d2c4")
        lab, rm, az = meta[i]; scene.set_text(lab); rtxt.set_text(f"range {rm:.0f} m" if rm else "")
        if m or c:
            est = estimate_azimuth(frames[i], xy); arrow.set_data([est, est], [0, 0.95])
        else: arrow.set_data([], [])
        ct.set_text({"ambient": "Quiet: nothing should light up.", "vehicle passing": "A truck is loud, so the loudness lamp can trip; a chord or network lamp would be a false alarm.", "bird": "Bird chirps are bright but not a rotor chord.", "drone approaching": "Faint horizontal lines appear: the rotor chord. Lamps and bearing arrow follow as it nears."}[lab])
    print("gif", render_gif(fig, upd, nfr, os.path.join(FIG, "anim_listening.gif"), fps=10, colors=40, hold_last=12))
if __name__ == "__main__": info(); anim()
