import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 110})
COL = {"energy": "#c0392b", "comb": "#1f77b4", "mlp_int8": "#2a9d4a", "mlp_float": "#7f7f7f"}
LAB = {"energy": "Energy detector", "comb": "Harmonic comb", "mlp_int8": "int8 MLP"}


def rd(n):
    return list(csv.DictReader(open(f"{R}/{n}")))


e1, e2, e3, e5 = rd("e1_pd_vs_snr.csv"), rd("e2_pd_vs_range.csv"), rd("e3_false_alarms.csv"), rd("e5_bearing.csv")

fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
a = ax[0, 0]
for d in LAB:
    r = [x for x in e1 if x["detector"] == d]
    a.plot([float(x["snr_db"]) for x in r], [float(x["pd"]) for x in r], "-o", ms=3.5, color=COL[d], label=LAB[d])
a.set(xlabel="Drone-to-ambient power ratio at the microphone (dB)", ylabel="Detection probability per frame", title="(a) Detection vs SNR at 0.1% false alarms", ylim=(-.02, 1.02))
a.legend(loc="lower right", frameon=False)
a = ax[0, 1]
for d in LAB:
    r = [x for x in e2 if x["detector"] == d and x["ambient_db_spl"] == "50"]
    a.plot([float(x["range_m"]) for x in r], [float(x["pd"]) for x in r], "-o", ms=3.5, color=COL[d], label=LAB[d])
a.set_xscale("log"); a.axhline(.9, color="k", lw=.8, ls=":")
a.text(10.5, .915, "Pd = 0.9", fontsize=8.5)
a.set(xlabel="Range (m), assumed 80 dB SPL at 1 m, 50 dB SPL ambient", ylabel="Detection probability per frame", title="(b) Detection vs range", ylim=(-.02, 1.02))
a.legend(loc="lower left", frameon=False)
a = ax[1, 0]
srcs = [("vehicle", "10"), ("vehicle", "20"), ("bird", "10"), ("bird", "20")]
w = .26
for i, d in enumerate(LAB):
    v = []
    for s, snr in srcs:
        r = [x for x in e3 if x["source"] == s and x["snr_db"] == snr and x["detector"] == d][0]
        v.append(max(float(r["per_frame_rate"]), 3e-4))
    a.bar(np.arange(4) + (i - 1) * w, v, w, color=COL[d], label=LAB[d])
a.set_yscale("log"); a.set_ylim(1e-4, 60)
a.axhline(1e-3, color="k", lw=.9, ls=":", label="Design target 10$^{-3}$")
a.set_xticks(range(4)); a.set_xticklabels([f"{s}\n+{n} dB" for s, n in srcs])
a.set(ylabel="Frames flagged (per frame; floor = 3e-4)", title="(c) False alarms on distractors (not drones)")
a.legend(loc="upper center", frameon=False, ncol=2, fontsize=8.5)
a = ax[1, 1]
for M, c in ((3, "#d98c1f"), (4, "#1f77b4"), (6, "#2a9d4a")):
    r = [x for x in e5 if x["sweep"] == "n_mics" and int(x["n_mics"]) == M]
    a.plot([float(x["snr_db"]) for x in r], [float(x["median_deg"]) for x in r], "-o", ms=3.5, color=c, label=f"{M} mics")
a.set_yscale("log")
a.set(xlabel="Drone-to-ambient power ratio per microphone (dB)", ylabel="Median bearing error (degrees)", title="(d) Bearing error, circular array r = 0.1 m")
a.legend(loc="upper right", frameon=False)
fig.suptitle("Acoustic detection and bearing of a synthetic quadcopter: what a 12-feature int8 model buys", fontsize=13, fontweight="bold")
fig.savefig(f"{F}/fig_hero.png", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
for R_, c in ((0.05, "#d98c1f"), (0.1, "#1f77b4"), (0.2, "#2a9d4a"), (0.4, "#c0392b")):
    r = [x for x in e5 if int(x["n_mics"]) == 4 and abs(float(x["radius_m"]) - R_) < 1e-9]
    r.sort(key=lambda x: float(x["snr_db"]))
    ax[0].plot([float(x["snr_db"]) for x in r], [float(x["median_deg"]) for x in r], "-o", ms=3.5, color=c, label=f"r = {R_} m")
    ax[1].plot([float(x["snr_db"]) for x in r], [float(x["rmse_deg"]) for x in r], "-o", ms=3.5, color=c, label=f"r = {R_} m")
ax[0].set_yscale("log")
ax[0].set(xlabel="SNR per microphone (dB)", ylabel="Median error (degrees)", title="Larger aperture: better typical accuracy")
ax[1].set(xlabel="SNR per microphone (dB)", ylabel="RMS error (degrees)", title="...but heavy tails (ambiguous peaks)")
ax[0].legend(frameon=False); ax[1].legend(frameon=False)
fig.savefig(f"{F}/fig_aperture.png", dpi=170)
plt.close(fig)
