"""All experiments for counter-uav-acoustic-lab. Deterministic (seeded). Writes results/*.csv. ~2-3 min."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cuas.acoustics import *
from cuas.data import frames_of, feats_batched, make_dataset
from cuas import mlp
from cuas.codegen import build_host, c_logits, footprint
from cuas.array import circular_array, estimate_azimuth, angle_err_deg

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
FA = 1e-3            # per-frame false-alarm target used to calibrate every threshold
N_BG = 20000


def write(name, rows):
    with open(f"{OUT}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- model
Xtr, ytr = make_dataset(2000, 1)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
params = mlp.train((Xtr - mu) / sd, ytr, seed=0)
qm = mlp.quantise_model(params, (Xtr - mu) / sd)


def scores(F):
    """Detector scores for a feature dict. Larger = more drone-like."""
    z = (F["feat"] - mu) / sd
    lf = mlp.forward(params, z)
    li = mlp.int_logits(qm, z)
    return {"energy": F["energy_db"], "comb": F["comb"],
            "mlp_float": lf[:, 3] - lf[:, :3].max(1), "mlp_int8": (li[:, 3] - li[:, :3].max(1)).astype(float)}


DET = ("energy", "comb", "mlp_float", "mlp_int8")


def calibrate(L_amb, seed):
    rng = np.random.default_rng(seed)
    X, _ = frames_of("background", N_BG, rng, L_amb)
    S = scores(feats_batched(X))
    return {d: float(np.quantile(S[d], 1 - FA)) for d in DET}, S


def det_frames(kind, n, rng, L_amb, **kw):
    X, snr = frames_of(kind, n, rng, L_amb, **kw)
    return scores(feats_batched(X)), snr


# ---------------------------------------------------------------- E1 Pd vs SNR + ROC
thr, bgS = calibrate(50, 10)
rows, roc = [], []
SNRS = np.arange(-20, 10.1, 2.5)
for s in SNRS:
    S, _ = det_frames("drone", 500, np.random.default_rng(int(1000 + s * 10)), 50, snr_db=float(s))
    for d in DET:
        rows.append(dict(snr_db=float(s), detector=d, pd=float((S[d] > thr[d]).mean()), threshold=thr[d], per_frame_fa_target=FA, n=500))
    if s == -5.0:
        for d in DET:
            for q in np.linspace(0.5, 0.9995, 80):
                t = np.quantile(bgS[d], q)
                roc.append(dict(snr_db=-5.0, detector=d, fa=float((bgS[d] > t).mean()), pd=float((S[d] > t).mean())))
write("e1_pd_vs_snr.csv", rows)
write("e1_roc_snr-5.csv", roc)
print("E1 done", flush=True)

# ---------------------------------------------------------------- E2 Pd vs range (physical model)
RANGES = np.geomspace(10, 800, 12)
rows, summ = [], []
for L in (40, 50, 60):
    thr2, _ = calibrate(L, 20 + L)
    for r in RANGES:
        S, snr = det_frames("drone", 300, np.random.default_rng(int(r * 7 + L)), L, range_m=float(r))
        for d in ("energy", "comb", "mlp_int8"):
            rows.append(dict(ambient_db_spl=L, range_m=round(float(r), 1), detector=d, pd=float((S[d] > thr2[d]).mean()), mean_snr_db=float(np.mean(snr)), n=300))
write("e2_pd_vs_range.csv", rows)
for L in (40, 50, 60):
    for d in ("energy", "comb", "mlp_int8"):
        rr = [(x["range_m"], x["pd"]) for x in rows if x["ambient_db_spl"] == L and x["detector"] == d]
        rg, pd = np.array([a for a, _ in rr]), np.array([b for _, b in rr])
        if pd[0] < 0.9:
            res = "<10"
        elif pd[-1] >= 0.9:
            res = ">800"
        else:
            k = int(np.argmax(pd < 0.9))
            f = (pd[k - 1] - 0.9) / (pd[k - 1] - pd[k])
            res = f"{np.exp(np.log(rg[k - 1]) + f * (np.log(rg[k]) - np.log(rg[k - 1]))):.0f}"
        summ.append(dict(ambient_db_spl=L, detector=d, range_m_at_pd_0p9=res))
write("e2_detection_range.csv", summ)
print("E2 done", flush=True)

# ---------------------------------------------------------------- E3 false alarms on distractors
rows = []
rng = np.random.default_rng(300)
Sbg, _ = det_frames("background", 5000, rng, 50)
for d in DET:
    rows.append(dict(source="background", snr_db="", detector=d, per_frame_rate=float((Sbg[d] > thr[d]).mean()), per_hour=float((Sbg[d] > thr[d]).mean() * FRAMES_PER_HOUR), n=5000))
for kind in ("vehicle", "bird"):
    for s in (0, 10, 20):
        S, _ = det_frames(kind, 2000, np.random.default_rng(310 + s), 50, snr_db=float(s))
        for d in DET:
            r = float((S[d] > thr[d]).mean())
            rows.append(dict(source=kind, snr_db=s, detector=d, per_frame_rate=r, per_hour=r * FRAMES_PER_HOUR, n=2000))
write("e3_false_alarms.csv", rows)
print("E3 done", flush=True)

# ---------------------------------------------------------------- E4 float vs int8, bit-exactness, footprint
Xte, yte = make_dataset(1000, 2)
z = (Xte - mu) / sd
pf = mlp.forward(params, z).argmax(1)
li = mlp.int_logits(qm, z)
pi = li.argmax(1)
rows = []
for name, p in (("float32", pf), ("int8", pi)):
    row = dict(model=name, accuracy=float((p == yte).mean()))
    for c, k in enumerate(CLASSES):
        row[f"recall_{k}"] = float((p[yte == c] == c).mean())
    rows.append(row)
lib, d = build_host(qm)
mism = 0
for i in range(0, len(z), 4):
    mism += int(not np.array_equal(c_logits(lib, mlp.quantise_input(qm, z[i])), li[i]))
write("e4_quantisation.csv", rows)
fp = footprint(qm, d)
W = sum(l["W"].size for l in qm["layers"]); B = sum(l["b"].size for l in qm["layers"])
for r in fp:
    r.update(macs_per_inference=mlp.n_macs(), weights_int8_bytes=W, bias_int32_bytes=4 * B)
write("e4_footprint.csv", fp)
write("e4_bitexact.csv", [dict(frames_checked=len(range(0, len(z), 4)), c_vs_numpy_mismatches=mism)])
print("E4 done", flush=True)

# ---------------------------------------------------------------- E5 bearing
rows = []
rng = np.random.default_rng(500)
cfgs = [("n_mics", m, 0.1) for m in (3, 4, 6)] + [("radius", 4, rr) for rr in (0.05, 0.2, 0.4)]
for sweep, M, R in cfgs:
    xy = circular_array(M, R)
    for s in (-15, -10, -5, 0, 5, 10, 15):
        err = []
        for _ in range(200):
            az = rng.uniform(0, 2 * np.pi)
            x, _ = make_frame("drone", rng, 50, snr_db=float(s), mic_xy=xy, azimuth=az)
            err.append(angle_err_deg(estimate_azimuth(x, xy), az))
        err = np.array(err)
        rows.append(dict(sweep=sweep, n_mics=M, radius_m=R, snr_db=s, rmse_deg=float(np.sqrt((err ** 2).mean())), median_deg=float(np.median(err)),
                         p90_deg=float(np.quantile(err, 0.9)), n=200))
write("e5_bearing.csv", rows)
print("E5 done", flush=True)
