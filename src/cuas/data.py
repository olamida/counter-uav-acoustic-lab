"""Labelled frame generation for training/testing and for the experiments."""
from __future__ import annotations
import numpy as np
from .acoustics import make_frame, CLASSES
from .features import features

SNR_RANGE = {"background": (0, 0), "vehicle": (-5, 25), "bird": (-5, 20), "drone": (-12, 15)}


def frames_of(kind, n, rng, L_amb, snr_db=None, range_m=None):
    X, snr = [], []
    for _ in range(n):
        s = snr_db() if callable(snr_db) else snr_db
        x, info = make_frame(kind, rng, L_amb() if callable(L_amb) else L_amb, snr_db=s if range_m is None else None, range_m=range_m)
        X.append(x[0])
        snr.append(info.get("snr_db", np.nan))
    return np.array(X), np.array(snr)


def feats_batched(X, bs=500):
    outs = [features(X[i:i + bs]) for i in range(0, len(X), bs)]
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def make_dataset(n_per_class, seed):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for c, kind in enumerate(CLASSES):
        lo, hi = SNR_RANGE[kind]
        X, _ = frames_of(kind, n_per_class, rng, lambda: rng.uniform(40, 60), snr_db=lambda: rng.uniform(lo, hi))
        Xs.append(X)
        ys.append(np.full(n_per_class, c))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    f = feats_batched(X)
    return f["feat"], y
