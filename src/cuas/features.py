"""Frame features and detector scores: energy detector, harmonic-comb (HPS-style) score, 12-feature vector for the MLP.
All functions work on a batch of frames X with shape (F, N)."""
from __future__ import annotations
import numpy as np
from .acoustics import FS, N, DF, FREQS, P_REF

WIN = np.hanning(N)
WIN_POW = float((WIN ** 2).sum())
NB = N // 2 + 1
HALF = 20                                       # half width (bins) of the local-mean whitening window
BANDS_HZ = (0, 100, 200, 400, 800, 1500, 2500, 4000)
BAND_IDX = [(int(round(a / DF)), int(round(b / DF))) for a, b in zip(BANDS_HZ[:-1], BANDS_HZ[1:])]
EN_LO, EN_HI = int(round(100 / DF)), int(round(2000 / DF))
H = 6                                           # harmonics in the comb score
TOL = 0.05                                      # +-5 % window around k*f0 (four rotors differ by up to +-3 %)
F0_BINS = np.arange(int(round(90 / DF)), int(round(320 / DF)) + 1)
F0_HZ = F0_BINS * DF
N_FEAT = 12


def _comb_index():
    ks = np.arange(1, H + 1)
    centre = np.rint(F0_BINS[:, None] * ks[None, :]).astype(int)                    # (F0, H)
    hw = np.maximum(1, np.rint(TOL * centre)).astype(int)
    off = np.arange(-hw.max(), hw.max() + 1)
    idx = np.clip(centre[:, :, None] + off[None, None, :], 0, NB - 1)
    mask = np.abs(off)[None, None, :] <= hw[:, :, None]
    return idx, mask


_IDX, _MASK = _comb_index()


def periodogram(X):
    """|FFT|^2 of the Hann-windowed frame, scaled so that white noise of variance s2 has mean s2 per bin."""
    return np.abs(np.fft.rfft(X * WIN, axis=-1)) ** 2 / WIN_POW


def _local_mean(P):
    pad = np.pad(P, ((0, 0), (HALF, HALF)), mode="reflect")
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=-1)
    return (c[:, 2 * HALF + 1:] - c[:, :-(2 * HALF + 1)]) / (2 * HALF + 1)


def whiten(P):
    """Noise-floor normalisation: divide by a local trimmed mean (two passes, peaks clipped at 3x the local mean)."""
    m1 = _local_mean(P)
    m2 = _local_mean(np.minimum(P, 3 * m1))
    return P / (m2 + 1e-30)


def comb_score(W):
    """Harmonic-comb score: max over f0 candidates of the mean log of the largest whitened bin near each of H harmonics."""
    v = np.where(_MASK[None], W[:, _IDX], 0.0)                                      # (F, F0, H, off)
    s = np.log(np.maximum(v.max(-1), 1e-6)).mean(-1)                                # (F, F0)
    return s.max(-1), F0_HZ[s.argmax(-1)]


def features(X):
    """Returns dict(energy_db, comb, f0, feat) for frames X (F, N)."""
    X = np.atleast_2d(X)
    P = periodogram(X)
    W = whiten(P)
    comb, f0 = comb_score(W)
    en = 10 * np.log10(P[:, EN_LO:EN_HI].sum(1) / (EN_HI - EN_LO) / P_REF ** 2 + 1e-12)
    tot = P.sum(1) + 1e-30
    rel = np.stack([np.log10(P[:, a:b].sum(1) / tot + 1e-9) for a, b in BAND_IDX], 1)          # 7
    level = 10 * np.log10(P.mean(1) / P_REF ** 2 + 1e-12)
    flat = np.log(P + 1e-30).mean(1) - np.log(P.mean(1) + 1e-30)
    peak = np.log(W.max(1) + 1e-6)
    cnt = (W > 8).sum(1).astype(float)
    feat = np.column_stack([rel, level, comb, flat, peak, cnt])
    return dict(energy_db=en, comb=comb, f0=f0, feat=feat)
