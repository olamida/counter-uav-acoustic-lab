"""Microphone-array bearing estimation: GCC-PHAT pairwise delays (Knapp & Carter 1976) + least-squares azimuth."""
from __future__ import annotations
import numpy as np
from .acoustics import FS, N, C_SOUND, DF

WIN = np.hanning(N)


def gcc_phat(x, y, interp=8, band=(100.0, 2000.0), max_delay=None):
    """Delay (s) by which y lags x. Phase transform, band-limited, parabolic-free sinc-style upsampling by zero padding."""
    X, Y = np.fft.rfft(x * WIN), np.fft.rfft(y * WIN)
    G = np.conj(X) * Y
    G = G / (np.abs(G) + 1e-30)
    f = np.fft.rfftfreq(N, 1 / FS)
    G[(f < band[0]) | (f > band[1])] = 0
    cc = np.fft.irfft(G, n=N * interp)
    cc = np.concatenate([cc[-(N * interp // 2):], cc[:N * interp // 2]])         # lags -N/2 .. N/2 (samples)
    lags = (np.arange(-(N * interp // 2), N * interp // 2)) / (FS * interp)
    if max_delay is not None:
        m = np.abs(lags) <= max_delay
        return float(lags[m][np.argmax(cc[m])])
    return float(lags[np.argmax(cc)])


def circular_array(n_mics, radius):
    a = 2 * np.pi * np.arange(n_mics) / n_mics
    return radius * np.stack([np.cos(a), np.sin(a)], 1)


def estimate_azimuth(frames, mic_xy, **kw):
    """frames (M, N). Pairwise GCC-PHAT delays then least squares for the arrival direction. Returns azimuth (rad)."""
    M = len(mic_xy)
    diam = max(np.linalg.norm(mic_xy[i] - mic_xy[j]) for i in range(M) for j in range(i + 1, M))
    A, b = [], []
    for i in range(M):
        for j in range(i + 1, M):
            tau = gcc_phat(frames[i], frames[j], max_delay=1.05 * diam / C_SOUND + 1 / FS, **kw)
            A.append(mic_xy[j] - mic_xy[i])
            b.append(-C_SOUND * tau)
    v = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return float(np.arctan2(v[1], v[0]))


def angle_err_deg(a, b):
    return np.degrees(np.abs((a - b + np.pi) % (2 * np.pi) - np.pi))
