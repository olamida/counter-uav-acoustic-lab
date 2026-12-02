"""Synthetic acoustic scenes: quadcopter rotor sound, propagation, distractors, ambient noise.

Everything here is a *simplified, synthetic* model (see README Limitations). Units: pressure in Pa (rms), time in s.
"""
from __future__ import annotations
import numpy as np

FS = 8000                 # sample rate (Hz)
N = 1024                  # frame length (samples): 128 ms
DF = FS / N               # FFT bin width (Hz)
C_SOUND = 343.0           # speed of sound (m/s)
P_REF = 20e-6             # reference pressure (Pa)
FRAME_S = N / FS
FRAMES_PER_HOUR = 3600.0 / FRAME_S
SRC_SPL_1M = 80.0         # ASSUMED total sound level of the drone at 1 m (dB SPL)
FREQS = np.fft.rfftfreq(N, 1 / FS)


def spl_to_rms(db):
    return P_REF * 10 ** (np.asarray(db, float) / 20)


def absorption_db_per_m(f):
    """SIMPLIFIED atmospheric absorption (dB/m): 0.005 dB/m at 1 kHz, growing as f^1.7.
    Order-of-magnitude only; ISO 9613-1 gives the temperature/humidity/pressure-dependent model."""
    return 0.005 * (np.asarray(f, float) / 1000.0) ** 1.7


def received_gain(f, r):
    """Amplitude gain relative to 1 m: spherical spreading (6 dB per doubling) x atmospheric absorption."""
    return (1.0 / np.asarray(r, float)) * 10 ** (-absorption_db_per_m(f) * (np.asarray(r, float) - 1.0) / 20)


# ------------------------------------------------------------------------------------------------ noise
def ambient_shape(wind_frac):
    """Expected-periodogram shape (mean 1 over bins): low-frequency wind noise + gently tilted broadband floor."""
    wind = 1.0 / (1.0 + (FREQS / 60.0) ** 2)
    bb = 1.0 / (1.0 + FREQS / 1500.0)
    return wind_frac * wind / wind.mean() + (1 - wind_frac) * bb / bb.mean()


def shaped_noise(rng, power, shape, n_ch=1):
    g = rng.standard_normal((n_ch, N))
    x = np.fft.irfft(np.fft.rfft(g, axis=-1) * np.sqrt(shape), n=N, axis=-1)
    return x * np.sqrt(power)


# ------------------------------------------------------------------------------------------------ drone
class DroneTones:
    """Four rotors, each a harmonic series of its blade-passing frequency with slow RPM wander."""

    def __init__(self, rng, f0=None):
        self.f0 = float(rng.uniform(100, 280)) if f0 is None else float(f0)
        rows = []
        for j in range(4):
            fj = self.f0 * (1 + rng.uniform(-0.03, 0.03))
            eps, fm, phm = rng.uniform(0.002, 0.015), rng.uniform(0.4, 2.0), rng.uniform(0, 2 * np.pi)
            for k in range(1, 11):
                if k * fj < 0.95 * FS / 2:
                    rows.append((fj, k, k ** -0.9 * rng.uniform(0.7, 1.3), rng.uniform(0, 2 * np.pi), eps, fm, phm))
        a = np.array(rows)
        self.fj, self.k, self.amp, self.ph, self.eps, self.fm, self.phm = a.T
        self.amp = self.amp / np.sqrt(0.5 * (self.amp ** 2).sum())      # unit rms at the reference distance
        self.freq = self.k * self.fj

    def render(self, t, gain):
        """Waveform at times t (any shape (..., n)) with per-tone amplitude gain (relative to unit-rms source)."""
        tt = t[..., None, :]
        env = self.eps[:, None] / (2 * np.pi * self.fm[:, None]) * np.cos(2 * np.pi * self.fm[:, None] * tt + self.phm[:, None])
        phase = 2 * np.pi * self.k[:, None] * self.fj[:, None] * (tt - env) + self.ph[:, None]
        return (self.amp[:, None] * np.asarray(gain)[:, None] * np.sin(phase)).sum(-2)


def drone_power(tones, gain):
    return float((0.5 * (tones.amp * gain) ** 2).sum())


# ------------------------------------------------------------------------------------------------ distractors
def vehicle_wave(rng):
    f0 = rng.uniform(20, 55)
    k = np.arange(1, 41)
    f = k * f0 * (1 + rng.uniform(-0.01, 0.01))
    keep = f < 1500
    k, f = k[keep], f[keep]
    amp = k ** -1.1 * rng.uniform(0.5, 1.5, k.size)
    t = np.arange(N) / FS
    x = (amp[:, None] * np.sin(2 * np.pi * f[:, None] * t + rng.uniform(0, 2 * np.pi, (k.size, 1)))).sum(0)
    road = shaped_noise(rng, 1.0, 1.0 / (1.0 + (FREQS / 600.0) ** 2) * 2.0)[0]
    x = x / np.sqrt((x ** 2).mean()) * np.sqrt(0.7) + road / np.sqrt((road ** 2).mean() + 1e-30) * np.sqrt(0.3)
    return x / np.sqrt((x ** 2).mean())


def bird_wave(rng):
    t = np.arange(N) / FS
    x = np.zeros(N)
    for _ in range(int(rng.integers(2, 5))):
        dur = rng.uniform(0.03, 0.07)
        t0 = rng.uniform(0, FRAME_S - dur)
        fa = rng.uniform(1500, 3000)
        fb = float(np.clip(fa + rng.uniform(-800, 800), 1200, 3800))
        m = (t >= t0) & (t < t0 + dur)
        u = (t[m] - t0) / dur
        ph = 2 * np.pi * (fa * (t[m] - t0) + 0.5 * (fb - fa) / dur * (t[m] - t0) ** 2)
        env = np.hanning(m.sum() + 2)[1:-1]
        seg = np.sin(ph) + (0.3 * np.sin(2 * ph) if max(fa, fb) * 2 < 3900 else 0)
        x[m] += env * seg
    p = (x ** 2).mean()
    return x / np.sqrt(p) if p > 0 else x


CLASSES = ("background", "vehicle", "bird", "drone")


def make_frame(kind, rng, L_amb, snr_db=None, range_m=None, tones=None, t0=0.0,
               mic_xy=None, azimuth=None, wind_frac=None):
    """One frame (or an array frame). Returns (x[M,N], info).

    kind: background | vehicle | bird | drone. `snr_db` = target-to-ambient broadband power ratio at the mic.
    For drones, give either snr_db or range_m (physical model with SRC_SPL_1M, spreading and absorption).
    mic_xy (M,2) metres + azimuth (rad) place a far-field drone for array experiments."""
    wf = float(rng.uniform(0.3, 0.8)) if wind_frac is None else wind_frac
    shape = ambient_shape(wf)
    pn = float(spl_to_rms(L_amb) ** 2)
    M = 1 if mic_xy is None else len(mic_xy)
    x = shaped_noise(rng, pn, shape, M)
    info = dict(kind=kind, shape=shape, pn=pn, wind_frac=wf)
    if kind == "background":
        return x, info
    if kind in ("vehicle", "bird"):
        s = vehicle_wave(rng) if kind == "vehicle" else bird_wave(rng)
        x = x + s[None, :] * np.sqrt(pn * 10 ** (snr_db / 10))
        return x, info
    tones = tones or DroneTones(rng)
    t = t0 + np.arange(N) / FS
    if mic_xy is None:
        delays = np.zeros(1)
    else:
        u = np.array([np.cos(azimuth), np.sin(azimuth)])
        delays = -(np.asarray(mic_xy) @ u) / C_SOUND       # mics nearer the source hear it earlier
    if range_m is not None:
        gain = float(spl_to_rms(SRC_SPL_1M)) * received_gain(tones.freq, range_m)
    else:
        gain = np.full(tones.freq.shape, np.sqrt(pn * 10 ** (snr_db / 10)))
    s = tones.render(t[None, :] - delays[:, None], gain)
    info.update(tones=tones, snr_db=10 * np.log10(drone_power(tones, gain) / pn), f0=tones.f0)
    return x + s, info
