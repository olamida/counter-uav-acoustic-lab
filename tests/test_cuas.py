import numpy as np, pytest
from cuas.acoustics import (FS, N, received_gain, spl_to_rms, DroneTones, make_frame, absorption_db_per_m,
                            ambient_shape, FREQS, C_SOUND)
from cuas.features import features, periodogram, whiten, comb_score
from cuas.array import gcc_phat, circular_array, estimate_azimuth, angle_err_deg
from cuas.data import make_dataset
from cuas import mlp
import shutil


def test_spherical_spreading_6db_per_doubling():
    f = np.array([100.0])
    g1, g2 = received_gain(f, 10.0), received_gain(f, 20.0)
    drop = 20 * np.log10(g1 / g2)
    assert 6.0 < drop[0] < 6.1                      # 6.02 dB plus a tiny absorption term at 100 Hz


def test_absorption_grows_with_frequency():
    assert absorption_db_per_m(2000) > absorption_db_per_m(500) > 0


def test_ambient_shape_has_unit_mean():
    assert abs(ambient_shape(0.5).mean() - 1) < 0.05


def test_known_tone_gives_high_comb_score_and_correct_f0():
    rng = np.random.default_rng(0)
    t = np.arange(N) / FS
    f0 = 187.5                                         # an exact FFT bin multiple
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 7))
    x = x + 0.05 * rng.standard_normal(N)
    F = features(x[None])
    assert abs(F["f0"][0] - f0) < 10
    noise = features(0.05 * rng.standard_normal((1, N)))
    assert F["comb"][0] > noise["comb"][0] + 1.0


def test_drone_frame_snr_matches_request():
    rng = np.random.default_rng(1)
    x, info = make_frame("drone", rng, 50, snr_db=7.0)
    assert abs(info["snr_db"] - 7.0) < 1e-6


def test_range_model_halving_distance_adds_about_6db():
    rng = np.random.default_rng(2)
    tones = DroneTones(rng, f0=150.0)
    _, a = make_frame("drone", np.random.default_rng(3), 50, range_m=20.0, tones=tones)
    _, b = make_frame("drone", np.random.default_rng(3), 50, range_m=40.0, tones=tones)
    assert 5.5 < a["snr_db"] - b["snr_db"] < 7.5


def test_gcc_phat_recovers_known_delay():
    rng = np.random.default_rng(4)
    s = rng.standard_normal(N + 40)
    d = 5                                              # samples
    x, y = s[20:20 + N], s[20 - d:20 - d + N]          # y lags x by d samples
    tau = gcc_phat(x, y, band=(50.0, 3900.0))
    assert abs(tau - d / FS) < 0.5 / FS


def test_bearing_estimate_on_clean_far_field_drone():
    rng = np.random.default_rng(5)
    xy = circular_array(4, 0.2)
    errs = []
    for az in np.linspace(0.2, 6.0, 6):
        x, _ = make_frame("drone", rng, 40, snr_db=20.0, mic_xy=xy, azimuth=az)
        errs.append(angle_err_deg(estimate_azimuth(x, xy), az))
    assert np.median(errs) < 5.0


def test_angle_error_wraps():
    assert abs(angle_err_deg(0.1, 2 * np.pi - 0.1) - np.degrees(0.2)) < 1e-6


@pytest.fixture(scope="module")
def model():
    X, y = make_dataset(300, 7)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    p = mlp.train((X - mu) / sd, y, seed=0, epochs=40)
    return (X - mu) / sd, y, p, mlp.quantise_model(p, (X - mu) / sd)


def test_int8_agrees_with_float_on_most_frames(model):
    z, y, p, q = model
    agree = (mlp.forward(p, z).argmax(1) == mlp.int_logits(q, z).argmax(1)).mean()
    assert agree > 0.95


def test_quantised_weights_are_int8(model):
    q = model[3]
    for l in q["layers"]:
        assert np.abs(l["W"]).max() <= 127


def test_int_inference_is_deterministic(model):
    z, _, _, q = model
    assert np.array_equal(mlp.int_logits(q, z[:50]), mlp.int_logits(q, z[:50]))


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_c_matches_numpy_bit_exact(model):
    from cuas.codegen import build_host, c_logits
    z, _, _, q = model
    lib, _ = build_host(q)
    li = mlp.int_logits(q, z)
    for i in range(0, 200, 5):
        assert np.array_equal(c_logits(lib, mlp.quantise_input(q, z[i])), li[i])


def test_mac_count_matches_layer_sizes():
    assert mlp.n_macs() == 12 * 16 + 16 * 8 + 8 * 4
