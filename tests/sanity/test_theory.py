"""Known results: rectangular window, pseudo-spectra, tone bound, block-decim attenuation, hierarchical search."""

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core import crlb
from sanity_common import FS, GRID, SPEC, pair, record, run, seed
from reference.direct import caf_direct


# Rectangular window: width of the main lobe and level of the first sidelobe of a zero-padded spectrum.

def test_rectangular_window_main_lobe_and_first_sidelobe():
    n, f0 = 500, 5000.0
    s1, s2 = pair("msk", n, shift=f0, sd=seed(11))
    r = cafest.estimate("fft-zeropad", s1, s2, GridSpec(FS, 0.0, 10e3, 1.0), keep_caf=True)
    a, f = np.abs(r.caf), np.arange(10001.0)
    bin_hz = FS / n
    left = f[(f >= f0 - 1.5 * bin_hz) & (f <= f0 - 0.5 * bin_hz)][np.argmin(a[(f >= f0 - 1.5 * bin_hz) & (f <= f0 - 0.5 * bin_hz)])]
    right = f[(f >= f0 + 0.5 * bin_hz) & (f <= f0 + 1.5 * bin_hz)][np.argmin(a[(f >= f0 + 0.5 * bin_hz) & (f <= f0 + 1.5 * bin_hz)])]
    width = right - left
    side = np.max(a[(f > f0 + bin_hz) & (f < f0 + 2 * bin_hz)]) / a.max()
    level = 20 * np.log10(side)
    record("rectangular-window", "null_to_null_hz", width)
    record("rectangular-window", "first_sidelobe_db", level)
    # rectangular window: first nulls of the Dirichlet kernel at +-fs/N (exactly on the 1 Hz grid), width 2 fs/N within 1%;
    # first sidelobe = max |sin(pi x)/(pi x)| for x in (1, 2) = 0.2172 = -13.26 dB (the 'about -13.3 dB' of the task), finite-N correction ~1/N^2
    assert abs(width - 2 * bin_hz) <= 0.01 * 2 * bin_hz
    assert abs(level - (-13.26)) <= 0.05


# Pseudo-spectrum methods: peak of a single tone, and resolution of two tones half a resolution cell apart.

N12 = 256
ORDER12 = 24


def _tones(freqs, phases, snr_db, sd):
    rng = np.random.default_rng(sd)
    k = np.arange(N12)
    x = sum(np.exp(1j * (2 * np.pi * f * k / FS + p)) for f, p in zip(freqs, phases))
    var = 10 ** (-snr_db / 10)
    return np.ones(N12, complex), x + np.sqrt(var / 2) * (rng.standard_normal(N12) + 1j * rng.standard_normal(N12))


def _local_maxima(a, min_rel, within=None):
    """Indices of local maxima of a that reach min_rel * max(a), optionally only inside the index range `within` = (lo, hi)."""
    i = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    i = i[a[i] >= min_rel * a.max()]
    return i if within is None else i[(i >= within[0]) & (i <= within[1])]


G12 = GridSpec(FS, 0.0, 10e3, 10.0)


@pytest.mark.parametrize("m", SPEC, ids=repr)
def test_pseudo_spectrum_peak_on_a_single_tone(m):
    s1, s2 = _tones([2345.6], [0.3], 30.0, [20261022, 12, 1])
    r = cafest.estimate(m.name, s1, s2, G12, order=ORDER12, **({"nsig": 1} if m.name == "music" else {}))
    record("pseudo-spectrum-single-tone", m.id, r.f_hat - 2345.6)
    # 0.05 bin = 117 Hz; the Burg-based Capon has an error of about 35 x the bound (63 Hz at this N and SNR), the others are within ~5 Hz
    assert abs(r.f_hat - 2345.6) <= 0.05 * FS / N12


def _music_independent(x, p, nsig, freqs):
    """MUSIC in plain NumPy: biased sample autocorrelation, Toeplitz matrix, noise subspace of the p - nsig smallest eigenvalues."""
    n = x.size
    r = np.array([np.sum(x[k:] * np.conj(x[:n - k])) / n for k in range(p)])
    idx = np.arange(p)
    rm = np.where(idx[:, None] >= idx[None, :], r[np.abs(idx[:, None] - idx[None, :])], np.conj(r[np.abs(idx[:, None] - idx[None, :])]))
    w, v = np.linalg.eigh(rm)
    vn = v[:, : p - nsig]
    e = np.exp(2j * np.pi * np.outer(freqs, idx) / FS)
    return 1.0 / np.sum(np.abs(e.conj() @ vn) ** 2, axis=1)


def _two_tone_case(phase, snr_db=30.0):
    spacing = 0.5 * FS / N12
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    s1, s2 = _tones([f1, f2], [0.0, phase], snr_db, [20261022, 12, 2])
    return f1, f2, s1, s2


@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_two_tones_half_a_resolution_cell_apart_periodogram_does_not_resolve(phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    per = cafest.estimate("fft-zeropad", s1, s2, G12, keep_caf=True)
    f = np.arange(G12.n_points) * G12.df
    pk = _local_maxima(np.abs(per.caf), 0.1)
    near = lambda f0: [q for q in pk if abs(f[q] - f0) <= 0.1 * FS / N12]
    record("two-tones", f"periodogram@{phase:.2f}", {"maxima_hz": f[pk]})
    assert not (near(f1) and near(f2))                                # resolved would mean a local maximum within 0.1 bin of each tone


@pytest.mark.parametrize("order", [24, 96])
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_music_equals_independent_music_on_two_close_tones(order, phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    r = cafest.estimate("music", s1, s2, G12, order=order, nsig=2, keep_caf=True)
    freqs = r.diagnostics["coarse_hz"] + 0.01 * np.arange(-(r.caf.size // 2), r.caf.size // 2 + 1)
    ind = _music_independent(s2 * np.conj(s1), order, 2, freqs)
    # independent NumPy MUSIC on the same data: same normalised pseudo-spectrum
    assert np.max(np.abs(np.abs(r.caf) / np.abs(r.caf).max() - ind / ind.max())) <= 1e-6
    pk = _local_maxima(np.abs(r.caf), 1e-3)
    top2 = np.sort(freqs[pk[np.argsort(np.abs(r.caf)[pk])[-2:]]]) if len(pk) >= 2 else freqs[pk]
    record("two-tones", f"music(order={order})@{phase:.2f}", {"n_maxima": len(pk), "top": top2, "truth": [f1, f2]})


def test_music_with_the_exact_covariance_resolves_the_same_tones():
    # evidence for the limiter: the sample autocorrelation of one N = 256 record, not the MUSIC algorithm (cross terms between tones 0.5 bin apart are sinc(0.5) = 0.64)
    spacing = 0.5 * FS / N12
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    p, idx = 24, np.arange(24)
    r = np.exp(2j * np.pi * f1 * idx / FS) + np.exp(2j * np.pi * f2 * idx / FS) + 1e-3 * (idx == 0)
    rm = np.where(idx[:, None] >= idx[None, :], r[np.abs(idx[:, None] - idx[None, :])], np.conj(r[np.abs(idx[:, None] - idx[None, :])]))
    w, v = np.linalg.eigh(rm)
    freqs = np.arange(1000.0, 3700.0, 1.0)
    e = np.exp(2j * np.pi * np.outer(freqs, idx) / FS)
    ps = 1.0 / np.sum(np.abs(e.conj() @ v[:, : p - 2]) ** 2, axis=1)
    pk = _local_maxima(ps, 1e-3)
    assert len(pk) == 2 and abs(freqs[pk[0]] - f1) <= 1.0 and abs(freqs[pk[1]] - f2) <= 1.0


@pytest.mark.parametrize("m", [x for x in SPEC if x.name != "music"], ids=repr)
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_two_tones_capon_is_recorded_not_judged(m, phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    r = cafest.estimate(m.name, s1, s2, G12, order=ORDER12, keep_caf=True)
    freqs = r.diagnostics["coarse_hz"] + 0.01 * np.arange(-(r.caf.size // 2), r.caf.size // 2 + 1)
    pk = _local_maxima(np.abs(r.caf), 1e-2)
    record("two-tones", f"{m.id}@{phase:.2f}", {"n_maxima": len(pk), "freqs": freqs[pk]})


# Tone bound: control value and the closed formula against a numerically computed Fisher matrix.

def _closed_form_std_hz(fs, n, snr_db):
    snr = 10 ** (snr_db / 10)
    return np.sqrt(6 * fs ** 2 / ((2 * np.pi) ** 2 * snr * n * (n * n - 1)))


def test_tone_bound_control_value_and_formula():
    s = _closed_form_std_hz(600e3, 10000, 10.0)
    record("tone-bound", "sigma_f_hz", s)
    # control value: N = 10000, fs = 600 kHz, 10 dB -> 0.07397 Hz; tone variance 6 fs^2 / ((2 pi)^2 SNR N (N^2 - 1)) for complex noise E|w|^2 = sigma^2
    assert abs(s - 0.0740) <= 1e-4
    assert abs(crlb.tone_std_hz(600e3, 10000, 10.0) / s - 1) <= 1e-12


@pytest.mark.parametrize("n", [64, 200])
def test_tone_bound_equals_numeric_fisher_matrix(n):
    sigma2, k = 0.1, np.arange(n)
    mu_w = 1j * k * np.exp(1j * 0.3 * k)                           # d mu / d omega for mu = exp(j(omega k + phi))
    mu_p = 1j * np.exp(1j * 0.3 * k)                               # d mu / d phi
    d = np.stack([mu_w, mu_p])
    j = (2 / sigma2) * np.real(d.conj() @ d.T)
    var_w = np.linalg.inv(j)[0, 0]
    snr = 1 / sigma2
    closed = 6 / (snr * n * (n * n - 1))
    # Fisher matrix of mu[n] = exp(j(w n + phi)) in complex noise: J = (2/sigma^2) Re(D^H D); agreement to double precision of the inverse
    assert abs(var_w / closed - 1) <= 1e-8
    assert abs(var_w / (12 / (snr * n * (n * n - 1))) - 0.5) <= 1e-8        # the constant 12 would be twice too large


# Grid methods against the direct definition of the CAF (plain NumPy sum, reference/direct.py): every lag of the window, every grid frequency,
# noisy signals, even and odd lengths, rx longer than the reference.
@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize("m", [x for x in GRID if x.id != "block-decim-d8"], ids=repr)
def test_grid_methods_equal_the_direct_definition_on_all_lags(m, n):
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, sd=seed(19, n), ext=8)
    g = GridSpec(FS, 0.0, 10e3, 250.0)                           # 41 points, fs/df = 2400
    lags = (-(n - 1), n + 15)
    r = cafest.estimate(m.name, s1, s2, g, mode="B", lags=lags, keep_caf=True, **m.params)
    ref = np.stack([caf_direct(s1, s2, g.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
    # sums of at most 65 terms: rounding is ~1e-14 of the largest value; 1e-10 is the stated limit
    assert np.max(np.abs(r.caf - ref)) / np.max(np.abs(ref)) <= 1e-10


# block-decim: agreement with the direct CAF for d = 1, attenuation of the peak by block sums, admissible decimation, frequency step after decimation.

NB = 3200
GB = GridSpec(FS, 0.0, 10e3, 10.0)


def _dirichlet_ratio(f, d):
    return np.sin(np.pi * f * d / FS) / (d * np.sin(np.pi * f / FS))


@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_d1_equals_direct_caf_and_other_d_run(d):
    n = 64
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, sd=seed(17, d))
    g = GridSpec(FS, 0.0, 10e3, 250.0)                           # 41 points, fs/df = 2400
    lags = (-(n - 1), n - 1)
    r = cafest.estimate("block-decim", s1, s2, g, mode="B", lags=lags, keep_caf=True, d=d)
    if d == 1:
        ref = np.stack([caf_direct(s1, s2, g.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
        # d = 1 is the exact CAF: direct sum of the definition (reference/direct.py); sums of 64 terms leave ~1e-14, 1e-10 is the stated limit
        assert np.max(np.abs(r.caf - ref)) / np.max(np.abs(ref)) <= 1e-10
    else:
        assert r.caf.shape == (2 * n - 1, 41)


@pytest.mark.parametrize("f", [1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_peak_attenuation_follows_the_dirichlet_ratio(d, f):
    s1, s2 = pair("msk", NB, shift=f, sd=seed(17, 100))
    idx = int(round(f / GB.df))
    a1 = abs(cafest.estimate("block-decim", s1, s2, GB, keep_caf=True, d=1).caf[idx])
    ad = abs(cafest.estimate("block-decim", s1, s2, GB, keep_caf=True, d=d).caf[idx])
    record("block-decim-attenuation", f"d={d},f={f:.0f}", {"measured": ad / a1, "theory": _dirichlet_ratio(f, d)})
    # the block sum of a tone attenuates the peak by sin(pi f d/fs) / (d sin(pi f/fs)) at the tone frequency f; double precision, sums of 3200 terms
    assert abs(ad / a1 / _dirichlet_ratio(f, d) - 1) <= 1e-9


def test_block_decim_admissible_d_table():
    table = {}
    for fmax in (10e3, 5e3, 2e3):
        s1, s2 = pair("msk", NB, shift=fmax, sd=seed(17, 101))
        gb = GridSpec(FS, 0.0, fmax, 12.5)                        # fs/(d df) must be an integer for every d up to 64
        a1 = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=1).caf[int(round(fmax / gb.df))])
        ok, att = [], {}
        for d in (1, 2, 4, 8, 16, 32, 64):
            if fmax > FS / (2 * d):
                continue                                          # aliased
            att[d] = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=d).caf[int(round(fmax / gb.df))]) / a1
            if att[d] >= 0.97:
                ok.append(d)
        table[fmax] = {"d_max": max(ok), "attenuation": att}
    record("block-decim-admissible-d", "admissible_d", table)
    # largest d with attenuation >= 0.97 (3% RMSE loss): 8 at 10 kHz (0.9715), 16 at 5 kHz (0.9711), 32 at 2 kHz (0.9814); the next d gives 0.887 / 0.887 / 0.927
    assert [table[f]["d_max"] for f in (10e3, 5e3, 2e3)] == [8, 16, 32]


def test_fft_unpadded_block_sum_k_follows_the_same_attenuation_law():
    out = {}
    for f in (1125.0, 5062.5, 9000.0):                           # nodes of the 187.5 Hz bins
        s1, s2 = pair("msk", NB, shift=f, sd=seed(17, 102))
        peak1 = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, GB, k=1, keep_caf=True).caf))
        for k in (1, 2, 4, 8, 16):
            pk = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, GB, k=k, keep_caf=True).caf))
            out[(f, k)] = (pk / peak1, _dirichlet_ratio(f, k))
            # the block sum of k samples for one lag follows the same law as block-decim with d = k
            assert abs(out[(f, k)][0] / out[(f, k)][1] - 1) <= 1e-9
    record("block-sum-attenuation", "ratio_measured_vs_theory", {f"{f},{k}": v for (f, k), v in out.items()})


@pytest.mark.parametrize("k", [1, 7, 20])
def test_block_decim_frequency_step_is_fs_over_n(k):
    d, step = 8, FS / NB                                         # 400 blocks, fs/(d L) = 187.5 Hz
    g = GridSpec(FS, 0.0, 9000.0, 37.5)
    s1, s2 = pair("msk", NB, shift=k * step, sd=seed(17, 103))
    f_hat = cafest.estimate("block-decim", s1, s2, g, d=d).f_hat
    # after decimation the bins are fs/(d L) = fs/N = 187.5 Hz apart (N = 3200, d = 8, L = 400), with the original fs
    assert abs(f_hat - k * step) <= 1e-6
    assert abs(f_hat - k * FS / (NB // d)) > 1.0                 # reading the bin with the step fs/L would give d times more


# hierarchical: noiseless agreement with a fine grid search, and a failed coarse stage.

NH = 3000
FH = 2345.6
GH = GridSpec(FS, -10e3, 10e3, 10.0)


@pytest.mark.parametrize("kw", [{}, {"coarse": "parabolic-interp"},
                                {"fine": "filterbank-overlap-save", "step_hz": 0.1},
                                {"fine": "filterbank-scipy", "step_hz": 0.1}],
                         ids=["czt", "coarse-parabolic", "fb-overlap-save", "fb-scipy"])
def test_hierarchical_equals_fine_grid_search_without_noise(kw):
    s1, s2 = pair("msk", NH, shift=FH, sd=seed(18))
    r = cafest.estimate("hierarchical", s1, s2, GH, **kw)
    step = kw.get("step_hz", 0.01)
    n = r.diagnostics["n_fine"]
    lo = r.diagnostics["coarse_hz"] - (n // 2) * step                # the fine nodes are anchored at the coarse estimate
    ref = cafest.estimate("czt", s1, s2, GridSpec(FS, lo, lo + (n - 1) * step, step)).f_hat
    # same fine nodes, same CAF values: the same peak; the truth is within half the fine step
    assert abs(r.f_hat - ref) <= 1e-6
    assert abs(r.f_hat - FH) <= step / 2 + 1e-6


def test_hierarchical_coarse_stage_failure_is_bounded_by_the_window():
    n, fails, rows = 1000, 0, []
    g = GridSpec(FS, 0.0, 10e3, 10.0)
    for i in range(100):
        s1, s2 = pair("msk", n, shift=4321.0, snr_db=-35.0, sd=seed(18, 1, i))
        r = cafest.estimate("hierarchical", s1, s2, g)
        hw = max(50.0, r.diagnostics["bin_hz"])
        # the fine search stays inside the window max(50 Hz, one coarse bin) around the coarse peak, so a failed coarse stage cannot be repaired
        assert abs(r.f_hat - r.diagnostics["coarse_hz"]) <= hw + 1e-9
        c_err = abs(r.diagnostics["coarse_hz"] - 4321.0)
        if c_err > hw:
            fails += 1
            assert abs(r.f_hat - 4321.0) >= c_err - hw - 1e-9
        rows.append(c_err)
    record("hierarchical-coarse-failure", "coarse_failure_rate", fails / 100)
