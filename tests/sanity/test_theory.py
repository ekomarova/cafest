"""Known results: rectangular window, pseudo-spectra, tone bound, block-decim attenuation, hierarchical search."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import GRID_METHODS, PSEUDO_SPECTRUM_METHODS, REFINE_PARAMS, SAMPLE_RATE_HZ, fixed_seed, pair

import cafest
from cafest import GridSpec
from cafest.core import crlb
from reference.direct import caf_direct

# Rectangular window: main-lobe width and first-sidelobe level of a zero-padded spectrum.


def _lobe_metrics(a, f, f0, bin_hz):
    """Null-to-null width of the main lobe and first-sidelobe level (dB) of the magnitude curve a(f)."""

    def null(lo, hi):
        sel = (f >= lo) & (f <= hi)
        return f[sel][np.argmin(a[sel])]

    width = null(f0 + 0.5 * bin_hz, f0 + 1.5 * bin_hz) - null(f0 - 1.5 * bin_hz, f0 - 0.5 * bin_hz)
    side = np.max(a[(f > f0 + bin_hz) & (f < f0 + 2 * bin_hz)]) / a.max()
    return width, 20 * np.log10(side)


def test_rectangular_window_main_lobe_and_first_sidelobe():
    n, f0 = 500, 5000.0
    s1, s2 = pair("msk", n, shift=f0, seed=fixed_seed(11))
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 1.0)
    r = cafest.estimate("fft-zeropad", s1, s2, g, keep_caf=True)
    f, bin_hz = g.freqs(), SAMPLE_RATE_HZ / n
    # |s| = 1, so |A(f)| is the Dirichlet kernel of the tone: compute it by the direct sum and by the closed form
    # |sin(pi x) / sin(pi x / n)|, x = (f0 - f) n / fs
    a_direct = np.abs(np.exp(2j * np.pi * np.outer(f0 - f, np.arange(n)) / SAMPLE_RATE_HZ).sum(axis=1))
    x = (f0 - f) * n / SAMPLE_RATE_HZ
    with np.errstate(divide="ignore", invalid="ignore"):
        a_closed = np.where(np.abs(x) < ex.EPS, n, np.abs(np.sin(np.pi * x) / np.sin(np.pi * x / n)))
    w_pkg, l_pkg = _lobe_metrics(np.abs(r.caf), f, f0, bin_hz)
    w_dir, l_dir = _lobe_metrics(a_direct, f, f0, bin_hz)
    w_clo, l_clo = _lobe_metrics(a_closed, f, f0, bin_hz)
    # the first nulls are at +-fs/n, exactly on the 1 Hz grid: width = 2 fs / n
    assert w_pkg == w_dir == w_clo == 2 * bin_hz
    # the sidelobe level agrees up to rounding
    side_abs = a_direct.max() * 10 ** (l_dir / 20)
    tol_db = 20 / np.log(10) * 3 * ex.sum_error(n, n) / side_abs
    assert abs(l_pkg - l_dir) <= tol_db and abs(l_clo - l_dir) <= tol_db


# Pseudo-spectrum methods: one tone, and two tones half a bin apart.

TONES_LEN = 256
TONES_ORDER = 24


def _tones(freqs, phases, snr_db, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(TONES_LEN)
    x = sum(np.exp(1j * (2 * np.pi * f * k / SAMPLE_RATE_HZ + p)) for f, p in zip(freqs, phases))
    var = 10 ** (-snr_db / 10)
    return np.ones(TONES_LEN, complex), x + np.sqrt(var / 2) * (
        rng.standard_normal(TONES_LEN) + 1j * rng.standard_normal(TONES_LEN)
    )


def _local_maxima(a, min_rel, within=None):
    """Indices of local maxima of a that reach min_rel * max(a), optionally only inside `within` = (lo, hi)."""
    i = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    i = i[a[i] >= min_rel * a.max()]
    return i if within is None else i[(i >= within[0]) & (i <= within[1])]


TONES_GRID = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 10.0)


def _estimate(method, s1, s2, **kw):
    extra = {"nsig": kw.pop("nsig", 1)} if method.name == "music" else {}
    return cafest.estimate(method.name, s1, s2, TONES_GRID, order=TONES_ORDER, **REFINE_PARAMS, **extra, **kw)


@pytest.mark.parametrize("method", PSEUDO_SPECTRUM_METHODS, ids=repr)
def test_pseudo_spectrum_peak_on_a_single_tone(method):
    s1, s2 = _tones([2345.6], [0.3], 30.0, fixed_seed(12, 1))
    r = _estimate(method, s1, s2)
    f_ind = ex.pseudo_spectrum_peak(
        method.name, s2 * np.conj(s1), TONES_ORDER, ex.fine_nodes(r.diagnostics), SAMPLE_RATE_HZ
    )
    # within one node of the peak of the independent pseudo-spectrum
    assert abs(r.f_hat - f_ind) <= ex.REFINE_STEP_HZ + ex.EPS * r.f_hat


def _two_tone_case(phase, snr_db=30.0):
    spacing = 0.5 * SAMPLE_RATE_HZ / TONES_LEN
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    s1, s2 = _tones([f1, f2], [0.0, phase], snr_db, fixed_seed(12, 2))
    return f1, f2, s1, s2


@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_two_tones_periodogram_equals_the_direct_sum(phase):
    _, _, s1, s2 = _two_tone_case(phase)
    per = cafest.estimate("fft-zeropad", s1, s2, TONES_GRID, keep_caf=True)
    f = TONES_GRID.freqs()
    direct = np.abs(caf_direct(s1, s2, f, SAMPLE_RATE_HZ, 0))
    x = s2 * np.conj(s1)
    # the periodogram equals the direct sum up to FFT rounding, so its maxima are those of the independent curve
    bound = ex.fft_error(TONES_LEN, TONES_GRID.n_points, np.linalg.norm(x), np.sqrt(TONES_LEN))
    assert np.max(np.abs(np.abs(per.caf) - direct)) <= bound


@pytest.mark.parametrize("order", [24, 96])
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_music_equals_independent_music_on_two_close_tones(order, phase):
    _, _, s1, s2 = _two_tone_case(phase)
    r = cafest.estimate("music", s1, s2, TONES_GRID, order=order, nsig=2, keep_caf=True, **REFINE_PARAMS)
    freqs = ex.fine_nodes(r.diagnostics)
    x = s2 * np.conj(s1)
    ind = ex.music_spectrum(x, order, 2, freqs, SAMPLE_RATE_HZ)
    # the same normalised pseudo-spectrum as the independent MUSIC, up to rounding of the eigenvectors
    bound = ex.music_rounding_bound(x, order, 2, freqs, SAMPLE_RATE_HZ)
    assert np.max(np.abs(np.abs(r.caf) / np.abs(r.caf).max() - ind / ind.max())) <= bound


def test_music_with_the_exact_covariance_resolves_the_same_tones():
    # With the exact covariance (rank 2, noise subspace = null space) MUSIC does resolve the tones: the limit is the
    # sample autocorrelation of one short record, not the algorithm.
    spacing = 0.5 * SAMPLE_RATE_HZ / TONES_LEN
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    p, idx = TONES_ORDER, np.arange(TONES_ORDER)
    step = 1.0  # spacing of the frequency scan, Hz
    a = np.exp(2j * np.pi * np.outer(idx, [f1, f2]) / SAMPLE_RATE_HZ)
    w, v = np.linalg.eigh(a @ a.conj().T)
    freqs = np.arange(1000.0, 3700.0, step)
    e = np.exp(2j * np.pi * np.outer(freqs, idx) / SAMPLE_RATE_HZ)
    ps = 1.0 / np.sum(np.abs(e.conj() @ v[:, : p - 2]) ** 2, axis=1)
    top2 = np.sort(freqs[_local_maxima(ps, 0.0)[np.argsort(ps[_local_maxima(ps, 0.0)])[-2:]]])
    # the two highest maxima are on the scan nodes nearest to the tones
    assert abs(top2[0] - f1) <= step / 2 and abs(top2[1] - f2) <= step / 2


# Tone bound against a numeric Fisher matrix.


def _fisher_variance(n, sigma2, omega=0.3):
    """Frequency variance (rad/sample) from the Fisher matrix J = (2 / sigma2) Re(D^H D) of exp(j(omega k + phi)) in
    complex noise E|w|^2 = sigma2, and cond(J)."""
    k = np.arange(n)
    d = np.stack([1j * k * np.exp(1j * omega * k), 1j * np.exp(1j * omega * k)])
    j = (2 / sigma2) * np.real(d.conj() @ d.T)
    return np.linalg.inv(j)[0, 0], np.linalg.cond(j)


@pytest.mark.parametrize("n", [64, 200, 10000])
def test_tone_bound_equals_numeric_fisher_matrix_and_the_package(n):
    snr_db, fs = 10.0, SAMPLE_RATE_HZ
    sigma2 = 10 ** (-snr_db / 10)
    var_w, cond = _fisher_variance(n, sigma2)
    snr = 1 / sigma2
    closed = 6 / (snr * n * (n * n - 1))
    # inverting J loses cond(J) eps, the sums defining it another n eps
    tol = (cond + n) * ex.EPS
    assert abs(var_w / closed - 1) <= tol
    # the package gives the same bound in Hz: sqrt(var) fs / (2 pi)
    sigma_hz = np.sqrt(var_w) * fs / (2 * np.pi)
    assert abs(crlb.tone_std_hz(fs, n, snr_db) / sigma_hz - 1) <= tol + ex.flop_error(12)
    # the constant is 6, not 12 (12 holds only if sigma2 is the variance of one real component)
    assert abs(var_w / (12 / (snr * n * (n * n - 1))) - 0.5) <= tol


def _caf_bound(method_id, n, g, s1, s2, ref):
    """Rounding bound for a CAF value: FFT-based (expected_values.fft_error) or CZT (expected_values.czt_error)."""
    if method_id == "czt":
        return ex.czt_error(n, g.n_points, np.max(np.abs(ref)))
    return ex.fft_error(n, g.n_points, np.max(np.abs(s1)) * np.linalg.norm(s2), np.sqrt(n + g.n_points))


# Grid methods against the direct sum (reference/direct.py): every lag and frequency, noisy signals, even and odd
# lengths, rx longer than the reference.
@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize("method", [x for x in GRID_METHODS if x.id != "block-decim-d8"], ids=repr)
def test_grid_methods_equal_the_direct_definition_on_all_lags(method, n):
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, seed=fixed_seed(19, n), ext=8)
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 250.0)  # 41 points, fs/df = 2400
    lags = (-(n - 1), n + 15)
    r = cafest.estimate(method.name, s1, s2, g, mode="B", lags=lags, keep_caf=True, **method.params)
    ref = np.stack([caf_direct(s1, s2, g.freqs(), SAMPLE_RATE_HZ, lag) for lag in range(lags[0], lags[1] + 1)])
    assert np.max(np.abs(r.caf - ref)) <= _caf_bound(method.id, n, g, s1, s2, ref)


# block-decim: d = 1 against the direct sum, attenuation by block sums, admissible d, frequency step.

BLOCK_TEST_LEN = 3200
BLOCK_TEST_GRID = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 10.0)


def _dirichlet_ratio(f, d):
    return np.sin(np.pi * f * d / SAMPLE_RATE_HZ) / (d * np.sin(np.pi * f / SAMPLE_RATE_HZ))


@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_d1_equals_direct_caf_and_other_d_run(d):
    n = 64
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, seed=fixed_seed(17, d))
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 250.0)  # 41 points, fs/df = 2400
    lags = (-(n - 1), n - 1)
    r = cafest.estimate("block-decim", s1, s2, g, mode="B", lags=lags, keep_caf=True, d=d)
    if d == 1:
        ref = np.stack([caf_direct(s1, s2, g.freqs(), SAMPLE_RATE_HZ, lag) for lag in range(lags[0], lags[1] + 1)])
        # d = 1 is the exact CAF
        bound = ex.fft_error(n, g.n_points, np.max(np.abs(s1)) * np.linalg.norm(s2), np.sqrt(n + g.n_points))
        assert np.max(np.abs(r.caf - ref)) <= bound
    else:
        assert r.caf.shape == (2 * n - 1, g.n_points)


def _ratio_bound(a_d, a_1, d):
    """Rounding bound of the ratio of two peaks that are sums of BLOCK_TEST_LEN / d and BLOCK_TEST_LEN terms."""
    rel = (
        ex.sum_error(BLOCK_TEST_LEN // d, BLOCK_TEST_LEN // d) / a_d
        + ex.sum_error(BLOCK_TEST_LEN, BLOCK_TEST_LEN) / a_1
    )
    return rel


@pytest.mark.parametrize("f", [1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_peak_attenuation_follows_the_dirichlet_ratio(d, f):
    s1, s2 = pair("msk", BLOCK_TEST_LEN, shift=f, seed=fixed_seed(17, 100))
    idx = int(round(f / BLOCK_TEST_GRID.df))
    a1 = abs(cafest.estimate("block-decim", s1, s2, BLOCK_TEST_GRID, keep_caf=True, d=1).caf[idx])
    ad = abs(cafest.estimate("block-decim", s1, s2, BLOCK_TEST_GRID, keep_caf=True, d=d).caf[idx])
    # a block sum of d samples attenuates the peak by sin(pi f d/fs) / (d sin(pi f/fs))
    assert abs(ad / a1 / _dirichlet_ratio(f, d) - 1) <= _ratio_bound(ad, a1, d)


ADMISSIBLE_LOSS = 0.03  # definition of 'admissible': at most this fraction of the peak amplitude lost to the block sum


def test_block_decim_admissible_d_table():
    table = {}
    for fmax in (10e3, 5e3, 2e3):
        s1, s2 = pair("msk", BLOCK_TEST_LEN, shift=fmax, seed=fixed_seed(17, 101))
        gb = GridSpec(SAMPLE_RATE_HZ, 0.0, fmax, 12.5)  # fs/(d df) must be an integer for every d up to 64
        a1 = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=1).caf[int(round(fmax / gb.df))])
        measured, theory = {}, {}
        for d in (1, 2, 4, 8, 16, 32, 64):
            if fmax > SAMPLE_RATE_HZ / (2 * d):
                continue  # aliased
            ad = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=d).caf[int(round(fmax / gb.df))])
            measured[d], theory[d] = ad / a1, _dirichlet_ratio(fmax, d)
            assert abs(measured[d] / theory[d] - 1) <= _ratio_bound(ad, a1, d)
        # the largest d within ADMISSIBLE_LOSS: measured and from the attenuation law
        d_meas = max(d for d, a in measured.items() if a >= 1 - ADMISSIBLE_LOSS)
        d_theory = max(d for d, a in theory.items() if a >= 1 - ADMISSIBLE_LOSS)
        table[fmax] = {"d_max": d_meas, "attenuation": measured}
        assert d_meas == d_theory


def test_fft_unpadded_block_sum_k_follows_the_same_attenuation_law():
    out = {}
    for f in (1125.0, 5062.5, 9000.0):  # nodes of the 187.5 Hz bins
        s1, s2 = pair("msk", BLOCK_TEST_LEN, shift=f, seed=fixed_seed(17, 102))
        peak1 = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, BLOCK_TEST_GRID, k=1, keep_caf=True).caf))
        for k in (1, 2, 4, 8, 16):
            pk = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, BLOCK_TEST_GRID, k=k, keep_caf=True).caf))
            out[(f, k)] = (pk / peak1, _dirichlet_ratio(f, k))
            # the same law as block-decim with d = k
            assert abs(out[(f, k)][0] / out[(f, k)][1] - 1) <= _ratio_bound(pk, peak1, k)


@pytest.mark.parametrize("k", [1, 7, 20])
def test_block_decim_frequency_step_is_fs_over_n(k):
    d, step = 8, SAMPLE_RATE_HZ / BLOCK_TEST_LEN  # 400 blocks, fs/(d L) = 187.5 Hz
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 9000.0, 37.5)
    s1, s2 = pair("msk", BLOCK_TEST_LEN, shift=k * step, seed=fixed_seed(17, 103))
    f_hat = cafest.estimate("block-decim", s1, s2, g, d=d).f_hat
    # after decimation the bins are fs/(d L) = fs/N apart (L = N/d blocks)
    assert abs(f_hat - k * step) <= ex.EPS * g.f_max
    # the wrong step fs/L would put the peak d times too far, more than a grid step away
    assert abs(f_hat - k * SAMPLE_RATE_HZ / (BLOCK_TEST_LEN // d)) > g.df


# hierarchical: agreement with a fine grid search, and a failed coarse stage.

HIER_LEN = 3000
HIER_SHIFT_HZ = 2345.6
HIER_GRID = GridSpec(SAMPLE_RATE_HZ, -10e3, 10e3, 10.0)


@pytest.mark.parametrize(
    "kw",
    [
        {"step_hz": ex.REFINE_STEP_HZ},
        {"coarse": "parabolic-interp", "step_hz": ex.REFINE_STEP_HZ},
        {"fine": "filterbank-overlap-save", "step_hz": 0.1},
        {"fine": "filterbank-scipy", "step_hz": 0.1},
    ],
    ids=["czt", "coarse-parabolic", "fb-overlap-save", "fb-scipy"],
)
def test_hierarchical_equals_fine_grid_search_without_noise(kw):
    s1, s2 = pair("msk", HIER_LEN, shift=HIER_SHIFT_HZ, seed=fixed_seed(18))
    r = cafest.estimate("hierarchical", s1, s2, HIER_GRID, halfwidth_hz=ex.REFINE_HALFWIDTH_HZ, **kw)
    step = kw["step_hz"]
    n = r.diagnostics["n_fine"]
    lo = r.diagnostics["coarse_hz"] - (n // 2) * step  # the fine nodes are anchored at the coarse estimate
    ref = cafest.estimate("czt", s1, s2, GridSpec(SAMPLE_RATE_HZ, lo, lo + (n - 1) * step, step)).f_hat
    # same nodes, same CAF: the same peak, within half a fine step of the truth
    assert abs(r.f_hat - ref) <= ex.EPS * HIER_GRID.f_max
    assert abs(r.f_hat - HIER_SHIFT_HZ) <= step / 2 + ex.EPS * HIER_GRID.f_max


def test_hierarchical_coarse_stage_failure_is_bounded_by_the_window():
    n, fails, rows = 1000, 0, []
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 10.0)
    slack = ex.EPS * g.f_max
    for i in range(100):
        s1, s2 = pair("msk", n, shift=4321.0, snr_db=-35.0, seed=fixed_seed(18, 1, i))
        r = cafest.estimate("hierarchical", s1, s2, g, halfwidth_hz=ex.REFINE_HALFWIDTH_HZ, step_hz=ex.REFINE_STEP_HZ)
        hw = max(ex.REFINE_HALFWIDTH_HZ, r.diagnostics["bin_hz"])
        # the fine search stays inside the window around the coarse peak, so a failed coarse stage is not repaired
        assert abs(r.f_hat - r.diagnostics["coarse_hz"]) <= hw + slack
        c_err = abs(r.diagnostics["coarse_hz"] - 4321.0)
        if c_err > hw:
            fails += 1
            assert abs(r.f_hat - 4321.0) >= c_err - hw - slack
        rows.append(c_err)
