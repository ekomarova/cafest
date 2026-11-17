"""Known results: rectangular window, pseudo-spectra, tone bound, block-decim attenuation, hierarchical search."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import FS, GRID, REFINE, SPEC, pair, record, seed

import cafest
from cafest import GridSpec
from cafest.core import crlb
from reference.direct import caf_direct

# Rectangular window: width of the main lobe and level of the first sidelobe of a zero-padded spectrum.


def _lobe_metrics(a, f, f0, bin_hz):
    """Null-to-null width of the main lobe and level (dB) of the first sidelobe of the magnitude curve a(f)."""

    def null(lo, hi):
        sel = (f >= lo) & (f <= hi)
        return f[sel][np.argmin(a[sel])]

    width = null(f0 + 0.5 * bin_hz, f0 + 1.5 * bin_hz) - null(f0 - 1.5 * bin_hz, f0 - 0.5 * bin_hz)
    side = np.max(a[(f > f0 + bin_hz) & (f < f0 + 2 * bin_hz)]) / a.max()
    return width, 20 * np.log10(side)


def test_rectangular_window_main_lobe_and_first_sidelobe():
    n, f0 = 500, 5000.0
    s1, s2 = pair("msk", n, shift=f0, sd=seed(11))
    g = GridSpec(FS, 0.0, 10e3, 1.0)
    r = cafest.estimate("fft-zeropad", s1, s2, g, keep_caf=True)
    f, bin_hz = g.freqs(), FS / n
    # |s| = 1, so the product is an exact tone and |A(f)| is the Dirichlet kernel centred on it. Two independent
    # computations of that curve: the direct sum of the definition, and the closed form |sin(pi x) / sin(pi x / n)|
    # with x = (f0 - f) n / fs.
    a_direct = np.abs(np.exp(2j * np.pi * np.outer(f0 - f, np.arange(n)) / FS).sum(axis=1))
    x = (f0 - f) * n / FS
    with np.errstate(divide="ignore", invalid="ignore"):
        a_closed = np.where(np.abs(x) < ex.EPS, n, np.abs(np.sin(np.pi * x) / np.sin(np.pi * x / n)))
    w_pkg, l_pkg = _lobe_metrics(np.abs(r.caf), f, f0, bin_hz)
    w_dir, l_dir = _lobe_metrics(a_direct, f, f0, bin_hz)
    w_clo, l_clo = _lobe_metrics(a_closed, f, f0, bin_hz)
    record("rectangular-window", "null_to_null_hz", w_pkg)
    record("rectangular-window", "first_sidelobe_db", l_pkg)
    # the first nulls of the Dirichlet kernel are at +-fs/n, exactly on the 1 Hz grid, so every curve finds them on the
    # same nodes: width = 2 fs / n
    assert w_pkg == w_dir == w_clo == 2 * bin_hz
    # sidelobe level: the three curves agree up to rounding of values of the size of the sidelobe (dB = 20 log10)
    side_abs = a_direct.max() * 10 ** (l_dir / 20)
    tol_db = 20 / np.log(10) * 3 * ex.sum_error(n, n) / side_abs
    assert abs(l_pkg - l_dir) <= tol_db and abs(l_clo - l_dir) <= tol_db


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
    """Indices of local maxima of a that reach min_rel * max(a), optionally only inside the index range `within` = (lo,
    hi)."""
    i = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    i = i[a[i] >= min_rel * a.max()]
    return i if within is None else i[(i >= within[0]) & (i <= within[1])]


G12 = GridSpec(FS, 0.0, 10e3, 10.0)


def _estimate(m, s1, s2, **kw):
    extra = {"nsig": kw.pop("nsig", 1)} if m.name == "music" else {}
    return cafest.estimate(m.name, s1, s2, G12, order=ORDER12, **REFINE, **extra, **kw)


@pytest.mark.parametrize("m", SPEC, ids=repr)
def test_pseudo_spectrum_peak_on_a_single_tone(m):
    s1, s2 = _tones([2345.6], [0.3], 30.0, [20261022, 12, 1])
    r = _estimate(m, s1, s2)
    f_ind = ex.pseudo_spectrum_peak(m.name, s2 * np.conj(s1), ORDER12, ex.fine_nodes(r.diagnostics), FS)
    record("pseudo-spectrum-single-tone", m.id, {"error_hz": r.f_hat - 2345.6, "independent_error_hz": f_ind - 2345.6})
    # the peak of the independent pseudo-spectrum (plain NumPy / Spectrum library) on the same fine nodes: at most one
    # node apart (a tie of adjacent nodes)
    assert abs(r.f_hat - f_ind) <= ex.REFINE_STEP_HZ + ex.EPS * r.f_hat


def _two_tone_case(phase, snr_db=30.0):
    spacing = 0.5 * FS / N12
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    s1, s2 = _tones([f1, f2], [0.0, phase], snr_db, [20261022, 12, 2])
    return f1, f2, s1, s2


@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_two_tones_periodogram_equals_the_direct_sum_and_its_maxima_are_recorded(phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    per = cafest.estimate("fft-zeropad", s1, s2, G12, keep_caf=True)
    f = G12.freqs()
    direct = np.abs(caf_direct(s1, s2, f, FS, 0))
    x = s2 * np.conj(s1)
    # the periodogram is the direct sum of the definition up to the rounding of a zero-padded FFT: so every maximum
    # (and the absence of one near each tone, for tones closer than a bin) is that of the independent curve
    bound = ex.fft_error(N12, G12.n_points, np.linalg.norm(x), np.sqrt(N12))
    assert np.max(np.abs(np.abs(per.caf) - direct)) <= bound
    record("two-tones", f"periodogram@{phase:.2f}", {"maxima_hz": f[_local_maxima(direct, 0.0)]})


@pytest.mark.parametrize("order", [24, 96])
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_music_equals_independent_music_on_two_close_tones(order, phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    r = cafest.estimate("music", s1, s2, G12, order=order, nsig=2, keep_caf=True, **REFINE)
    freqs = ex.fine_nodes(r.diagnostics)
    x = s2 * np.conj(s1)
    ind = ex.music_spectrum(x, order, 2, freqs, FS)
    # same normalised pseudo-spectrum as the independent NumPy MUSIC, up to first-order rounding of the eigenvectors
    bound = ex.music_rounding_bound(x, order, 2, freqs, FS)
    assert np.max(np.abs(np.abs(r.caf) / np.abs(r.caf).max() - ind / ind.max())) <= bound
    pk = _local_maxima(np.abs(r.caf), 0.0)
    top2 = np.sort(freqs[pk[np.argsort(np.abs(r.caf)[pk])[-2:]]]) if len(pk) >= 2 else freqs[pk]
    record("two-tones", f"music(order={order})@{phase:.2f}", {"n_maxima": len(pk), "top": top2, "truth": [f1, f2]})


def test_music_with_the_exact_covariance_resolves_the_same_tones():
    # evidence for the limiter: the sample autocorrelation of one N = 256 record, not the MUSIC algorithm. The exact
    # covariance of two unit tones is the rank-2 matrix a1 a1^H + a2 a2^H; its noise subspace is the null space.
    spacing = 0.5 * FS / N12
    f1, f2 = 2345.6 - spacing / 2, 2345.6 + spacing / 2
    p, idx = ORDER12, np.arange(ORDER12)
    step = 1.0  # spacing of the frequency scan, Hz
    a = np.exp(2j * np.pi * np.outer(idx, [f1, f2]) / FS)
    w, v = np.linalg.eigh(a @ a.conj().T)
    freqs = np.arange(1000.0, 3700.0, step)
    e = np.exp(2j * np.pi * np.outer(freqs, idx) / FS)
    ps = 1.0 / np.sum(np.abs(e.conj() @ v[:, : p - 2]) ** 2, axis=1)
    top2 = np.sort(freqs[_local_maxima(ps, 0.0)[np.argsort(ps[_local_maxima(ps, 0.0)])[-2:]]])
    # the two highest maxima sit on the scan nodes nearest to the tones: within half a scan step
    assert abs(top2[0] - f1) <= step / 2 and abs(top2[1] - f2) <= step / 2


@pytest.mark.parametrize("m", [x for x in SPEC if x.name != "music"], ids=repr)
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_two_tones_capon_is_recorded_not_judged(m, phase):
    f1, f2, s1, s2 = _two_tone_case(phase)
    r = cafest.estimate(m.name, s1, s2, G12, order=ORDER12, keep_caf=True, **REFINE)
    freqs = ex.fine_nodes(r.diagnostics)
    pk = _local_maxima(np.abs(r.caf), 0.0)
    record("two-tones", f"{m.id}@{phase:.2f}", {"n_maxima": len(pk), "freqs": freqs[pk]})


# Tone bound: the closed formula against a numerically computed Fisher matrix.


def _fisher_variance(n, sigma2, omega=0.3):
    """Variance of the frequency (rad/sample) from the numeric Fisher matrix of mu[k] = exp(j(omega k + phi)) in complex
    noise with E|w|^2 = sigma2: J = (2 / sigma2) Re(D^H D); returns the (0, 0) element of J^-1 and cond(J)."""
    k = np.arange(n)
    d = np.stack([1j * k * np.exp(1j * omega * k), 1j * np.exp(1j * omega * k)])
    j = (2 / sigma2) * np.real(d.conj() @ d.T)
    return np.linalg.inv(j)[0, 0], np.linalg.cond(j)


@pytest.mark.parametrize("n", [64, 200, 10000])
def test_tone_bound_equals_numeric_fisher_matrix_and_the_package(n):
    snr_db, fs = 10.0, FS
    sigma2 = 10 ** (-snr_db / 10)
    var_w, cond = _fisher_variance(n, sigma2)
    snr = 1 / sigma2
    closed = 6 / (snr * n * (n * n - 1))
    # inverting the Fisher matrix loses cond(J) eps (first order), the sums defining J another n eps
    tol = (cond + n) * ex.EPS
    assert abs(var_w / closed - 1) <= tol
    # the package returns the same bound in Hz: sqrt(var) fs / (2 pi), evaluated with a dozen elementary operations
    sigma_hz = np.sqrt(var_w) * fs / (2 * np.pi)
    record("tone-bound", f"sigma_f_hz@n={n}", sigma_hz)
    assert abs(crlb.tone_std_hz(fs, n, snr_db) / sigma_hz - 1) <= tol + ex.flop_error(12)
    # the constant is 6, not 12 (12 would be right only if sigma2 were the variance of one real component): twice as
    # large a constant gives exactly twice the variance
    assert abs(var_w / (12 / (snr * n * (n * n - 1))) - 0.5) <= tol


def _caf_bound(method_id, n, g, s1, s2, ref):
    """Rounding bound for a CAF value of a grid method: FFT-based evaluation (expected_values.fft_error; x is bounded by
    |s1|max ||s2||_2), or the chirp modulus drift of the CZT (expected_values.czt_error)."""
    if method_id == "czt":
        return ex.czt_error(n, g.n_points, np.max(np.abs(ref)))
    return ex.fft_error(n, g.n_points, np.max(np.abs(s1)) * np.linalg.norm(s2), np.sqrt(n + g.n_points))


# Grid methods against the direct definition of the CAF (plain NumPy sum, reference/direct.py): every lag of the window,
# every grid frequency, noisy signals, even and odd lengths, rx longer than the reference.
@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize("m", [x for x in GRID if x.id != "block-decim-d8"], ids=repr)
def test_grid_methods_equal_the_direct_definition_on_all_lags(m, n):
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, sd=seed(19, n), ext=8)
    g = GridSpec(FS, 0.0, 10e3, 250.0)  # 41 points, fs/df = 2400
    lags = (-(n - 1), n + 15)
    r = cafest.estimate(m.name, s1, s2, g, mode="B", lags=lags, keep_caf=True, **m.params)
    ref = np.stack([caf_direct(s1, s2, g.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
    assert np.max(np.abs(r.caf - ref)) <= _caf_bound(m.id, n, g, s1, s2, ref)


# block-decim: agreement with the direct CAF for d = 1, attenuation of the peak by block sums, admissible decimation,
# frequency step after decimation.

NB = 3200
GB = GridSpec(FS, 0.0, 10e3, 10.0)


def _dirichlet_ratio(f, d):
    return np.sin(np.pi * f * d / FS) / (d * np.sin(np.pi * f / FS))


@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_d1_equals_direct_caf_and_other_d_run(d):
    n = 64
    s1, s2 = pair("msk", n, shift=1234.5, snr_db=10.0, sd=seed(17, d))
    g = GridSpec(FS, 0.0, 10e3, 250.0)  # 41 points, fs/df = 2400
    lags = (-(n - 1), n - 1)
    r = cafest.estimate("block-decim", s1, s2, g, mode="B", lags=lags, keep_caf=True, d=d)
    if d == 1:
        ref = np.stack([caf_direct(s1, s2, g.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
        # d = 1 is the exact CAF: direct sum of the definition (reference/direct.py)
        bound = ex.fft_error(n, g.n_points, np.max(np.abs(s1)) * np.linalg.norm(s2), np.sqrt(n + g.n_points))
        assert np.max(np.abs(r.caf - ref)) <= bound
    else:
        assert r.caf.shape == (2 * n - 1, g.n_points)


def _ratio_bound(a_d, a_1, d):
    """Rounding bound of the ratio of two peak values that are sums of NB / d and NB unit terms."""
    rel = ex.sum_error(NB // d, NB // d) / a_d + ex.sum_error(NB, NB) / a_1
    return rel


@pytest.mark.parametrize("f", [1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("d", [1, 2, 4, 8, 16])
def test_block_decim_peak_attenuation_follows_the_dirichlet_ratio(d, f):
    s1, s2 = pair("msk", NB, shift=f, sd=seed(17, 100))
    idx = int(round(f / GB.df))
    a1 = abs(cafest.estimate("block-decim", s1, s2, GB, keep_caf=True, d=1).caf[idx])
    ad = abs(cafest.estimate("block-decim", s1, s2, GB, keep_caf=True, d=d).caf[idx])
    record("block-decim-attenuation", f"d={d},f={f:.0f}", {"measured": ad / a1, "theory": _dirichlet_ratio(f, d)})
    # the block sum of a tone attenuates the peak by sin(pi f d/fs) / (d sin(pi f/fs)) at the tone frequency f
    assert abs(ad / a1 / _dirichlet_ratio(f, d) - 1) <= _ratio_bound(ad, a1, d)


LOSS = 0.03  # definition of 'admissible': at most this fraction of the peak amplitude lost to the block sum


def test_block_decim_admissible_d_table():
    table = {}
    for fmax in (10e3, 5e3, 2e3):
        s1, s2 = pair("msk", NB, shift=fmax, sd=seed(17, 101))
        gb = GridSpec(FS, 0.0, fmax, 12.5)  # fs/(d df) must be an integer for every d up to 64
        a1 = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=1).caf[int(round(fmax / gb.df))])
        measured, theory = {}, {}
        for d in (1, 2, 4, 8, 16, 32, 64):
            if fmax > FS / (2 * d):
                continue  # aliased
            ad = abs(cafest.estimate("block-decim", s1, s2, gb, keep_caf=True, d=d).caf[int(round(fmax / gb.df))])
            measured[d], theory[d] = ad / a1, _dirichlet_ratio(fmax, d)
            assert abs(measured[d] / theory[d] - 1) <= _ratio_bound(ad, a1, d)
        # the largest d that keeps the amplitude within LOSS, from the measurement and from the attenuation law
        d_meas = max(d for d, a in measured.items() if a >= 1 - LOSS)
        d_theory = max(d for d, a in theory.items() if a >= 1 - LOSS)
        table[fmax] = {"d_max": d_meas, "attenuation": measured}
        assert d_meas == d_theory
    record("block-decim-admissible-d", "admissible_d", table)


def test_fft_unpadded_block_sum_k_follows_the_same_attenuation_law():
    out = {}
    for f in (1125.0, 5062.5, 9000.0):  # nodes of the 187.5 Hz bins
        s1, s2 = pair("msk", NB, shift=f, sd=seed(17, 102))
        peak1 = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, GB, k=1, keep_caf=True).caf))
        for k in (1, 2, 4, 8, 16):
            pk = np.max(np.abs(cafest.estimate("fft-unpadded", s1, s2, GB, k=k, keep_caf=True).caf))
            out[(f, k)] = (pk / peak1, _dirichlet_ratio(f, k))
            # the block sum of k samples for one lag follows the same law as block-decim with d = k
            assert abs(out[(f, k)][0] / out[(f, k)][1] - 1) <= _ratio_bound(pk, peak1, k)
    record("block-sum-attenuation", "ratio_measured_vs_theory", {f"{f},{k}": v for (f, k), v in out.items()})


@pytest.mark.parametrize("k", [1, 7, 20])
def test_block_decim_frequency_step_is_fs_over_n(k):
    d, step = 8, FS / NB  # 400 blocks, fs/(d L) = 187.5 Hz
    g = GridSpec(FS, 0.0, 9000.0, 37.5)
    s1, s2 = pair("msk", NB, shift=k * step, sd=seed(17, 103))
    f_hat = cafest.estimate("block-decim", s1, s2, g, d=d).f_hat
    # after decimation the bins are fs/(d L) = fs/N = 187.5 Hz apart (N = 3200, d = 8, L = 400), with the original fs
    assert abs(f_hat - k * step) <= ex.EPS * g.f_max
    # reading the bin with the step fs/L would put the peak at k fs/L = d k fs/N: d times too far, which is more than a
    # grid step away
    assert abs(f_hat - k * FS / (NB // d)) > g.df


# hierarchical: noiseless agreement with a fine grid search, and a failed coarse stage.

NH = 3000
FH = 2345.6
GH = GridSpec(FS, -10e3, 10e3, 10.0)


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
    s1, s2 = pair("msk", NH, shift=FH, sd=seed(18))
    r = cafest.estimate("hierarchical", s1, s2, GH, halfwidth_hz=ex.REFINE_HALFWIDTH_HZ, **kw)
    step = kw["step_hz"]
    n = r.diagnostics["n_fine"]
    lo = r.diagnostics["coarse_hz"] - (n // 2) * step  # the fine nodes are anchored at the coarse estimate
    ref = cafest.estimate("czt", s1, s2, GridSpec(FS, lo, lo + (n - 1) * step, step)).f_hat
    # same fine nodes, same CAF values: the same peak; the truth is within half the fine step
    assert abs(r.f_hat - ref) <= ex.EPS * GH.f_max
    assert abs(r.f_hat - FH) <= step / 2 + ex.EPS * GH.f_max


def test_hierarchical_coarse_stage_failure_is_bounded_by_the_window():
    n, fails, rows = 1000, 0, []
    g = GridSpec(FS, 0.0, 10e3, 10.0)
    slack = ex.EPS * g.f_max
    for i in range(100):
        s1, s2 = pair("msk", n, shift=4321.0, snr_db=-35.0, sd=seed(18, 1, i))
        r = cafest.estimate("hierarchical", s1, s2, g, halfwidth_hz=ex.REFINE_HALFWIDTH_HZ, step_hz=ex.REFINE_STEP_HZ)
        hw = max(ex.REFINE_HALFWIDTH_HZ, r.diagnostics["bin_hz"])
        # the fine search stays inside the window max(halfwidth, one coarse bin) around the coarse peak, so a failed
        # coarse stage cannot be repaired
        assert abs(r.f_hat - r.diagnostics["coarse_hz"]) <= hw + slack
        c_err = abs(r.diagnostics["coarse_hz"] - 4321.0)
        if c_err > hw:
            fails += 1
            assert abs(r.f_hat - 4321.0) >= c_err - hw - slack
        rows.append(c_err)
    record("hierarchical-coarse-failure", "coarse_failure_rate", fails / 100)
