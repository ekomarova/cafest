"""Compare cafest Capon (capon-burg) and MUSIC (music) pseudo-spectra with the independent Spectrum library [13]
(optional extra; numbered as in docs/OVERVIEW.md).

Writes docs/logs/spectrum_comparison.txt. Frequencies are in cycles/sample (fs = 1); NFFT = 4096.
Spectrum quirk found: the non-negative half of its MUSIC axis is shifted by one bin (DC missing): effective axis below.
"""

from __future__ import annotations

import warnings

import numpy as np

from cafest.methods import spectral as sp

warnings.filterwarnings("ignore")
NFFT = 32768  # cell = 1/NFFT cycles/sample = 0.0156 bins of 1/N for N = 512


def tones(n, freqs, snr_db, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = sum(np.exp(2j * np.pi * (f * t + rng.uniform(0, 1))) for f in freqs)
    var = 10 ** (-snr_db / 10)
    return x + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(var / 2)


def spectrum_music(x, p, nsig):
    from spectrum import music

    psd, _ = music(x, p, NSIG=nsig, NFFT=NFFT)
    i = np.arange(NFFT)
    f = np.where(
        i < NFFT // 2, i / NFFT - 0.5, (i - NFFT // 2 + 1) / NFFT
    )  # effective axis (one-bin shift of the upper half)
    return f, psd


def spectrum_minvar(x, p):
    from spectrum import minvar

    psd, a, k = minvar(x, p, NFFT=NFFT)
    return np.fft.fftfreq(NFFT), psd


def fb_covariance(x, p):
    """The forward-backward data matrix used inside Spectrum.eigen (copied logic), returned as FB^H FB / rows."""
    n = len(x)
    npr = min(n - p, 100)
    fb = np.zeros((2 * npr, p), dtype=complex)
    for i in range(npr):
        for k in range(p):
            fb[i, k] = x[i - k + p - 1]
            fb[i + npr, k] = np.conj(x[i + k + 1])
    return fb.conj().T @ fb / (2 * npr)  # (FB^H FB)^T convention fixed by the orientation test below


def peaks(f, s, count=1):
    idx = np.argsort(s)[::-1]
    out = []
    for i in idx:
        if all(abs(f[i] - o) > 0.02 for o in out):
            out.append(f[i])
        if len(out) == count:
            break
    return sorted(out)


def corr(a, b):
    a = a / a.max()
    b = b / b.max()
    return float(np.corrcoef(a, b)[0, 1])


def corr_db(a, b, floor_db=-60.0):
    """Correlation of the spectra in dB relative to their maxima (floored), less dominated by a single narrow spike."""
    la = np.maximum(10 * np.log10(a / a.max()), floor_db)
    lb = np.maximum(10 * np.log10(b / b.max()), floor_db)
    return float(np.corrcoef(la, lb)[0, 1])


def regrid(f_src, s_src, f_dst):
    o = np.argsort(f_src)
    return np.interp(f_dst, f_src[o], s_src[o])


def main():
    out = []
    p = 16
    cases = [
        (256, (0.1234,), 5.0),
        (256, (0.1234,), 20.0),
        (512, (0.1234,), 5.0),
        (512, (0.1234,), 20.0),
        (512, (0.1234,), 40.0),
        (512, (0.10, 0.22), 20.0),
        (512, (0.10, 0.22), 40.0),
    ]
    for n, fr, snr in cases:
        x = tones(n, fr, snr, seed=n + int(snr))
        nsig = len(fr)
        label = f"N={n} tones={fr} SNR={snr:g} dB p={p}"
        # ---- MUSIC
        fs_, ps_ = spectrum_music(x, p, nsig)
        ours_r = sp.toeplitz_hermitian(sp.acm_sample(x, p))
        nz, _, _ = sp.noise_subspace(ours_r, nsig=nsig)
        mus = sp.music_pseudospectrum(nz, fs_, 1.0)
        pk_o, pk_s = peaks(fs_, mus, nsig), peaks(fs_, ps_, nsig)
        out.append(
            f"{label} | MUSIC end-to-end: peaks ours {np.round(pk_o, 5)} Spectrum {np.round(pk_s, 5)} "
            f"max|diff| {np.max(np.abs(np.array(pk_o) - np.array(pk_s))) * n:.3f} bins(1/N) "
            f"corr {corr(mus, ps_):.4f} corr_dB {corr_db(mus, ps_):.4f}"
        )
        # same covariance: FB matrix of Spectrum fed to our code
        r_fb = fb_covariance(x, p)
        for drv in ("svd", "eigh"):
            nz2, _, _ = sp.noise_subspace(r_fb, nsig=nsig, driver=drv)
            same = sp.music_pseudospectrum(nz2, fs_, 1.0)
            out.append(
                f"{label} | MUSIC same FB covariance, driver {drv}: "
                f"peaks {np.round(peaks(fs_, same, nsig), 5)} corr {corr(same, ps_):.6f}"
            )
        # ---- Capon
        fm, pm = spectrum_minvar(x, p)
        a, perr = sp.burg(x, p - 1)
        cb = sp.capon_from_burg(a, perr, fm, 1.0)
        cs = sp.capon_pseudospectrum(ours_r, fm, 1.0)
        out.append(
            f"{label} | Capon Burg-based ours vs Spectrum minvar: max rel diff {np.max(np.abs(cb / pm - 1)):.2e}"
        )
        out.append(
            f"{label} | Capon sample-ACM ours vs Spectrum minvar: "
            f"peaks {np.round(peaks(fm, cs, nsig), 5)} vs {np.round(peaks(fm, pm, nsig), 5)}"
            f" max|diff| {np.max(np.abs(np.array(peaks(fm, cs, nsig)) - np.array(peaks(fm, pm, nsig)))) * n:.3f} "
            f"bins(1/N) corr {corr(cs, pm):.4f} corr_dB {corr_db(cs, pm):.4f}"
        )
    txt = "\n".join(out)
    print(txt)
    open("docs/logs/spectrum_comparison.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
