"""Signal generator: MSK, PSK2, PSK4, QAM16 complex envelopes (carrier included) + noise.

Model (mode A, delay known):  template[n] = S((n - d)/fs),   rx[n] = template[n] * exp(j(2*pi*df*n/fs + phi)) + w[n]
S is built on a continuous time axis, so the delay d may be fractional.
Noise is CN(0, sigma^2) with sigma^2 = mean|clean|^2 / 10^(snr_db/10) (SNR = mean|s|^2 / mean|w|^2 per noisy channel).
All randomness comes from numpy SeedSequence.spawn: stream 0 = symbols, 1 = noise of the reference, 2 = noise of rx.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BITS_PER_SYMBOL = {"msk": 1, "psk2": 1, "psk4": 2, "qam16": 4}
# QPSK phase for a bit pair: [11] -> pi/4, [01] -> 3pi/4, [00] -> 5pi/4, [10] -> 7pi/4 (symbol value = 2*b1 + b0 of the
# bit pair)
_PSK4_PHASE = {0b11: np.pi / 4, 0b01: 3 * np.pi / 4, 0b00: 5 * np.pi / 4, 0b10: 7 * np.pi / 4}
_QAM_LEVELS = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10.0)  # unit mean power for 16-QAM


@dataclass(frozen=True)
class SignalSpec:
    """Parameters of one generated signal pair; frequencies in Hz, delay in samples."""

    modulation: str = "msk"
    fs: float = 600e3
    bitrate: float = 9600.0
    n: int = 10000
    f0: float = 30e3  # carrier inside the envelope (default: fs = 600 kHz, f0 = 30 kHz)
    delay: float = 0.0  # samples, may be fractional
    shift: float = 0.0  # Doppler shift, Hz, continuous (not on a grid node)
    phi: float = 0.0  # constant phase of the received copy
    snr_db: float | None = None  # None -> noiseless
    noisy: str = "rx"  # "rx": clean reference; "both": noise in both channels with the same SNR


@dataclass
class Pair:
    """Reference and received signal (noisy and clean) with the noise variance and the spec that made them."""

    ref: np.ndarray  # template aligned with rx (known delay); noisy if spec.noisy == "both"
    rx: np.ndarray
    ref_clean: np.ndarray
    rx_clean: np.ndarray
    noise_var: float  # sigma^2 of each noisy channel (0 if noiseless)
    spec: SignalSpec = field(repr=False)


def _streams(seed: int | np.random.SeedSequence) -> list[np.random.Generator]:
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    return [np.random.default_rng(s) for s in ss.spawn(3)]


PRE_SYMBOLS = 64  # symbols drawn before t = 0, so symbol k always has the same stream position for any delay


def _draw(rng: np.random.Generator, high: int, size: int | tuple[int, ...]) -> np.ndarray:
    return rng.integers(0, high, size)


def envelope(spec: SignalSpec, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Complex envelope S(t) including the carrier exp(j 2 pi f0 t), evaluated at arbitrary times t (s).

    Symbol k covers [k*T, (k+1)*T); symbols k = -PRE_SYMBOLS .. kmax are drawn in order from rng,
    hence S(t) does not depend on which times are requested (delay-consistent).
    """
    mod = spec.modulation
    if mod not in BITS_PER_SYMBOL:
        raise ValueError(f"unknown modulation {mod!r}")
    t_sym = BITS_PER_SYMBOL[mod] / spec.bitrate
    k = np.floor(t / t_sym).astype(np.int64)
    kmin, kmax = -PRE_SYMBOLS, int(k.max())
    if int(k.min()) < kmin:
        raise ValueError(f"requested time earlier than {PRE_SYMBOLS} symbols before t = 0")
    nsym = kmax - kmin + 1
    idx = k - kmin
    carrier = np.exp(2j * np.pi * spec.f0 * t)
    if mod == "msk":
        b = _draw(rng, 2, nsym) * 2 - 1
        csum = np.concatenate(([0], np.cumsum(b)[:-1]))  # phase accumulated before each symbol
        frac = t / t_sym - k  # position inside the symbol, [0, 1)
        phase = 0.5 * np.pi * (csum[idx] + b[idx] * frac)  # h = 0.5: +-pi/2 per bit
        return carrier * np.exp(1j * phase)
    if mod == "psk2":
        return carrier * (_draw(rng, 2, nsym) * 2.0 - 1.0)[idx]
    if mod == "psk4":
        sym = _draw(rng, 4, nsym)
        ph = np.array([_PSK4_PHASE[int(v)] for v in range(4)])
        return carrier * np.exp(1j * ph[sym])[idx]
    lv = _QAM_LEVELS[_draw(rng, 4, (nsym, 2))]  # qam16: one draw of (nsym, 2) levels
    return carrier * (lv[:, 0] + 1j * lv[:, 1])[idx]


def _noise(rng: np.random.Generator, n: int, var: float) -> np.ndarray:
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(var / 2.0)


def generate(spec: SignalSpec, seed: int | np.random.SeedSequence) -> Pair:
    """Generate a reference/received pair; bit-for-bit reproducible for a given seed.

    `seed` is an int (or a list of ints, as numpy.random.SeedSequence accepts) or a SeedSequence. A SeedSequence
    object is advanced by the call (its children are spawned), so passing the same object twice gives different
    symbols; pass an int or a list to reproduce a pair.
    """
    rng_sym, rng_n1, rng_n2 = _streams(seed)
    nidx = np.arange(spec.n, dtype=np.float64)
    ref_clean = np.ascontiguousarray(envelope(spec, (nidx - spec.delay) / spec.fs, rng_sym), dtype=np.complex128)
    rx_clean = np.ascontiguousarray(
        ref_clean * np.exp(1j * (2 * np.pi * spec.shift * nidx / spec.fs + spec.phi)), dtype=np.complex128
    )
    if spec.snr_db is None:
        return Pair(ref_clean.copy(), rx_clean.copy(), ref_clean, rx_clean, 0.0, spec)
    var = float(np.mean(np.abs(ref_clean) ** 2) / 10.0 ** (spec.snr_db / 10.0))
    rx = rx_clean + _noise(rng_n2, spec.n, var)
    if spec.noisy == "both":
        ref = ref_clean + _noise(rng_n1, spec.n, var)
    elif spec.noisy == "rx":
        ref = ref_clean.copy()
    else:
        raise ValueError(f"noisy must be 'rx' or 'both', got {spec.noisy!r}")
    return Pair(np.ascontiguousarray(ref), np.ascontiguousarray(rx), ref_clean, rx_clean, var, spec)


def empirical_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Measured SNR in dB of a noisy signal against its clean version."""
    w = noisy - clean
    return float(10.0 * np.log10(np.mean(np.abs(clean) ** 2) / np.mean(np.abs(w) ** 2)))
