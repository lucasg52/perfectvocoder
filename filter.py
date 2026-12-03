"""Second-order RLC / damped-oscillator filtering.

The filter implemented below is the complex resonator form of the impulse
response derived in airesponse.md.  With m = 1, the real (physical) kernel is

    h(t) = (1 / omega_d) * exp(-zeta * omega_n * t) * sin(omega_d * t)   t >= 0
    h(t) = 0                                                            t <  0

where omega_n = nat_freq and omega_d = omega_n * sqrt(1 - zeta**2).  Replacing
sin by the single complex exponential gives the analytic (complex-valued)
kernel

    hc(t) = (1 / omega_d) * exp(p * t),      p = -zeta * omega_n + i * omega_d

so that Im(hc) = h exactly: the imaginary part of the filtered signal is the
oscillator displacement x(t) that airesponse.md describes, and the real part is
its quadrature partner (the cosine-phase component).  Because hc is a single
exponential, convolving it with the signal is a one-pole recursion -- the
discrete biquad of airesponse.md reduced to its resonant pole -- so the cost is
O(N) and no long convolution kernel is needed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rlc_filter_response(
    signal: ArrayLike,
    nat_freq: float,
    damp_ratio: float,
    dt: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Causal complex-valued response of an RLC / damped-oscillator filter.

    Returns ``(re, im)``: the real part is the quadrature (cosine-phase)
    component, the imaginary part is the physical oscillator displacement
    obtained by convolving ``signal`` with the kernel described in this
    module's docstring.  ``re + 1j * im`` reassembles the response, whose
    magnitude tracks the envelope of x(t).

    ``damp_ratio`` must satisfy 0 <= zeta < 1 (underdamped), since omega_d is
    only real, and the kernel only oscillates, there.
    """
    f = np.asarray(signal, dtype=np.float64).ravel()
    omega_n = float(nat_freq)
    zeta = float(damp_ratio)

    if f.ndim != 1:
        raise ValueError("signal must be a flat array of real values")
    if omega_n <= 0.0:
        raise ValueError("nat_freq must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if not 0.0 <= zeta < 1.0:
        raise ValueError("damp_ratio must satisfy 0 <= zeta < 1 (underdamped)")

    if f.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy()

    omega_d = omega_n * np.sqrt(1.0 - zeta * zeta)
    pole = -zeta * omega_n + 1j * omega_d

    # One-pole recursion, exact for the sampled kernel:
    #   y[n] = A * y[n-1] + g * f[n] * dt      (A = exp(p*dt), g = 1/omega_d)
    # which equals dt * sum_{k<=n} f[k] * hc((n-k) * dt).
    A = np.exp(pole * dt)
    g = dt / omega_d

    try:
        from scipy.signal import lfilter  # type: ignore[import-untyped]

        y = lfilter([g], [1.0, -A], f)
    except ImportError:
        # Same convolution, done in the frequency domain on the full kernel.
        n = f.size
        m = 1
        while m < 2 * n:
            m <<= 1
        t = dt * np.arange(n, dtype=np.float64)
        kernel = np.exp(pole * t)
        y = np.fft.ifft(np.fft.fft(kernel, m) * np.fft.fft(f, m))[:n] * g

    return np.ascontiguousarray(y.real), np.ascontiguousarray(y.imag)
