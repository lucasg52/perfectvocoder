"""Bank of RLC filters modelling the cochlear membrane and hair-cell response.

Each filter channel in :func:`cochlear_response` is a resonator from
:mod:`filter` tuned to its own natural frequency, standing in for a location
along the basilar membrane.  The magnitude of that channel's complex response
is the local mechanical drive, and the compressed (log) version of it is the
firing-rate-like output of the hair cells it stimulates.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from filter import rlc_filter_response


def cochlear_response(
    signal: ArrayLike,
    nat_freqs: ArrayLike,
    damp_ratio: float,
    dt: float = 1.0,
    epsilon: float = 1e-6,
) -> NDArray[np.float64]:
    """Log-compressed magnitude of a bank of RLC filters driven by ``signal``.

    Every natural frequency in ``nat_freqs`` defines one response channel: the
    signal is filtered by :func:`filter.rlc_filter_response`, the complex
    response is reduced to its magnitude ``sqrt(re**2 + im**2)``, ``epsilon``
    is added, and the natural log is taken.  The result is one row per channel,
    as a 2-D array of shape ``(len(nat_freqs), len(signal))``.

    The magnitude is the envelope of the resonator's oscillation rather than
    its instantaneous displacement, so a channel responds to energy at its
    tuned frequency regardless of the signal's phase at that moment.  The
    logarithm compresses that envelope into the saturating response of a hair
    cell, and ``epsilon`` keeps the log finite where the envelope dies away.
    """
    f = np.asarray(signal, dtype=np.float64).ravel()
    omegas = np.asarray(nat_freqs, dtype=np.float64).ravel()

    if np.any(omegas <= 0.0):
        raise ValueError("every nat_freq must be positive")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    out: NDArray[np.float64] = np.empty((omegas.size, f.size), dtype=np.float64)
    for k, omega_n in enumerate(omegas):
        re, im = rlc_filter_response(f, float(omega_n), damp_ratio, dt)
        out[k] = np.log(np.hypot(re, im) + epsilon)

    return out
