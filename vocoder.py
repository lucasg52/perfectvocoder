"""Cochlear-filterbank phase vocoder by gradient descent on waveform samples.

Pipeline:

1. Analyse ``testaudio.wav`` with a bank of resonant RLC channels from
   :mod:`filter` (log-spaced natural frequencies, shared damping ratio).
2. Warp each channel's log-compressed hair-cell response along time by a
   factor ``alpha`` (>1 stretches, <1 compresses).  This warped surface is the
   *target*.
3. Search for a waveform whose cochlear response matches that target in the L2
   norm, by gradient descent on every sample.

The inversion is magnitude-only, so it is under-determined: many waveforms
share a cochlear magnitude surface.  A pitch-preserving WSOLA warp supplies the
initial estimate, and the descent then corrects it against the target.

Gradient
--------
Each channel is a linear map on the real signal, ``y_k = L_k f`` with
``L_k[m, n] = g_k * A_k ** (m - n)`` for ``m >= n``.  Writing the loss in terms
of the complex cotangent ``lam_k = dLoss/dRe(y_k) + i * dLoss/dIm(y_k)``, the
chain rule for a real variable driven through a complex coefficient gives

    dLoss/df[n] = sum_k Re( conj(g_k) * mu_k[n] ),
    mu_k[n]     = sum_{m >= n} conj(A_k) ** (m - n) * lam_k[m]

so the adjoint is an *anti-causal* one-pole recursion.  Both directions are a
single ``lfilter`` pass per channel, making one optimiser step O(N * C) with no
matrix ever formed and no numerical differentiation.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile  # type: ignore[import-untyped]
from scipy.signal import lfilter  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


# --------------------------------------------------------------------------
# signal I/O
# --------------------------------------------------------------------------


def load_wav(path: str, target_rate: int) -> tuple[FloatArray, int]:
    """Load a mono waveform, resampling to ``target_rate`` if needed."""
    rate, raw = wavfile.read(path)
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim > 1:  # mix down
        x = x.mean(axis=1)
    if rate != target_rate:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        from math import gcd

        g = gcd(int(rate), int(target_rate))
        x = resample_poly(x, target_rate // g, rate // g)
    return x, int(target_rate)


def save_wav(path: str, x: FloatArray, rate: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    y = x / peak * 0.95 if peak > 0 else x
    wavfile.write(path, rate, np.asarray(y, dtype=np.float32))


# --------------------------------------------------------------------------
# filter bank
# --------------------------------------------------------------------------


@dataclass
class Bank:
    """Resonator bank coefficients, precomputed for a fixed sample spacing."""

    freqs_hz: FloatArray
    zeta: float
    dt: float
    A: ComplexArray  # per-channel pole step exp(p * dt)
    g: FloatArray  # per-channel input gain dt / omega_d

    @property
    def n_channels(self) -> int:
        return int(self.freqs_hz.size)


def design_bank(freqs_hz: NDArray[np.floating], zeta: float, dt: float) -> Bank:
    """Log-spaced resonators with a shared damping ratio ``zeta``."""
    w = np.asarray(freqs_hz, dtype=np.float64) * (2.0 * np.pi)
    if np.any(w <= 0.0):
        raise ValueError("channel frequencies must be positive")
    if not 0.0 <= zeta < 1.0:
        raise ValueError("zeta must satisfy 0 <= zeta < 1")
    omega_d = w * np.sqrt(1.0 - zeta * zeta)
    pole = -zeta * w + 1j * omega_d
    return Bank(
        freqs_hz=w / (2.0 * np.pi),
        zeta=float(zeta),
        dt=float(dt),
        A=np.exp(pole * dt),
        g=dt / omega_d,
    )


def analyze(bank: Bank, f: FloatArray) -> ComplexArray:
    """Complex response of every channel; shape ``(C, N)``.

    Equivalent to calling :func:`filter.rlc_filter_response` per channel, but
    vectorised over one lfilter call each instead of re-validating.
    """
    f = np.asarray(f, dtype=np.float64)
    out = np.empty((bank.n_channels, f.size), dtype=np.complex128)
    for k in range(bank.n_channels):
        out[k] = lfilter([bank.g[k]], [1.0, -bank.A[k]], f)
    return out


def adjoint(bank: Bank, lam: ComplexArray) -> FloatArray:
    """Apply the transpose of :func:`analyze` to a complex cotangent field."""
    grad = np.zeros(lam.shape[1], dtype=np.float64)
    for k in range(bank.n_channels):
        rev = lam[k][::-1]
        mu = lfilter([1.0], [1.0, -np.conj(bank.A[k])], rev)[::-1]
        grad += np.real(np.conj(bank.g[k]) * mu)
    return grad


# --------------------------------------------------------------------------
# hair-cell response and time warping
# --------------------------------------------------------------------------


def logmag(resp: ComplexArray, scale: FloatArray, eps: float) -> FloatArray:
    """Log-compressed envelope per channel: ``log(scale * |y| + eps)``."""
    m = np.abs(resp)
    return np.log(scale[:, None] * m + eps)


def warp_time(mat: FloatArray, alpha: float) -> FloatArray:
    """Stretch (>1) or compress (<1) every channel of ``mat`` along time."""
    c, n = mat.shape
    n2 = max(1, int(round(alpha * n)))
    dst = np.linspace(0.0, n - 1.0, n2)
    out = np.empty((c, n2), dtype=np.float64)
    src = np.arange(n, dtype=np.float64)
    for k in range(c):
        out[k] = np.interp(dst, src, mat[k])
    return out


def wsola(x: FloatArray, alpha: float, frame: int = 320, search: int = 96) -> FloatArray:
    """Pitch-preserving time scale, used to seed the optimiser.

    Overlap-adds frames of ``x`` at a synthesis hop of ``alpha * Ha``, choosing
    each analysis position by maximising correlation with the audio already
    written into the overlap region.
    """
    n = x.size
    frame = max(8, min(frame, n // 2 if n >= 16 else n))
    ha = max(1, frame // 2)
    hs = max(1, int(round(alpha * ha)))
    n_out = max(1, int(round(alpha * n)))
    buf = max(2 * frame, n_out + 2 * frame)
    out = np.zeros(buf, dtype=np.float64)
    norm = np.zeros(buf, dtype=np.float64)
    win = np.hanning(frame)

    syn = 0
    ana = 0
    while syn + frame < buf and ana + frame < n:
        target = int(round(syn / alpha))
        if syn == 0:
            cand = 0
        else:
            lo = max(0, target - search)
            hi = min(n - frame, target + search)
            if hi < lo:
                break
            ref = out[syn : syn + ha]
            cands = np.arange(lo, hi + 1)
            segs = x[cands[:, None] + np.arange(ha)[None, :]]
            scores = segs @ ref
            # mild pull toward the nominal position keeps timing drift bounded
            scores -= 1e-6 * (cands - target) ** 2 * (np.abs(ref).sum() + 1e-12)
            cand = int(cands[int(np.argmax(scores))])
        out[syn : syn + frame] += win * x[cand : cand + frame]
        norm[syn : syn + frame] += win
        ana = cand + ha
        syn += hs

    voiced = norm > 1e-8
    out[voiced] /= norm[voiced]
    return out[:n_out]


# --------------------------------------------------------------------------
# objective and optimiser
# --------------------------------------------------------------------------


def loss_and_grad(
    bank: Bank,
    f: FloatArray,
    target: FloatArray,
    scale: FloatArray,
    eps: float,
) -> tuple[float, FloatArray]:
    """Mean squared error of the log-magnitude surface, with its exact gradient."""
    resp = analyze(bank, f)
    m = np.abs(resp)
    sm = scale[:, None] * m + eps
    u = np.log(sm)
    diff = u - target
    loss = float(np.mean(diff * diff))

    # chain: dL/du -> dL/d|y| -> complex cotangent -> adjoint -> dL/df
    n_elem = target.size
    dL_du = 2.0 * diff / n_elem
    dL_dm = dL_du * scale[:, None] / sm
    safe = m > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(safe, dL_dm * resp / np.where(safe, m, 1.0), 0.0 + 0.0j)
    grad = adjoint(bank, lam.astype(np.complex128))
    return loss, grad


def optimize(
    bank: Bank,
    f0: FloatArray,
    target: FloatArray,
    scale: FloatArray,
    eps: float,
    iters: int = 1500,
    lr: float = 0.02,
    lr_min: float = 0.0,
    clip: float = 0.05,
    verbose: bool = True,
) -> tuple[FloatArray, list[float]]:
    """Adam over every sample of the waveform, with cosine lr annealing."""
    f = f0.copy()
    m1 = np.zeros_like(f)
    m2 = np.zeros_like(f)
    b1, b2, tiny = 0.9, 0.999, 1e-8
    hist: list[float] = []

    for step in range(1, iters + 1):
        loss, grad = loss_and_grad(bank, f, target, scale, eps)
        hist.append(loss)
        gnorm = float(np.linalg.norm(grad))
        if gnorm > clip and gnorm > 0.0:
            grad *= clip / gnorm
        if lr_min < lr and iters > 1:
            t = (step - 1) / (iters - 1)
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + np.cos(np.pi * t))
        else:
            cur_lr = lr
        m1 = b1 * m1 + (1.0 - b1) * grad
        m2 = b2 * m2 + (1.0 - b2) * grad * grad
        f -= cur_lr * (m1 / (1.0 - b1**step)) / (
            np.sqrt(m2 / (1.0 - b2**step)) + tiny
        )
        if verbose and (step % max(1, iters // 10) == 0 or step == 1):
            print(f"    step {step:5d}  loss {loss:.6f}  lr {cur_lr:.4f}  |grad| {gnorm:.3e}", flush=True)

    final, _ = loss_and_grad(bank, f, target, scale, eps)
    hist.append(final)
    return f, hist


# --------------------------------------------------------------------------
# experiment driver
# --------------------------------------------------------------------------


def run_experiment(
    path: str,
    alpha: float,
    n_channels: int,
    zeta: float,
    rate: int,
    iters: int,
    lr: float,
    eps: float,
    out_prefix: str,
    lr_min: float = 0.0,
    fmin: float = 90.0,
    fmax: float = 3600.0,
    init: str = "wsola",
    seed: int = 0,
) -> dict[str, float]:
    x, used_rate = load_wav(path, rate)
    rms = float(np.sqrt(np.mean(x * x))) or 1.0
    xn = x / rms  # unit-RMS working scale keeps lr meaningful

    freqs = np.exp(np.linspace(np.log(fmin), np.log(fmax), n_channels))
    bank = design_bank(freqs, zeta, 1.0 / used_rate)

    resp = analyze(bank, xn)
    base = np.abs(resp)
    scale = 1.0 / np.maximum(base.max(axis=1), 1e-12)
    lm = logmag(resp, scale, eps)
    target = warp_time(lm, alpha)
    n_out = target.shape[1]

    if init == "wsola":
        f0 = wsola(xn, alpha)
    elif init == "resample":
        f0 = np.interp(
            np.linspace(0.0, xn.size - 1.0, n_out), np.arange(xn.size), xn
        )
    else:
        rng = np.random.default_rng(seed)
        f0 = rng.standard_normal(n_out) * 0.1
    f0 = np.interp(np.linspace(0.0, f0.size - 1.0, n_out), np.arange(f0.size), f0)

    loss0, _ = loss_and_grad(bank, f0, target, scale, eps)
    print(f"  init ({init}) loss {loss0:.6f}", flush=True)

    f_opt, hist = optimize(bank, f0, target, scale, eps, iters=iters, lr=lr, lr_min=lr_min)
    loss1 = hist[-1]

    # per-channel error breakdown: which part of the membrane we fail to drive
    u_opt = logmag(analyze(bank, f_opt), scale, eps)
    per_ch = np.sqrt(np.mean((u_opt - target) ** 2, axis=1))
    order = np.argsort(per_ch)
    print(
        "  channel RMSE (nats): best "
        + ", ".join(f"{bank.freqs_hz[i]:.0f}Hz {per_ch[i]:.3f}" for i in order[:3])
        + " | worst "
        + ", ".join(f"{bank.freqs_hz[i]:.0f}Hz {per_ch[i]:.3f}" for i in order[-3:][::-1]),
        flush=True,
    )

    save_wav(f"{out_prefix}_init.wav", f0 * rms, used_rate)
    save_wav(f"{out_prefix}_opt.wav", f_opt * rms, used_rate)
    np.save(f"{out_prefix}_hist.npy", np.asarray(hist))

    print(f"  final loss {loss1:.6f}   improvement {100.0 * (1 - loss1 / loss0):.1f}%", flush=True)
    return {"loss_init": loss0, "loss_final": loss1, "n_out": float(n_out)}


def gradcheck(bank: Bank, f: FloatArray, target: FloatArray, scale: FloatArray, eps: float) -> float:
    """Max relative error between the adjoint gradient and a dense-matrix one.

    Builds each channel's lower-triangular Toeplitz map explicitly and backpropagates
    through it, which avoids the step-size noise of finite differences.
    """
    n = f.size
    idx = np.arange(n)
    lag = idx[:, None] - idx[None, :]
    keep = lag >= 0
    grad_ref = np.zeros(n, dtype=np.float64)
    loss_ref = 0.0
    for k in range(bank.n_channels):
        mat = np.where(keep, bank.g[k] * bank.A[k] ** np.maximum(lag, 0), 0.0 + 0.0j)
        y = mat @ f
        m = np.abs(y)
        sm = scale[k] * m + eps
        diff = np.log(sm) - target[k]
        loss_ref += float(np.mean(diff * diff))
        dL_dm = (2.0 * diff / (bank.n_channels * n)) * scale[k] / sm
        safe = m > 1e-12
        lam = np.where(safe, dL_dm * y / np.where(safe, m, 1.0), 0.0 + 0.0j)
        grad_ref += np.real(mat.conj().T @ lam)
    loss_ref /= bank.n_channels

    loss, grad = loss_and_grad(bank, f, target, scale, eps)
    rel = np.abs(grad_ref - grad) / (np.abs(grad_ref) + np.abs(grad) + 1e-18)
    print(f"  loss dense {loss_ref:.10f} vs adjoint {loss:.10f}")
    return float(np.max(rel))


def stft_db(x: FloatArray, frame: int = 256, hop: int = 64) -> FloatArray:
    """Magnitude spectrogram in dB -- an independent yardstick, not our own bank."""
    win = np.hanning(frame)
    n_frames = 1 + max(0, (x.size - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    return 20.0 * np.log10(np.maximum(mag, 1e-9)).T


def spec_dist(a: FloatArray, b: FloatArray, frame: int = 256, hop: int = 64) -> float:
    """Mean absolute dB error between two waveforms' spectrograms."""
    sa, sb = stft_db(a, frame, hop), stft_db(b, frame, hop)
    if sa.shape[1] != sb.shape[1]:
        cols = np.linspace(0, sa.shape[1] - 1, sb.shape[1])
        sa = np.interp(cols, np.arange(sa.shape[1]), sa.T).T
    return float(np.mean(np.abs(sa - sb)))


def f0_contour(x: FloatArray, rate: int, hop: int = 80, fmin: float = 60.0, fmax: float = 400.0) -> FloatArray:
    """Autocorrelation F0 track in Hz, NaN where unvoiced."""
    lo, hi = int(rate / fmax), int(rate / fmin)
    frame = 2 * hi
    out = []
    for start in range(0, max(1, x.size - frame), hop):
        seg = x[start : start + frame]
        seg = seg - seg.mean()
        e = float(np.dot(seg, seg))
        if e < 1e-8:
            out.append(np.nan)
            continue
        ac = np.correlate(seg, seg, mode="full")[frame - 1 :]
        cand = ac[lo : hi + 1]
        k = int(np.argmax(cand))
        if cand[k] / e < 0.3:
            out.append(np.nan)
        else:
            out.append(rate / (lo + k))
    return np.asarray(out)


def evaluate(files: list[str], rate: int) -> None:
    """Compare candidate waveforms against the original on independent metrics."""
    ref, _ = load_wav(files[0], rate)
    ref = ref / (float(np.sqrt(np.mean(ref * ref))) or 1.0)
    f0_ref = f0_contour(ref, rate)
    voiced = ~np.isnan(f0_ref)
    print(f"reference {files[0]}: {ref.size} samples, voiced frames {int(voiced.sum())}")
    for path in files[1:]:
        y, _ = load_wav(path, rate)
        y = y / (float(np.sqrt(np.mean(y * y))) or 1.0)
        d = spec_dist(ref, y)
        f0 = f0_contour(y, rate)
        n = min(voiced.sum(), (~np.isnan(f0)).sum())
        r = np.corrcoef(f0_ref[:n], f0[:n])[0, 1] if n > 3 else float("nan")
        med = float(np.nanmedian(np.abs(f0 - f0_ref))) if n > 3 else float("nan")
        print(f"  {os.path.basename(path):28s} spec dB err {d:6.2f}   "
              f"F0 corr {r:5.2f}   F0 median |err| {med:6.1f} Hz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="testaudio.wav")
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--zeta", type=float, default=0.15)
    ap.add_argument("--rate", type=int, default=8000)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lrmin", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--init", default="wsola", choices=["wsola", "resample", "noise"])
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--eval", nargs="+", metavar="WAV", help="first file is the reference")
    args = ap.parse_args()

    if args.eval:
        evaluate(args.eval, args.rate)
        return

    if args.gradcheck:
        x, rate = load_wav(args.audio, args.rate)
        x = x / (float(np.sqrt(np.mean(x * x))) or 1.0)
        n = min(600, x.size)
        x = x[:n]
        bank = design_bank(np.exp(np.linspace(np.log(90), np.log(3600), 8)), args.zeta, 1.0 / rate)
        resp = analyze(bank, x)
        scale = 1.0 / np.maximum(np.abs(resp).max(axis=1), 1e-12)
        target = warp_time(logmag(resp, scale, args.eps), 1.3)
        f0 = wsola(x, 1.3)
        print("max relative grad error:", gradcheck(bank, f0, target, scale, args.eps))
        return

    print(f"experiment -> {args.out}  alpha={args.alpha} C={args.channels} "
          f"zeta={args.zeta} iters={args.iters} lr={args.lr}->{args.lrmin} init={args.init}", flush=True)
    run_experiment(
        args.audio, args.alpha, args.channels, args.zeta, args.rate,
        args.iters, args.lr, args.eps, args.out, lr_min=args.lrmin, init=args.init,
    )


if __name__ == "__main__":
    main()
