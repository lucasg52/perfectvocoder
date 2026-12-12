"""Generate report/index.html from the RLC experiment logs.

Reads out/*.log and out/*_hist.npy, copies the audio the tables reference into
report/audio/, and renders a self-contained page whose only assets are the
vendored KaTeX files in report/assets/katex/.  No network access is used at
build time or at page load.
"""

from __future__ import annotations

import json
import os
import re
import shutil

import numpy as np
from jinja2 import Template

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "out"
REPORT = "report"
AUDIO_DIR = os.path.join(REPORT, "audio")
SPEC_DIR = os.path.join(REPORT, "spectro")

# spectrogram settings, per spec
SPEC_RATE = 8000
SPEC_NFFT = 1024  # Hann window, 1024 bins
SPEC_HOP_MULT = 4  # hop = NFFT/4 -> 75% overlap
SPEC_HOP = SPEC_NFFT // SPEC_HOP_MULT
SPEC_OVERLAP = int(round(100 * (1 - 1 / SPEC_HOP_MULT)))  # 75
# The clip window is quoted from g4_st_opt.wav, which is a 1.5x stretch, so it
# has to be divided back into source time and then re-scaled per clip. Every
# figure therefore shows the same words, at each file's own timescale.
SPEC_CANON = (0.67, 1.78)
SPEC_CANON_ALPHA = 1.5
SPEC_T0 = SPEC_CANON[0] / SPEC_CANON_ALPHA  # 0.4467 s in source time
SPEC_T1 = SPEC_CANON[1] / SPEC_CANON_ALPHA  # 1.1867 s in source time
SPEC_FMIN, SPEC_FMAX = 10.0, 4000.0  # linear frequency axis
SPEC_W, SPEC_H = 256, 512  # px: time axis narrow, frequency axis tall
SPEC_DB_RANGE = 80.0  # common dynamic range across every figure
SPEC_CMAP = "magma"

KV_RE = re.compile(r"(\w+)=([^\s]+)")


def parse_log(path: str) -> dict | None:
    """Parse a vocoder.py run log.

    Tolerates both header formats: the RLC-era line has no bank/order fields,
    and the gammatone-era one inserts them before zeta.
    """
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    kv = dict(KV_RE.findall(txt.split("\n", 1)[0]))
    m_final = re.search(r"final loss ([\d.]+)", txt)
    m_init = re.search(r"init \(\w+\) loss ([\d.]+)", txt)
    if "alpha" not in kv or not m_final:
        return None
    lr, _, lrmin = kv.get("lr", "0").partition("->")
    return {
        "slug": os.path.basename(path)[:-4],
        "alpha": float(kv["alpha"]),
        "C": int(kv.get("C", 0)),
        "zeta": float(kv.get("zeta", 0.0)),
        "iters": int(kv.get("iters", 0)),
        "lr": float(lr),
        "lrmin": float(lrmin) if lrmin else float(lr),
        "init": kv.get("init", "?"),
        "bank": kv.get("bank", "rlc"),
        "order": int(kv["order"]) if "order" in kv else 0,
        "loss_init": float(m_init.group(1)) if m_init else None,
        "loss_final": float(m_final.group(1)),
    }


def find_runs() -> dict[str, dict]:
    """Map a run's output prefix to its parsed config, keyed by wav basename."""
    runs: dict[str, dict] = {}
    for log in sorted(os.listdir(OUT)):
        if not log.endswith(".log"):
            continue
        prefix = os.path.join(OUT, log[:-4])
        if not os.path.exists(prefix + "_opt.wav"):
            continue
        parsed = parse_log(prefix + ".log")
        if parsed:
            runs[os.path.basename(prefix)] = parsed
    return runs


def audio_button(prefix: str, label: str) -> dict | None:
    """Copy a run's wav into the report and return a play-button descriptor."""
    src = os.path.join(OUT, prefix + ".wav")
    if not os.path.exists(src):
        return None
    dst = os.path.basename(src)
    shutil.copy2(src, os.path.join(AUDIO_DIR, dst))
    return {"label": label, "file": dst, "kb": os.path.getsize(src) // 1024}


def curve_svg(series: list[tuple[str, str, np.ndarray]], w=760, h=250, pad=46) -> str:
    """Hand-rolled SVG line chart: log-y loss curves, no plotting library."""
    finite = [s for s in series if s[2].size > 1]
    if not finite:
        return ""
    lo = min(float(np.min(s[2][1:])) for s in finite)
    hi = max(float(np.max(s[2][1:])) for s in finite)
    lo, hi = max(lo, 1e-4), hi * 1.2
    lg0, lg1 = np.log10(lo), np.log10(hi)

    def sx(i, n):
        return pad + (w - pad - 12) * i / max(n - 1, 1)

    def sy(v):
        v = max(float(v), lo)
        return h - pad - (h - pad - 18) * (np.log10(v) - lg0) / (lg1 - lg0)

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        y = pad + (h - pad - 18) * frac
        val = 10 ** (lg1 - (lg1 - lg0) * frac)
        parts.append(f'<line x1="{pad}" y1="{y:.1f}" x2="{w-12}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad-6}" y="{y+3.5:.1f}" class="tick" text-anchor="end">{val:.3g}</text>')
    for label, color, vals in finite:
        v = vals[1:] if vals.size > 1 else vals
        step = max(1, v.size // 240)
        pts = " ".join(f"{sx(i, v.size):.1f},{sy(v[i]):.2f}" for i in range(0, v.size, step))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.7"/>')
    parts.append("</svg>")
    legend = " ".join(
        f'<span class="leg"><i style="background:{c}"></i>{l}</span>' for l, c, _ in series
    )
    return "".join(parts) + f'<div class="legend">{legend}</div>'


# --------------------------------------------------------------------------
# independent audio metrics
#
# Deliberately re-implemented here rather than imported from vocoder.py: the
# branch this report is built on still carries the original f0_contour, which
# saturated at the top of its search range and reported 400 Hz for everything.
# Keeping a correct copy makes the report reproducible regardless of which
# branch is checked out.
# --------------------------------------------------------------------------


def read_wav(path: str) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile  # type: ignore[import-untyped]

    rate, raw = wavfile.read(path)
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(rate)


def load_resampled(path: str, target_rate: int) -> tuple[np.ndarray, int]:
    """Load and genuinely resample to ``target_rate``.

    The source clip is 44.1 kHz while every run is 8 kHz; comparing their
    spectrograms directly is meaningless because the frequency axes differ.
    """
    from math import gcd

    from scipy.signal import resample_poly  # type: ignore[import-untyped]

    x, rate = read_wav(path)
    if rate != target_rate:
        g = gcd(rate, target_rate)
        x = resample_poly(x, target_rate // g, rate // g)
    return x, target_rate


def write_wav(path: str, x: np.ndarray, rate: int) -> None:
    from scipy.io import wavfile  # type: ignore[import-untyped]

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    y = x / peak * 0.95 if peak > 0 else x
    wavfile.write(path, rate, np.asarray(y, dtype=np.float32))


def stft_db(x: np.ndarray, frame: int = 256, hop: int = 64) -> np.ndarray:
    win = np.hanning(frame)
    n_frames = 1 + max(0, (x.size - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    mag = np.abs(np.fft.rfft(x[idx] * win, axis=1))
    return 20.0 * np.log10(np.maximum(mag, 1e-9)).T


def spec_dist(a: np.ndarray, b: np.ndarray, frame: int = 256, hop: int = 64) -> float:
    """Mean absolute dB error, reference resampled column-wise onto the candidate."""
    sa, sb = stft_db(a, frame, hop), stft_db(b, frame, hop)
    if sa.shape[1] != sb.shape[1]:
        cols = np.linspace(0, sa.shape[1] - 1, sb.shape[1])
        sa = np.stack([np.interp(cols, np.arange(sa.shape[1]), sa[f]) for f in range(sa.shape[0])])
    return float(np.mean(np.abs(sa - sb)))


def f0_contour(x: np.ndarray, rate: int, hop: int = 80, fmin: float = 60.0, fmax: float = 400.0) -> np.ndarray:
    """Autocorrelation F0 in Hz, NaN where unvoiced.

    Only genuine local maxima qualify as candidates, so a pitchless frame
    reports NaN instead of latching onto the search boundary.
    """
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
        ac = np.correlate(seg, seg, mode="full")[frame - 1 :] / e
        win = ac[lo : hi + 1]
        peaks = np.nonzero((win[1:-1] > win[:-2]) & (win[1:-1] >= win[2:]) & (win[1:-1] > 0.3))[0]
        if peaks.size == 0:
            out.append(np.nan)
        else:
            out.append(rate / (lo + 1 + int(peaks[int(np.argmax(win[1:-1][peaks]))])))
    return np.asarray(out)


def audio_metrics(path: str, ref: np.ndarray) -> dict:
    x, rate = read_wav(path)
    x = x / (float(np.sqrt(np.mean(x * x))) or 1.0)
    f0 = f0_contour(x, rate)
    return {
        "spec": spec_dist(ref, x),
        "f0": float(np.nanmedian(f0)),
        "voiced": float(np.mean(~np.isnan(f0)) * 100.0),
    }


def stft_power_db(x: np.ndarray, rate: int) -> np.ndarray:
    """Power spectrogram in dB from a Hann-windowed STFT (SPEC_NFFT / SPEC_HOP)."""
    win = np.hanning(SPEC_NFFT)
    n_frames = 1 + max(0, (x.size - SPEC_NFFT) // SPEC_HOP)
    idx = np.arange(SPEC_NFFT)[None, :] + SPEC_HOP * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(x[idx] * win, n=SPEC_NFFT, axis=1)
    return 10.0 * np.log10(np.maximum(np.abs(spec) ** 2, 1e-24))


def _window(path: str, alpha: float = 1.0) -> np.ndarray:
    """Load, resample to the report rate, RMS-normalise, crop the clip window.

    ``alpha`` is the clip's time-scale factor: a 1.5x stretch puts the same
    words 1.5x further along its own timeline than the source has them.
    """
    x, rate = load_resampled(path, SPEC_RATE)
    x = x / (float(np.sqrt(np.mean(x * x))) or 1.0)
    lo = int(SPEC_T0 * alpha * rate)
    hi = min(int(SPEC_T1 * alpha * rate), x.size)
    return x[lo:hi]


def db_scale(jobs: list[tuple[str, float]]) -> tuple[float, float]:
    """One shared dB window for every figure, spanning all of them.

    Per-image autoscaling would destroy comparability -- a quieter output would
    look identical to a louder one, which is the whole point of the grid. The
    ceiling has to come from the union of all clips rather than the source
    alone, because the optimised outputs can exceed the source's peak and would
    otherwise clip.
    """
    top = max(float(np.nanmax(stft_power_db(_window(p, a), SPEC_RATE))) for p, a in jobs)
    return top - SPEC_DB_RANGE, top


def make_spectrogram(path: str, name: str, vmin: float, vmax: float, alpha: float) -> str:
    seg = _window(path, alpha)
    db = stft_power_db(seg, SPEC_RATE)
    fig = plt.figure(figsize=(SPEC_W / 100.0, SPEC_H / 100.0), dpi=100)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.imshow(
        db.T,
        aspect="auto",
        origin="lower",
        cmap=SPEC_CMAP,
        vmin=vmin,
        vmax=vmax,
        extent=(0.0, seg.size / SPEC_RATE, 0.0, SPEC_RATE / 2.0),
    )
    ax.set_ylim(SPEC_FMIN, SPEC_FMAX)
    ax.set_axis_off()
    fig.savefig(os.path.join(SPEC_DIR, name), dpi=100, pad_inches=0.0)
    plt.close(fig)
    return name


TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cochlear RLC filterbank phase vocoder</title>
<link rel="stylesheet" href="assets/katex/katex.min.css">
<script defer src="assets/katex/katex.min.js"></script>
<style>
:root { --fg:#1c1f24; --mut:#5b6570; --line:#dfe3e8; --bg:#fff; --accent:#245bd8; }
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.65 ui-sans-serif, system-ui, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:900px; margin:0 auto; padding:3rem 1.5rem 6rem; }
h1 { font-size:2rem; line-height:1.2; letter-spacing:-0.01em; margin:0 0 .4rem; }
h2 { font-size:1.35rem; margin:3rem 0 .8rem; padding-top:1.4rem; border-top:1px solid var(--line); }
h3 { font-size:1.05rem; margin:1.8rem 0 .4rem; color:var(--mut); }
p, li { max-width:66ch; }
code { font:0.9em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background:#f4f6f8; padding:.1em .35em; border-radius:3px; }
.eq { overflow-x:auto; margin:1.1rem 0; padding:.8rem 1rem; background:#fafbfc;
  border:1px solid var(--line); border-radius:6px; }
.note { color:var(--mut); font-size:.92rem; max-width:66ch; }
.stub { display:inline-block; font-size:.8rem; font-weight:600; letter-spacing:.04em;
  text-transform:uppercase; color:#8a5a00; background:#fff4d6; border:1px solid #f0d9a0;
  padding:.15rem .5rem; border-radius:99px; vertical-align:middle; }
table { border-collapse:collapse; width:100%; margin:1.2rem 0; font-size:.93rem; }
th, td { text-align:left; padding:.5rem .6rem; border-bottom:1px solid var(--line); vertical-align:middle; }
th { font-weight:600; color:var(--mut); font-size:.8rem; text-transform:uppercase; letter-spacing:.03em; }
td.num { font-variant-numeric:tabular-nums; text-align:right; }
td.bad { color:#b3261e; font-weight:600 }
.best { background:#f0f7ef; }
.chart { width:100%; height:auto; display:block }
.chart .grid { stroke:var(--line); stroke-width:1 }
.chart .tick { fill:var(--mut); font-size:10px; font-family:ui-monospace, monospace }
.legend { font-size:.85rem; color:var(--mut); margin-top:.4rem }
.leg { margin-right:1rem; white-space:nowrap }
.leg i { display:inline-block; width:12px; height:3px; margin-right:.35rem; vertical-align:middle }
audio { height:32px; width:230px; vertical-align:middle }
.play { display:flex; flex-direction:column; gap:.5rem }
audio { background:#f4f6f8; border-radius:6px }
.kv { color:var(--mut); font-size:.85rem }
figure { margin:1.4rem 0 }
figcaption { font-size:.85rem; color:var(--mut); margin-top:.5rem; max-width:66ch }
.specs { display:flex; flex-wrap:wrap; gap:1rem; margin:1.2rem 0; align-items:flex-start }
figure.spec { margin:0; flex:0 0 auto }
figure.spec img { width:256px; height:512px; display:block;
  border:1px solid var(--line); border-radius:4px }
figure.spec figcaption { max-width:256px; margin-top:.4rem; font-size:.8rem; line-height:1.45 }
figure.spec .sub { color:var(--mut); font-size:.75rem }
.refblock { display:flex; gap:1.4rem; align-items:flex-start; flex-wrap:wrap;
  padding:1.1rem 1.2rem; background:#fafbfc; border:1px solid var(--line); border-radius:8px; margin:1.4rem 0 }
.refblock .txt { flex:1 1 260px; min-width:240px }
</style>
</head>
<body>
<main>
<h1>Cochlear RLC filterbank phase vocoder</h1>
<p><span class="stub">work in progress</span></p>
<p class="note">Time-scale modification by inverting a resonant filterbank: the RLC model
first, then the gammatone loss that replaced it. Listening clips are included. Still
incomplete &mdash; later sections are not written yet.</p>

<div class="refblock">
  <figure class="spec">
    <img src="spectro/{{ spec_ref.img }}" width="256" height="512" alt="Source spectrogram">
    <figcaption>Source, {{ spec_ref.t0 }}&ndash;{{ spec_ref.t1 }} s<span class="sub"><br>{{ spec_ref.note }}</span></figcaption>
  </figure>
  <div class="txt">
    <h3 style="margin-top:0">Reference clip</h3>
    <audio controls preload="none" src="audio/source_8k.wav"></audio>
    <p>The recording is {{ spec_ref.dur }} s of speech, originally captured at
    {{ spec_ref.src_rate }} Hz and resampled to 8 kHz for everything that follows.
    Every spectrogram in this report covers the same words &mdash; the
    &ldquo;brown fox&rdquo; passage, quoted as {{ spec_ref.canon }}&nbsp;s on the
    timeline of the 1.5&times; stretched clip, which is {{ spec_ref.t0 }}&ndash;{{
    spec_ref.t1 }}&nbsp;s here. Each clip is windowed at its own time scale, so the
    same syllables land in the same place in every panel, and all panels share one
    dB scale, so figures can be compared directly.</p>
    <p class="note">Orientation is the conventional one: time runs left to right,
    frequency runs bottom to top from {{ spec_ref.fmin }} Hz to
    {{ spec_ref.fmax }} Hz on a linear scale. Every panel spans the same
    {{ spec_ref.win_ms }}&nbsp;ms of the recording, so a stretched panel occupies
    proportionally more of its own seconds and a compressed panel fewer. The tall
    axis is deliberate &mdash; it puts the resolution where the formants and
    harmonics are.</p>
  </div>
</div>

<h2>1. The filter</h2>
<p>We model a small section of the cochlear membrane as a damped harmonic oscillator
driven by the incoming signal. With unit mass, the governing equation is</p>
<div class="eq">$$\ddot{x}(t) + 2\zeta\omega_n\,\dot{x}(t) + \omega_n^2\,x(t) = F(t)$$</div>
<p>whose causal impulse response &mdash; the kernel we convolve the force signal with &mdash; is</p>
<div class="eq">$$h(t) = \begin{cases} \dfrac{1}{\omega_d}\, e^{-\zeta\omega_n t}\sin(\omega_d t) & t \ge 0 \\ 0 & t \lt 0 \end{cases}
\qquad \omega_d = \omega_n\sqrt{1-\zeta^2}$$</div>
<p>Causality is what makes it usable as a real-time filter: the response cannot precede
the force. The kernel is a decaying sinusoid, $h(t) = c\,e^{at}\sin(\omega t)$, with a
negative decay rate $a = -\zeta\omega_n$ so energy leaves the system.</p>

<h3>Why a complex response</h3>
<p>The physical displacement $x(t)$ is real, but a real-only representation throws away
the phase information a vocoder needs. We keep the single resonant pole rather than both,
giving the analytic kernel</p>
<div class="eq">$$h_c(t) = \frac{1}{\omega_d}\exp\!\big(p\,t\big), \qquad p = -\zeta\omega_n + i\,\omega_d$$</div>
<p>so that $\operatorname{Im} h_c = h$ exactly. The imaginary component of the filtered
signal is the oscillator displacement the derivation above describes, and the real
component is its cosine-phase quadrature. Writing $\sin$ as a single exponential rather
than the difference of two is what makes the kernel one exponential instead of two, and
that is what buys the fast gradient later.</p>
<p class="note">This constrains the model to the underdamped case $0 \le \zeta \lt 1$;
beyond that $\omega_d$ turns imaginary and the kernel stops oscillating.</p>

<h2>2. Hair-cell compression</h2>
<p>Each channel's complex response $y_k = F * h_c$ is reduced to an envelope and passed
through a logarithm, which is our stand-in for the saturating response of a hair cell:</p>
<div class="eq">$$u_k[n] = \log\!\big(s_k\,|y_k[n]| + \epsilon\big), \qquad |y_k| = \sqrt{\operatorname{Re}^2 + \operatorname{Im}^2}$$</div>
<p>Using the magnitude rather than the displacement itself makes a channel respond to
energy at its tuned frequency regardless of the signal's instantaneous phase. $s_k$ is a
per-channel normalisation constant, and $\epsilon$ keeps the logarithm finite where the
envelope dies away.</p>

<h2>3. Inverting the bank</h2>
<p>Time-scale modification is applied to this response surface rather than to the
waveform: warp every channel along time by a factor $\alpha$, then search for a waveform
whose cochlear response matches the warped target $T$ in the mean-square sense,</p>
<div class="eq">$$\mathcal{L}(f) = \frac{1}{CN}\sum_{k=1}^{C}\sum_{n}\big(u_k[n] - T_k[n]\big)^2$$</div>
<h3>The gradient is exact and cheap</h3>
<p>Each channel is a <em>linear</em> map on the real signal, $y_k = L_k f$, with
$L_k[m,n] = g_k A_k^{\,m-n}$ for $m \ge n$ and $A_k = e^{p\,dt}$. Because it is linear we
never need autodiff and never form a matrix: the transpose of a causal one-pole
convolution is an anti-causal one,</p>
<div class="eq">$$\frac{\partial \mathcal{L}}{\partial f[n]} = \sum_k \operatorname{Re}\!\Big(\bar{g}_k \sum_{m \ge n} \bar{A}_k^{\,m-n}\,\lambda_k[m]\Big), \qquad \lambda_k = \frac{\partial\mathcal{L}}{\partial\operatorname{Re}y_k} + i\,\frac{\partial\mathcal{L}}{\partial\operatorname{Im}y_k}$$</div>
<p>so both directions are a single filtering pass per channel and one optimiser step costs
$O(NC)$. Measured at $N = 17676$ samples this is about 52&nbsp;ms per step at 32 channels
&mdash; roughly 100&nbsp;s for a full 2000-step run, far cheaper than the brute-force
convolution the approach first suggests.</p>
<p class="note">Validated against an explicit dense-matrix reference: the adjoint gradient
matches to $4\times10^{-13}$ relative error, and the filterbank agrees with the standalone
<code>filter.rlc_filter_response</code> to machine precision.</p>
<p>The inversion is magnitude-only and therefore heavily under-determined &mdash; many
waveforms share a cochlear magnitude surface. A pitch-preserving WSOLA warp seeds the
optimiser instead of starting from noise.</p>

<h2>4. Results</h2>
<p>Optimisation used Adam over every sample. Two things mattered far more than run length.
The first was the learning-rate schedule: annealing dominates, and annealing all the way
to zero is worse than stopping at a small floor. Tripling the iteration budget at a
constant rate barely moved the loss, which says the plateau is Adam's asymptotic noise
floor rather than a lack of compute.</p>
<figure>
{{ e4_chart }}
<figcaption>Identity round-trip ($\alpha=1$), same seed and bank, loss versus Adam step.
The two flat traces hold their learning rate constant; the annealed trace keeps descending
through the same number of steps. A $0.6$ rate never settles &mdash; it orbits.</figcaption>
</figure>
<p>The second was the test itself. At $\alpha = 1$ the target is the signal's own response,
so the original waveform scores exactly zero &mdash; the loss we reach measures the
optimiser, not the model. That gives a floor to compare the real tasks against.</p>

<h3>Runs</h3>
<p>Listen below. <em>seed</em> is the waveform before optimisation, <em>result</em> after.
The reference clip is the source recording resampled to 8&nbsp;kHz.</p>
<table>
<thead><tr><th>run</th><th>config</th><th class="num">seed loss</th><th class="num">final loss</th><th>audio</th></tr></thead>
<tbody>
{% for r in rows %}
<tr class="{{ 'best' if r.best else '' }}">
  <td><strong>{{ r.title }}</strong><br><span class="kv">{{ r.note }}</span></td>
  <td class="kv">&alpha;={{ r.alpha }}<br>C={{ r.C }}, &zeta;={{ r.zeta }}<br>{{ r.iters }} steps, lr {{ r.lr }}&rarr;{{ r.lrmin }}</td>
  <td class="num">{{ '%.4f'|format(r.loss_init) if r.loss_init is not none else '&mdash;' }}</td>
  <td class="num">{{ '%.4f'|format(r.loss_final) }}</td>
  <td class="play">
    {% if r.ref %}<audio controls preload="none" src="audio/{{ r.ref }}"></audio>{% endif %}
    {% if r.init %}<audio controls preload="none" src="audio/{{ r.init }}"></audio>{% endif %}
    {% if r.opt %}<audio controls preload="none" src="audio/{{ r.opt }}"></audio>{% endif %}
  </td>
</tr>
{% endfor %}
</tbody>
</table>
<p class="kv">Audio rows, top to bottom where two clips are shown: reference, seed, result.</p>

<h3>Spectrograms</h3>
<p>Seed against result for the same runs. The seed clips that start from noise have no
structure to speak of; the WSOLA seeds have the right shape but the wrong fine detail.</p>
<div class="specs">
{% for s in specs_rlc %}
  <figure class="spec">
    <img src="spectro/{{ s.img }}" width="256" height="512" alt="{{ s.alt }}">
    <figcaption>{{ s.title }}<span class="sub"><br>{{ s.sub }}</span></figcaption>
  </figure>
{% endfor %}
</div>

<h3>Convergence study</h3>
<p>All identity round-trips, 32 channels, noise seed, so only the schedule differs.</p>
<table>
<thead><tr><th>configuration</th><th class="num">steps</th><th class="num">final loss</th></tr></thead>
<tbody>
{% for c in conv %}
<tr class="{{ 'best' if c.best else '' }}"><td>{{ c.label }}</td><td class="num">{{ c.iters }}</td><td class="num">{{ '%.4f'|format(c.loss) }}</td></tr>
{% endfor %}
</tbody>
</table>

<h2>5. A better loss function: the gammatone</h2>
<p>The RLC bank has one structural flaw as a cochlear model. A shared damping ratio fixes
each channel&rsquo;s bandwidth as a <em>fraction</em> of its centre frequency, but the basilar
membrane does not scale that way &mdash; bandwidth grows sub-linearly, described by the
equivalent rectangular bandwidth</p>
<div class="eq">$$\mathrm{ERB}(f) = 24.7\left(\frac{4.37\,f}{1000} + 1\right)\ \mathrm{Hz}, \qquad \sigma = 2\pi\,(1.019)\,\mathrm{ERB}(f_c)$$</div>
<p>Replacing the resonator with a gammatone of time-exponent $n$ gives an analytic kernel</p>
<div class="eq">$$h_n(t) = t^{\,n}\,e^{p t}, \qquad p = -\sigma + i\,\omega_c, \qquad
g_n(t) = t^{\,n}e^{-\sigma t}\cos(\omega_c t + \phi)$$</div>
<p>where the real form is what appears in the literature and $h_n$ is its single-sided
counterpart, keeping the same one-pole-cascade structure the RLC inversion relied on.</p>

<h3>Making $t^n$ exact</h3>
<p>A cascade of $n+1$ identical one-poles is the obvious implementation, and it is wrong:
its impulse response is a binomial, not a power,</p>
<div class="eq">$$\mathcal{Z}^{-1}\!\left\{\frac{1}{(1-Az^{-1})^{n+1}}\right\} = \binom{k+n}{n}A^{k} \;\ne\; k^{n}A^{k}$$</div>
<p>which measured 5&ndash;22% off the intended envelope. The fix costs nothing, because the
generating function of a power is rational with that same denominator &mdash; the Eulerian
polynomial $A_n$ supplies the numerator:</p>
<div class="eq">$$\sum_{k\ge 0} k^{n} x^{k} = \frac{x\,A_n(x)}{(1-x)^{n+1}}, \qquad
H(z) = \frac{b(z)}{(1-Az^{-1})^{n+1}}$$</div>
<p>so the section keeps one denominator and gains $n+1$ numerator taps. The kernel then
matches the sampled $t^n e^{pt}$ to $5\times10^{-14}$, and because the adjoint of a causal
convolution is still just a reversed pass with conjugated coefficients, <strong>one
optimiser step costs the same as it did at order 0</strong> &mdash; 52&ndash;65&nbsp;ms at
32 channels regardless of $n$. Gradients were re-checked against a dense-matrix reference
for every order ($3\times10^{-10}$ at $n{=}2$, $9\times10^{-6}$ at $n{=}4$, degrading only
through IIR conditioning).</p>

<h3>Comparing banks honestly</h3>
<p>A loss of 0.09 under one bank is not better than 0.13 under another: they measure
different surfaces with different dynamic ranges. What is comparable is each bank&rsquo;s
task loss against <em>its own</em> identity floor, measured in the same batch with the same
seed, schedule and channel count. A ratio near 1 means the warped target is essentially
realisable; a large ratio means the bank is asking for something no waveform can produce.</p>
<table>
<thead><tr><th>bank</th><th class="num">identity floor</th><th class="num">stretch</th><th class="num">ratio</th><th class="num">compress</th><th class="num">ratio</th></tr></thead>
<tbody>
{% for b in banks %}
<tr class="{{ 'best' if b.best else '' }}"><td><strong>{{ b.label }}</strong></td>
<td class="num">{{ '%.4f'|format(b.floor) }}</td>
<td class="num">{{ '%.4f'|format(b.st) }}</td><td class="num">{{ '%.2f'|format(b.st_r) }}&times;</td>
<td class="num">{{ '%.4f'|format(b.ch) }}</td><td class="num">{{ '%.2f'|format(b.ch_r) }}&times;</td></tr>
{% endfor %}
</tbody>
</table>
<p class="note">All arms: 32 channels, 2500 Adam steps, lr $0.30\to0.03$, noise seed.
Improvement is monotone in $n$.</p>

<h3>The loss was lying</h3>
<p>Those ratios are all self-reported, so the runs were re-scored with two measurements that
never touch the filterbank: a wideband STFT distance to the source, and an autocorrelation
pitch track. The source clip has a median $F_0$ of {{ src_f0 }}&nbsp;Hz. A time-stretch should
preserve pitch.</p>
<table>
<thead><tr><th>bank</th><th>task</th><th class="num">cochlear loss</th><th class="num">STFT dB err</th><th class="num">median $F_0$</th><th class="num">voiced</th><th>result</th></tr></thead>
<tbody>
{% for r in gt_rows %}
<tr class="{{ 'best' if r.best else '' }}">
<td><strong>{{ r.bank }}</strong></td><td>{{ r.task }}</td>
<td class="num">{{ '%.4f'|format(r.loss) }}</td>
<td class="num">{{ '%.2f'|format(r.spec) }}</td>
<td class="num {% if r.f0_bad %}bad{% endif %}">{{ '%.0f'|format(r.f0) }} Hz</td>
<td class="num">{{ '%.0f'|format(r.voiced) }}%</td>
<td class="play">{% if r.audio %}<audio controls preload="none" src="audio/{{ r.audio }}"></audio>{% endif %}</td>
</tr>
{% endfor %}
</tbody>
</table>
<p>The RLC bank reached a respectable 0.1309 on the stretch while shipping audio pitched
almost three octaves above the source &mdash; its coarse constant-$\zeta$ surface simply
never pinned the harmonics down, and the optimiser happily exploited that. Gammatone $n{=}4$
lands within {{ f0_err }}&nbsp;Hz of the original $F_0$ and improves spectral distance by
{{ spec_gain }}&nbsp;dB. Compression drifts pitch on every bank, and voiced fraction stays well
below the source&rsquo;s {{ src_voiced }}%, so the outputs remain noisier than the input.</p>

<h3>Spectrograms, bank by bank</h3>
<p>Same passage, same scale, stretch on the left half of the row and compress on the
right; each caption gives the window in that clip&rsquo;s own seconds. The harmonic
stacks of the source are the thing to look for.</p>
<div class="specs">
{% for s in specs_gt %}
  <figure class="spec">
    <img src="spectro/{{ s.img }}" width="256" height="512" alt="{{ s.alt }}">
    <figcaption>{{ s.title }}<span class="sub"><br>{{ s.sub }}</span></figcaption>
  </figure>
{% endfor %}
</div>
</main>
<script>
(function () {
  var RE = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;
  function render(root) {
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (!n.nodeValue || n.nodeValue.indexOf("$") < 0) return NodeFilter.FILTER_REJECT;
        var p = n.parentElement;
        if (p && (p.closest("script") || p.closest("code") || p.closest("pre")))
          return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    var nodes = [], out = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (node) {
      var text = node.nodeValue, frag = document.createDocumentFragment(), last = 0, m;
      RE.lastIndex = 0;
      while ((m = RE.exec(text))) {
        if (m.index > last) frag.appendChild(document.createTextNode(text.slice(last, m.index)));
        var span = document.createElement("span");
        try {
          katex.render(m[1] !== undefined ? m[1] : m[2], span, {
            displayMode: m[1] !== undefined, throwOnError: false
          });
          frag.appendChild(span);
        } catch (err) {
          frag.appendChild(document.createTextNode(m[0]));
          console.error("KaTeX failed on", m[0], err);
        }
        last = m.index + m[0].length;
      }
      if (last < text.length) frag.appendChild(document.createTextNode(text.slice(last)));
      if (last) node.parentNode.replaceChild(frag, node);
      else out.push(text);
    });
  }
  window.addEventListener("DOMContentLoaded", function () {
    if (!window.katex) { console.error("katex.min.js did not load"); return; }
    render(document.querySelector("main"));
  });
})();
</script>
</body>
</html>
""")


def main() -> None:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    runs = find_runs()
    print(f"parsed {len(runs)} runs with audio")

    src_x, src_rate = load_resampled("testaudio.wav", 8000)
    write_wav(os.path.join(AUDIO_DIR, "source_8k.wav"), src_x, src_rate)

    # ---- main results table ----
    specs = [
        ("e5_identity_noise", "Identity round-trip", "alpha=1: target is the signal's own response", True),
        ("e5_stretch_wsola", "Stretch 1.5x", "seeded from WSOLA", True),
        ("e5_stretch_noise", "Stretch 1.5x", "seeded from noise", False),
        ("e5_comp_wsola", "Compress 0.667x", "seeded from WSOLA", True),
        ("e5_comp_noise", "Compress 0.667x", "seeded from noise", False),
        ("e5_stretch_c64", "Stretch 1.5x", "64 channels", False),
    ]
    rows = []
    for slug, title, note, best in specs:
        r = runs.get(slug)
        if not r:
            continue
        rows.append({
            "title": title, "note": note, "best": best,
            "alpha": r["alpha"], "C": r["C"], "zeta": r["zeta"],
            "iters": r["iters"], "lr": r["lr"], "lrmin": r["lrmin"],
            "loss_init": r["loss_init"], "loss_final": r["loss_final"],
            "init": (audio_button(slug + "_init", "seed") or {}).get("file"),
            "opt": (audio_button(slug + "_opt", "result") or {}).get("file"),
            "ref": "source_8k.wav" if slug.startswith("e5_identity") else None,
        })

    # ---- convergence chart from stored histories ----
    palette = {
        "e4_C": ("0.30 to 0.05 (annealed)", "#245bd8"),
        "e4_A": ("0.30 constant", "#d85624"),
        "e4_D": ("0.30 constant, 3x steps", "#8a8f98"),
        "e4_B": ("0.60 constant", "#b024a8"),
    }
    series = []
    for slug, (label, color) in palette.items():
        p = os.path.join(OUT, f"{slug}_hist.npy")
        if os.path.exists(p):
            series.append((label, color, np.load(p)))
    e4_chart = curve_svg(series) if series else '<p class="note">chart data unavailable</p>'

    conv = [
        ("e4_C", "lr 0.30 &rarr; 0.05 cosine, 4000 steps", True),
        ("e3C", "lr 0.15 &rarr; 0.01 cosine, 4000 steps", False),
        ("e3A", "lr 0.05 constant, 4000 steps", False),
        ("e4_A", "lr 0.30 constant, 4000 steps", False),
        ("e4_D", "lr 0.30 constant, 12000 steps", False),
        ("e3B", "lr 0.05 &rarr; 0 cosine, 4000 steps", False),
        ("e4_B", "lr 0.60 constant, 4000 steps", False),
        ("e4_E", "lr 0.60 constant, 12000 steps", False),
    ]
    conv_rows = []
    for slug, label, best in conv:
        log = os.path.join(OUT, slug + ".log")
        parsed = parse_log(log)
        if parsed:
            conv_rows.append({"label": label, "iters": parsed["iters"],
                              "loss": parsed["loss_final"], "best": best})

    # ---- gammatone comparison ----
    labels = [("rlc", "RLC, $\\zeta=0.15$", "RLC"), ("g2", "gammatone $n=2$", "n=2"),
              ("g3", "gammatone $n=3$", "n=3"), ("g4", "gammatone $n=4$", "n=4")]
    banks = []
    for tag, label, _short in labels:
        fid, fs, fc = runs.get(f"{tag}_id"), runs.get(f"{tag}_st"), runs.get(f"{tag}_ch")
        if not (fid and fs and fc):
            continue
        banks.append({
            "label": label,
            "floor": fid["loss_final"],
            "st": fs["loss_final"], "st_r": fs["loss_final"] / fid["loss_final"],
            "ch": fc["loss_final"], "ch_r": fc["loss_final"] / fid["loss_final"],
            "best": tag == "g4",
        })

    ref, ref_rate = read_wav(os.path.join(AUDIO_DIR, "source_8k.wav"))
    ref = ref / (float(np.sqrt(np.mean(ref * ref))) or 1.0)
    src_arr = f0_contour(ref, ref_rate)
    src_f0 = float(np.nanmedian(src_arr))
    src_voiced = float(np.mean(~np.isnan(src_arr)) * 100.0)

    with_audio = {"rlc_st", "g4_st", "rlc_ch", "g4_ch"}
    task_name = {"st": "stretch 1.5&times;", "ch": "compress 0.667&times;"}
    gt_rows: list[dict] = []
    metrics: dict[str, dict] = {}
    for tag, _label, short in labels:
        for task in ("st", "ch"):
            r = runs.get(f"{tag}_{task}")
            if not r:
                continue
            key = f"{tag}_{task}"
            met = audio_metrics(os.path.join(OUT, key + "_opt.wav"), ref)
            metrics[key] = met
            clip = None
            if key in with_audio:
                btn = audio_button(key + "_opt", "result")
                clip = btn["file"] if btn else None
            gt_rows.append({
                "bank": short, "task": task_name[task], "loss": r["loss_final"],
                "spec": met["spec"], "f0": met["f0"], "voiced": met["voiced"],
                "f0_bad": abs(met["f0"] - src_f0) > 40.0, "audio": clip,
                "best": tag == "g4",
            })

    f0_err = abs(metrics.get("g4_st", {}).get("f0", src_f0) - src_f0)
    spec_gain = metrics.get("rlc_st", {}).get("spec", 0.0) - metrics.get("g4_st", {}).get("spec", 0.0)

    # ---- spectrograms ----
    os.makedirs(SPEC_DIR, exist_ok=True)
    raw, raw_rate = read_wav("testaudio.wav")

    spec_note = (f"{SPEC_FMIN:.0f}\u2013{SPEC_FMAX:.0f} Hz linear, "
                 f"{SPEC_NFFT}-pt Hann, {SPEC_OVERLAP}% overlap")

    def win_label(alpha: float) -> str:
        return f"{SPEC_T0 * alpha:.2f}\u2013{SPEC_T1 * alpha:.2f} s"

    # (source path, png name, caption, sub-caption, clip time-scale factor)
    jobs: list[tuple[str, str, str, str, float]] = []

    def add_job(path: str, name: str, title: str, sub: str, alpha: float) -> None:
        if os.path.exists(path):
            jobs.append((path, name, title, sub, alpha))

    add_job("testaudio.wav", "source.png", "Source", spec_note, 1.0)
    for slug, title in [("e5_identity_noise", "Identity round-trip"),
                        ("e5_stretch_wsola", "Stretch 1.5\u00d7"),
                        ("e5_comp_wsola", "Compress 0.667\u00d7")]:
        run = runs.get(slug) or {}
        alpha = float(run.get("alpha", 1.0))
        loss = run.get("loss_final")
        for kind, lab in [("init", "seed"), ("opt", "result")]:
            add_job(os.path.join(OUT, f"{slug}_{kind}.wav"), f"{slug}_{kind}.png",
                    f"{title} \u2013 {lab}",
                    f"loss {loss:.4f}" if loss else win_label(alpha), alpha)
    for tag, short in [("rlc", "RLC"), ("g2", "n=2"), ("g3", "n=3"), ("g4", "n=4")]:
        for task, lab in [("st", "stretch"), ("ch", "compress")]:
            run = runs.get(f"{tag}_{task}") or {}
            alpha = float(run.get("alpha", 1.0))
            gm = metrics.get(f"{tag}_{task}")
            if gm is not None:
                add_job(os.path.join(OUT, f"{tag}_{task}_opt.wav"), f"{tag}_{task}_opt.png",
                        f"{short} \u2013 {lab}",
                        f"F0 {gm['f0']:.0f} Hz, {gm['spec']:.1f} dB err", alpha)

    vmin, vmax = db_scale([(p, a) for p, _n, _t, _s, a in jobs])
    print(f"spectrograms: {len(jobs)} figures on a {vmin:.0f}..{vmax:.0f} dB scale")

    specs_rlc: list[dict] = []
    specs_gt: list[dict] = []
    spec_ref: dict = {}
    for i, (p, name, title, sub, alpha) in enumerate(jobs):
        make_spectrogram(p, name, vmin, vmax, alpha)
        cap = f"{win_label(alpha)} \u00b7 {sub}" if sub and name != "source.png" else sub
        entry = {"img": name, "title": title, "sub": cap, "alt": f"{title} {sub}"}
        if i == 0:
            spec_ref = dict(entry, t0=f"{SPEC_T0:.2f}", t1=f"{SPEC_T1:.2f}",
                            note=spec_note, canon=f"{SPEC_CANON[0]}\u2013{SPEC_CANON[1]}",
                            dur=round(raw.size / raw_rate, 2), src_rate=raw_rate,
                            fmin=f"{SPEC_FMIN:.0f}", fmax=f"{SPEC_FMAX:.0f}",
                            win_ms=round((SPEC_T1 - SPEC_T0) * 1000))
        elif name.startswith("e5_"):
            specs_rlc.append(entry)
        else:
            specs_gt.append(entry)

    html = TEMPLATE.render(rows=rows, e4_chart=e4_chart, conv=conv_rows,
                           banks=banks, gt_rows=gt_rows, spec_ref=spec_ref,
                           specs_rlc=specs_rlc, specs_gt=specs_gt,
                           src_f0=round(src_f0),
                           src_voiced=round(src_voiced), f0_err=round(f0_err),
                           spec_gain=round(spec_gain, 1))
    path = os.path.join(REPORT, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {path} ({len(html)/1024:.1f} KB)")
    print(f"audio files: {len(os.listdir(AUDIO_DIR))}")


if __name__ == "__main__":
    main()
