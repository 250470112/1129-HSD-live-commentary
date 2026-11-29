"""音频：人声拼接、配乐截段与电平、音效合成、混音与响度归一。"""
from __future__ import annotations

import os

import numpy as np

from .util import SR, EngineError, decode_audio, read_wav, run, write_wav


# ------------------------------------------------------------------ 人声
def build_voice(src_wav: str, keep, sr: int = SR, fade: float = 0.005):
    """按保留段切人声并首尾相接。每段 5ms 淡入淡出：硬切不爆音，且不改时长。"""
    rsr, src = read_wav(src_wav)
    if rsr != sr:
        raise EngineError(f"人声轨采样率 {rsr} != {sr}")
    ramp = np.linspace(0.0, 1.0, max(1, int(fade * sr)), dtype=np.float32)
    chunks, starts, t = [], [], 0.0
    for a, b in keep:
        seg = src[int(round(a * sr)): int(round(b * sr))].copy()
        if seg.ndim == 1:
            seg = np.repeat(seg[:, None], 2, axis=1)
        if len(seg) > 2 * len(ramp):
            seg[:len(ramp)] *= ramp[:, None]
            seg[-len(ramp):] *= ramp[::-1, None]
        starts.append(t)
        chunks.append(seg)
        t += len(seg) / sr
    if not chunks:
        raise EngineError("没有可用的保留段。")
    return np.concatenate(chunks, axis=0), starts


# ------------------------------------------------------------------ 配乐
def prep_bgm(path: str, duration: float, start: float | None = None,
             fade_in=1.2, fade_out=2.6, work_dir=".") -> dict:
    """把用户给的曲子截成与成片等长：自动挑段落（跳过长前奏，高潮落在约 2/3 处）。"""
    tmp = os.path.join(work_dir, "_bgm_full.wav")
    decode_audio(path, tmp, sr=SR, channels=2)
    sr, x = read_wav(tmp)
    mono = x.mean(axis=1) if x.ndim > 1 else x
    total = len(mono) / sr
    if total < 3.0:
        raise EngineError(f"配乐太短（{total:.1f}s），至少要 3 秒。")

    hop = int(0.5 * sr)
    n = max(1, len(mono) // hop)
    rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    prof = 20 * np.log10(rms + 1e-9)

    picked = None
    if start is None and total > duration + 2.0:
        k = min(24, max(3, n // 4))
        pad = np.concatenate([np.full(k // 2, prof[0]), prof, np.full(k // 2, prof[-1])])
        sm = np.convolve(pad, np.ones(k) / k, mode="valid")[:n].copy()
        edge = min(k, n // 3)
        sm[:edge] = -999
        sm[-edge:] = -999
        if np.max(sm) <= -998:                      # 全程平坦：直接从头
            picked = 0.0
        else:
            start = float(np.argmax(sm)) * 0.5 - 0.55 * duration
            start = max(0.0, min(max(0.0, total - duration - 2.0), start))
            picked = round(start, 2)
            # 起点落在很弱的段落（前奏/尾奏）就往后挪，别让片子开头没音乐
            med = float(np.median(prof))
            guard = 0
            while picked < total - duration - 2.0 and prof[min(n - 1, int(picked / 0.5))] < med - 6 and guard < 40:
                picked += 1.0
                guard += 1
    elif start is not None:
        picked = max(0.0, min(max(0.0, total - duration - 0.5), float(start)))
    else:
        picked = 0.0

    s0 = int(round(picked * sr))
    need = int(round((duration + 0.25) * sr))
    seg = mono[s0: s0 + need]
    if x.ndim > 1:
        seg2 = np.stack([x[s0: s0 + need, 0], x[s0: s0 + need, 1]], axis=1)
    else:
        seg2 = np.repeat(seg[:, None], 2, axis=1)

    if len(seg2) < need:                            # 曲子不够长：补静音而不是重复（避免音乐突然回跳）
        pad = np.zeros((need - len(seg2), 2), dtype=np.float32)
        seg2 = np.concatenate([seg2, pad], axis=0)

    seg2 = seg2[:need].astype(np.float32).copy()
    fi, fo = int(fade_in * sr), int(fade_out * sr)
    if fi > 0:
        seg2[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)[:, None] ** 1.2
    if fo > 0 and fo < len(seg2):
        seg2[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)[:, None] ** 1.2

    return {"audio": seg2, "start": picked, "sourceDuration": round(total, 2),
            "duration": round(len(seg2) / sr, 2)}


# ------------------------------------------------------------------ 音效
def _biquad_bp(freq, q, sr=SR):
    w = 2 * np.pi * freq / sr
    alpha = np.sin(w) / (2 * q)
    b0, b1, b2 = alpha, 0.0, -alpha
    a0, a1, a2 = 1 + alpha, -2 * np.cos(w), 1 - alpha
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _filter_blocks(x, freqs, q=1.0, sr=SR, block=64):
    """时变带通：每 block 个样本换一次中心频率。"""
    y = np.zeros_like(x)
    z1 = z2 = 0.0
    for i in range(0, len(x), block):
        f = float(freqs[min(len(freqs) - 1, i // block)])
        b0, b1, b2, a1, a2 = _biquad_bp(f, q, sr)
        seg = x[i:i + block]
        out = np.empty_like(seg)
        for k, xv in enumerate(seg):
            yv = b0 * xv + z1
            z1 = b1 * xv - a1 * yv + z2
            z2 = b2 * xv - a2 * yv
            out[k] = yv
        y[i:i + block] = out
    return y


def synth_whoosh(dur=0.62, sr=SR) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n).astype(np.float32)
    freqs = 300.0 * (4200.0 / 300.0) ** (t / dur)
    band = _filter_blocks(noise, freqs, q=1.0, sr=sr)
    band = band / (np.abs(band).max() + 1e-9)
    env = (t / dur) ** 2.2
    env[-int(0.06 * sr):] *= np.linspace(1, 0, int(0.06 * sr))
    hiss = rng.standard_normal(n).astype(np.float32)
    hiss = np.diff(hiss, prepend=0.0) * 0.05 * (t / dur) ** 3
    out = band * env + hiss
    out = out / (np.abs(out).max() + 1e-9)
    return np.repeat(out[:, None], 2, axis=1).astype(np.float32)


def synth_impact(dur=0.70, sr=SR) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 150.0 * (46.0 / 150.0) ** np.minimum(1.0, t / 0.22)
    phase = 2 * np.pi * np.cumsum(f) / sr
    boom = np.sin(phase) * np.exp(-t * 6.0)
    rng = np.random.default_rng(11)
    burst = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 45.0)
    burst = _filter_blocks(burst, np.full(n // 64 + 1, 900.0), q=0.7, sr=sr)
    click = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 900.0) * 0.35
    body = (np.sin(2 * np.pi * 1174 * t) * 0.20 + np.sin(2 * np.pi * 1760 * t) * 0.12) * np.exp(-t * 9.0)
    out = boom * 1.0 + burst * 0.55 + click + body
    out = np.tanh(out * 1.8)
    out = out / (np.abs(out).max() + 1e-9)
    return np.repeat(out[:, None], 2, axis=1).astype(np.float32)


def sfx_layer(length: int, events, whoosh_level=0.22, impact_level=0.32):
    layer = np.zeros((length, 2), dtype=np.float32)
    if not events:
        return layer
    who = synth_whoosh() * whoosh_level
    imp = synth_impact() * impact_level
    for e in events:
        if not e.get("hero"):
            continue
        for clip, at in ((who, e["start"] - 0.34), (imp, e["start"] - 0.02)):
            i0 = int(round(at * SR))
            if i0 < 0:
                clip, i0 = clip[-i0:], 0
            i1 = min(length, i0 + len(clip))
            if i1 > i0:
                layer[i0:i1] += clip[: i1 - i0]
    return layer


# ------------------------------------------------------------------ 混音
def _envelope(mono, sr=SR, thr_db=-42.0, att=0.08, rel=0.35):
    win = int(0.05 * sr)
    m = max(1, len(mono) // win)
    rms = np.sqrt((mono[: m * win].reshape(m, win) ** 2).mean(axis=1) + 1e-12)
    speech = (20 * np.log10(rms + 1e-9) > thr_db).astype(np.float32)
    env = np.zeros_like(speech)
    a_att, a_rel = att * sr / win, rel * sr / win
    cur = 0.0
    for i, s in enumerate(speech):
        target = 1.0 if s > 0.5 else 0.0
        cur += (target - cur) * (1.0 / (a_att if target > cur else a_rel))
        env[i] = cur
    full = np.repeat(env, win)
    if len(full) < len(mono):
        full = np.concatenate([full, np.full(len(mono) - len(full), full[-1] if len(full) else 0.0)])
    return full[: len(mono)].astype(np.float32)


def build_mix(voice, bgm_audio, events=None, level_db=-27.0, duck_db=6.0,
              voice_db=-18.0, limit=None):
    """人声归一 → 配乐按「100ms RMS 中位数」定标 → 说话时压低 duck_db → 加音效。"""
    n, ch = voice.shape
    if ch == 1:
        voice = np.repeat(voice, 2, axis=1)
    bgm = bgm_audio
    if len(bgm) < n:
        bgm = np.concatenate([bgm, np.zeros((n - len(bgm), 2), dtype=np.float32)])
    bgm = bgm[:n].astype(np.float32)

    mono = voice.mean(axis=1)
    v_rms = float(np.sqrt((mono ** 2).mean()))
    voice_out = voice * (10 ** ((voice_db - 20 * np.log10(v_rms + 1e-9)) / 20))

    bm = bgm.mean(axis=1)
    win2 = int(0.10 * SR)
    m2 = max(1, len(bm) // win2)
    lvl = np.sqrt((bm[: m2 * win2].reshape(m2, win2) ** 2).mean(axis=1) + 1e-12)
    med = 20 * np.log10(float(np.median(lvl)) + 1e-9)
    bgm_out = bgm * (10 ** ((level_db - med) / 20))

    env = _envelope(mono)
    bgm_out = bgm_out * (10 ** ((-abs(duck_db) * env) / 20.0))[:, None]

    mix = voice_out + bgm_out + sfx_layer(n, events)
    if limit is not None:
        mix = mix[: int(limit * SR)]
    peak = float(np.abs(mix).max())
    if peak > 0.98:
        mix = mix / peak * 0.98
    return mix, {"voiceDb": round(20 * np.log10(v_rms + 1e-9), 2),
                 "bgmMedianDb": round(med, 2), "bgmTargetDb": level_db}


def loudnorm(in_wav: str, out_wav: str, target=-14.0, tp=-1.5, lra=11.0) -> str:
    run(["ffmpeg", "-v", "error", "-i", in_wav, "-af",
         f"loudnorm=I={target}:TP={tp}:LRA={lra}", "-ar", str(SR), "-y", out_wav])
    return out_wav
