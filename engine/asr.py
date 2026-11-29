"""语音转写（可选依赖 sherpa-onnx + SenseVoice 模型）。

输出字符级时间戳：`{"chars": [{"t": "字", "t0": 1.23, "t1": 1.41}, ...], "text": "..."}`
本模块只做「说话内容 + 每个字的起止时间」，不做判断——判断在 plan.py。

模型目录查找顺序：
  1. 环境变量 HSD_LC_ASR_MODEL
  2. 配置 ~/.dsh/hsd-live-commentary/config.json 的 asrModelDir
  3. 常见安装位置（见 DEFAULT_MODELS）
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from .util import SR, EngineError, decode_audio, read_wav, run

ASR_SR = 16000
DEFAULT_MODELS = [
    os.path.expandvars(r"%LOCALAPPDATA%\dsh-live-commentary\models\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
    os.path.expanduser("~/.dsh/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
    os.path.expandvars(r"E:\Tools\shortvideo-export-home\models\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
]

_REC = {"key": None, "rec": None}


def find_model(explicit: str | None = None) -> str | None:
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("HSD_LC_ASR_MODEL"):
        cands.append(os.environ["HSD_LC_ASR_MODEL"])
    cands.extend(DEFAULT_MODELS)
    for path in cands:
        if path and os.path.isdir(path) and (
            os.path.exists(os.path.join(path, "model.int8.onnx"))
            or os.path.exists(os.path.join(path, "model.onnx"))
        ):
            return os.path.abspath(path)
    return None


def sherpa_available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except Exception:
        return False


def recognizer(model_dir: str, threads: int = 4):
    key = (model_dir, threads)
    if _REC["key"] == key and _REC["rec"] is not None:
        return _REC["rec"]
    try:
        import sherpa_onnx
    except Exception as exc:  # pragma: no cover - 环境问题
        raise EngineError(
            "缺少 sherpa-onnx。请在有 numpy 的 python 里安装：pip install sherpa-onnx"
        ) from exc
    model = os.path.join(model_dir, "model.int8.onnx")
    if not os.path.exists(model):
        model = os.path.join(model_dir, "model.onnx")
    tokens = os.path.join(model_dir, "tokens.txt")
    if not os.path.exists(tokens):
        raise EngineError(f"模型目录缺少 tokens.txt: {model_dir}")
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=model, tokens=tokens, num_threads=threads, use_itn=True, debug=False,
    )
    _REC.update(key=key, rec=rec)
    return rec


def vad_regions(sr: int, data: np.ndarray, min_speech=0.12, min_gap=0.65, pad=0.12):
    """能量 VAD → [(start, end)] 秒。"""
    hop, win = int(sr * 0.01), int(sr * 0.025)
    if len(data) < win:
        return [(0.0, len(data) / sr)]
    frames = 1 + (len(data) - win) // hop
    rms = np.empty(frames, dtype=np.float32)
    for i in range(frames):
        seg = data[i * hop: i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
    noise = float(np.percentile(rms, 20))
    mask = rms > max(noise * 3.2, 0.0035)

    gap = int(min_gap / 0.01)
    i = 0
    while i < frames:
        if not mask[i]:
            j = i
            while j < frames and not mask[j]:
                j += 1
            if i > 0 and j < frames and (j - i) < gap:
                mask[i:j] = True
            i = j
        else:
            i += 1

    out, i, min_len = [], 0, int(min_speech / 0.01)
    while i < frames:
        if mask[i]:
            j = i
            while j < frames and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((max(0.0, i * 0.01 - pad), min(len(data) / sr, j * 0.01 + pad)))
            i = j
        else:
            i += 1
    if not out:
        return [(0.0, len(data) / sr)]
    merged = [list(out[0])]
    for s, e in out[1:]:
        if s - merged[-1][1] < 0.05:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def _decode(rec, sr: int, chunk: np.ndarray):
    stream = rec.create_stream()
    stream.accept_waveform(sr, chunk)
    rec.decode_stream(stream)
    return stream.result


def _refine_ends(sr: int, data: np.ndarray, words):
    """把每个字的结束时间收回到「真的还有声音」的位置，句间空白才看得出来。"""
    win = max(1, int(sr * 0.01))
    for i, w in enumerate(words):
        limit = words[i + 1]["t0"] if i + 1 < len(words) else w["t1"]
        limit = min(limit, w["t1"])
        s = int(w["t0"] * sr)
        e = int(min(limit, w["t1"]) * sr)
        if e - s < win:
            continue
        seg = data[s:e]
        n = len(seg) // win
        if n <= 0:
            continue
        frames = seg[: n * win].reshape(n, win)
        rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
        thr = max(rms.max() * 0.12, 0.004)
        last = -1
        for k in range(n):
            if rms[k] > thr:
                last = k
        if last >= 0:
            w["t1"] = round(s / sr + (last + 1) * win / sr, 3)


def transcribe(media_path: str, wav48k: str | None = None, model_dir: str | None = None,
               threads: int = 4, progress=None) -> dict:
    """转写整段媒体 → 字符级时间戳。wav48k 可传入已解码的 48k 立体声 wav。"""
    model = find_model(model_dir)
    if not model:
        raise EngineError(
            "没找到 SenseVoice 模型目录。设置环境变量 HSD_LC_ASR_MODEL 指向\n"
            "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17（含 model.int8.onnx 与 tokens.txt）。"
        )
    tmp16 = wav48k or media_path
    if not wav48k:
        tmp16 = os.path.join(os.path.dirname(os.path.abspath(media_path)), "_lc_16k.wav")
        decode_audio(media_path, tmp16, sr=ASR_SR, channels=1)
    elif wav48k:
        tmp16 = wav48k + ".16k.wav"
        decode_audio(wav48k, tmp16, sr=ASR_SR, channels=1)

    sr, data = read_wav(tmp16)
    if data.ndim > 1:
        data = data.mean(axis=1)
    rec = recognizer(model, threads)
    regions = vad_regions(sr, data)

    # 长段再切成 ≤20s 的小块：SenseVoice 在长块里给的时间戳会漂，
    # 切短以后字与字之间的停顿才看得出来，断句/删停顿才准。
    chunks = []
    for s, e in regions:
        span = e - s
        n = max(1, int(np.ceil(span / 20.0)))
        step = span / n
        for k in range(n):
            chunks.append((s + k * step, s + (k + 1) * step))

    words, texts = [], []
    for idx, (s, e) in enumerate(chunks):
        chunk = data[int(s * sr): int(e * sr)]
        if len(chunk) < int(0.08 * sr):
            continue
        res = _decode(rec, sr, chunk)
        text = (res.text or "").strip()
        if text:
            texts.append(text)
        tokens = list(getattr(res, "tokens", []) or [])
        stamps = list(getattr(res, "timestamps", []) or [])
        for tok, ts in zip(tokens, stamps):
            tok = tok.strip()
            if not tok:
                continue
            words.append({"t": tok, "t0": round(s + float(ts), 3)})
        if progress:
            progress(idx + 1, len(chunks))

    for i, w in enumerate(words):
        nxt = words[i + 1]["t0"] if i + 1 < len(words) else None
        w["t1"] = round(nxt, 3) if nxt is not None and nxt > w["t0"] else round(w["t0"] + 0.18, 3)
    _refine_ends(sr, data, words)

    chars = []
    for w in words:
        for ch in w["t"]:
            chars.append({"t": ch, "t0": w["t0"], "t1": w["t1"]})

    return {
        "model": model,
        "duration": round(len(data) / sr, 3),
        "regions": regions,
        "words": words,
        "chars": chars,
        "text": "".join(texts),
    }
