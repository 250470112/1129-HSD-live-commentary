"""共用工具：进程调用、ffprobe、wav 读写、JSON、错误。

只依赖标准库 + numpy；所有对外输出都用 `emit()` 打成一行一个 JSON，
便于 Host 插件（lib/index.js）逐行解析。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

SR = 48000


class EngineError(RuntimeError):
    """可预期的失败：CLI 会把它打成 {"ok": false, "error": ...} 并退出码 2。"""


def emit(obj) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(msg) -> None:
    sys.stderr.write(str(msg).rstrip() + "\n")
    sys.stderr.flush()


def which(name: str) -> str | None:
    return shutil.which(name)


def run(cmd, cwd=None, timeout=None) -> str:
    p = subprocess.run(
        [str(c) for c in cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
        timeout=timeout,
    )
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "")[-2000:]
        raise EngineError(f"命令失败({p.returncode}): {cmd[0]} ...\n{tail}")
    # ffmpeg 的诊断信息（含 ebur128 响度报告）都走 stderr，两边都要
    return (p.stdout or "") + (p.stderr or "")


# ------------------------------------------------------------------ probe
def ffprobe(path: str) -> dict:
    if not os.path.exists(path):
        raise EngineError(f"文件不存在: {path}")
    out = run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    a, b = out.find("{"), out.rfind("}")
    if a < 0 or b <= a:
        raise EngineError(f"ffprobe 没有返回 JSON: {out[:400]}")
    return json.loads(out[a:b + 1])


def probe_media(path: str) -> dict:
    """视频/音频元信息 + 旋转判定所需的一切。"""
    info = ffprobe(path)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration") or (v or {}).get("duration") or 0.0)

    rotation = 0
    if v:
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rotation = int(round(float(sd["rotation"])))
            elif "displaymatrix" in sd:
                rotation = int(round(float(sd.get("rotation", 0))))
        if not rotation and v.get("tags", {}).get("rotate"):
            rotation = int(v["tags"]["rotate"])

    fps = 0.0
    if v:
        num, _, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").partition("/")
        try:
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        except ValueError:
            fps = 0.0

    return {
        "path": os.path.abspath(path),
        "duration": round(dur, 3),
        "size": int(info.get("format", {}).get("size") or os.path.getsize(path)),
        "video": None if not v else {
            "codec": v.get("codec_name"),
            "width": int(v.get("width") or 0),
            "height": int(v.get("height") or 0),
            "fps": round(fps, 3),
            "pix_fmt": v.get("pix_fmt"),
            "rotation": rotation,
        },
        "audio": None if not a else {
            "codec": a.get("codec_name"),
            "sample_rate": int(a.get("sample_rate") or 0),
            "channels": int(a.get("channels") or 0),
        },
    }


# ------------------------------------------------------------------ wav
def read_wav(path: str):
    with wave.open(path, "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise EngineError(f"只支持 16bit PCM 中间文件，收到 {sw * 8}bit: {path}")
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch)
    return sr, a


def write_wav(path: str, sr: int, data) -> None:
    if data.ndim == 1:
        data = data[:, None]
    pcm = np.clip(data, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def decode_audio(src: str, out_wav: str, sr: int = SR, channels: int = 2) -> str:
    run(["ffmpeg", "-v", "error", "-i", src, "-vn", "-ac", str(channels), "-ar", str(sr), "-y", out_wav])
    return out_wav


def db(x: float) -> float:
    return 20.0 * np.log10(max(float(x), 1e-12))


# ------------------------------------------------------------------ json
def read_json(path: str):
    """读 JSON；文件不存在返回 None（配置文件缺失是正常状态）。"""
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def starts_from_keep(keep) -> list:
    """每个保留段在成片里的起点（秒）。"""
    starts, t = [], 0.0
    for a, b in keep:
        starts.append(round(t, 4))
        t += float(b) - float(a)
    return starts
