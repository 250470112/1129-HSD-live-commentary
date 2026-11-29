"""视频：转正/缩放母版、按保留段裁切拼接、烧字幕、质检数值。"""
from __future__ import annotations

import json
import os
import re

from .util import EngineError, probe_media, run


CANVAS = {"width": 1080, "height": 1920, "fps": 25}


def decide_rotation(info: dict, canvas=None, mode="auto") -> dict:
    """返回 {"filter": "transpose=1"|..., "why": ..., "guessed": bool}。

    ffmpeg 默认会按 displaymatrix 自动转正，所以「有旋转元数据」时我们自己不再转，
    否则会转两遍。真正需要手动转的是「手机/微信导出的、画面躺倒但没有元数据」这种文件。
    """
    canvas = canvas or CANVAS
    v = info.get("video") or {}
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    rot = int(v.get("rotation") or 0)

    if mode in ("cw", "ccw", "180", "none"):
        table = {"cw": "transpose=1", "ccw": "transpose=2", "180": "hflip,vflip", "none": ""}
        return {"filter": table[mode], "why": f"用户/项目指定 rotate={mode}", "guessed": False}

    if rot:
        return {"filter": "", "why": f"元数据已含旋转 {rot}°，ffmpeg 会自动转正（不再叠加）", "guessed": False}

    src_land, dst_land = w >= h, canvas["width"] >= canvas["height"]
    if src_land and not dst_land:
        return {"filter": "transpose=1", "why": f"源 {w}x{h} 横躺且无旋转元数据、目标竖屏 → 顺时针转正（猜的，请抽查一帧）",
                "guessed": True}
    if (not src_land) and dst_land:
        return {"filter": "transpose=1", "why": f"源 {w}x{h} 竖躺且无旋转元数据、目标横屏 → 顺时针转正（猜的，请抽查一帧）",
                "guessed": True}
    return {"filter": "", "why": "方向与目标一致，不旋转", "guessed": False}


def build_master(src: str, out: str, canvas=None, rotate="auto", crf=16):
    canvas = dict(CANVAS, **(canvas or {}))
    info = probe_media(src)
    if not info.get("video"):
        raise EngineError(f"源文件没有视频轨: {src}")
    dec = decide_rotation(info, canvas, rotate)
    w, h, fps = int(canvas["width"]), int(canvas["height"]), float(canvas["fps"])

    chain = []
    if dec["filter"]:
        chain.append(dec["filter"])
    chain += [
        f"scale={w}:{h}:force_original_aspect_ratio=increase",
        f"crop={w}:{h}",
        "setsar=1",
        f"fps={fps:g}",
    ]
    cmd = ["ffmpeg", "-v", "error"]
    if dec["filter"]:
        cmd.append("-noautorotate")
    cmd += ["-i", src, "-vf", ",".join(chain), "-an",
            "-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p", "-y", out]
    run(cmd)
    return {"master": os.path.abspath(out), "rotation": dec, "canvas": {"width": w, "height": h, "fps": fps}}


def build_body(master: str, keep, out: str, fps=25, work_dir="."):
    """按保留段裁切母版并拼接（一次编码，不重采样时间）。"""
    if not keep:
        raise EngineError("没有保留段，无法生成画面。")
    parts, labels = [], []
    for i, (a, b) in enumerate(keep):
        parts.append(f"[0:v]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    graph = ";".join(parts) + f";{''.join(labels)}concat=n={len(keep)}:v=1:a=0[v]"
    fp = os.path.join(work_dir, "_body.filter")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(graph)
    run(["ffmpeg", "-v", "error", "-i", master, "-/filter_complex", fp, "-map", "[v]",
         "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
         "-r", str(fps), "-an", "-y", out])
    return out


def burn(body: str, audio: str, ass: str, out: str, audio_bitrate="192k"):
    """烧字幕。注意：必须 cwd 到文件目录再用相对文件名，Windows 盘符冒号会被 filtergraph 当参数分隔。"""
    work = os.path.dirname(os.path.abspath(body)) or "."
    run(["ffmpeg", "-v", "error",
         "-i", os.path.basename(body), "-i", os.path.basename(audio),
         "-vf", f"ass={os.path.basename(ass)}",
         "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000",
         "-shortest", "-movflags", "+faststart", "-y", os.path.abspath(out)], cwd=work)
    return out


def thumbnail(video: str, out: str, at: float = 1.0, width=540):
    run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", video, "-frames:v", "1",
         "-vf", f"scale={width}:-2", "-y", out])
    return out


def qa(video: str) -> dict:
    """时长 / 响度 / 真峰 / 黑场 / 冻结帧。"""
    out = run(["ffmpeg", "-hide_banner", "-i", video, "-af", "ebur128=peak=true", "-f", "null", "-"])
    text = out
    lufs = peak = lra = None
    m = re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", text)
    if m:
        lufs = float(m[-1])
    m = re.findall(r"LRA:\s*(-?\d+\.\d+)\s*LU", text)
    if m:
        lra = float(m[-1])
    m = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", text)
    if m:
        peak = float(m[-1])

    info = probe_media(video)
    dur = info["duration"]

    black = run(["ffmpeg", "-hide_banner", "-i", video, "-vf", "blackdetect=d=0.2:pic_th=0.98",
                 "-an", "-f", "null", "-"])
    black_secs = [round(float(x), 2) for x in re.findall(r"black_duration:(\d+\.?\d*)", black)]

    flags = []
    if lufs is not None and lufs < -18:
        flags.append(f"整体响度偏低({lufs} LUFS)")
    if peak is not None and peak > -0.5:
        flags.append(f"真峰接近 0dB({peak} dBFS)，有削波风险")
    if black_secs:
        flags.append(f"检测到黑场 {black_secs[:3]}")

    return {
        "duration": round(dur, 3),
        "lufs": lufs,
        "truePeak": peak,
        "lra": lra,
        "black": black_secs,
        "video": info.get("video"),
        "audio": info.get("audio"),
        "flags": flags,
    }
