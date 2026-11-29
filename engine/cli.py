"""命令行入口：python -m engine.cli <status|probe|analyze|render> [参数]

约定：每次调用都把过程事件写成「一行一个 JSON」输出到 stdout，
最后一行 type=result 是给宿主插件解析的结果对象；失败时最后一行 type=error。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

from . import __version__
from .util import (EngineError, SR, decode_audio, emit, ensure_dir, probe_media, read_json,
                   read_wav, starts_from_keep, write_json, write_wav)
from . import plan as planmod
from . import subs as subsmod
from . import video as videomod
from . import mix as mixmod

HOME = os.path.join(os.path.expanduser("~"), ".dsh", "hsd-live-commentary")
CONFIG = os.path.join(HOME, "config.json")

DEFAULT_PROJECT = {
    "title": "",
    "source": "",
    "canvas": {"width": 1080, "height": 1920, "fps": 25},
    "rotate": "auto",
    "style": dict(subsmod.DEFAULT_STYLE),
    "hero": [],
    "keywords": [],
    "groupKeywords": {},
    "keep": None,
    "groups": None,
    "bgm": {"path": "", "start": None, "levelDb": -27.0, "duckDb": 6.0},
    "output": {"dir": "", "name": "final", "sampleSeconds": 16},
}


# ------------------------------------------------------------------ 工具
def _log(msg, kind="step"):
    emit({"type": kind, "msg": str(msg), "t": round(time.time(), 3)})


def _which(name):
    p = shutil.which(name)
    return p or ""


def _ffmpeg_version():
    try:
        from .util import run
        out = run(["ffmpeg", "-version"])
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""


def _merge_project(raw: dict) -> dict:
    p = json.loads(json.dumps(DEFAULT_PROJECT))
    for k, v in (raw or {}).items():
        if k == "style" and isinstance(v, dict):
            p["style"].update(v)
        elif k == "bgm" and isinstance(v, dict):
            p["bgm"].update(v)
        elif k == "canvas" and isinstance(v, dict):
            p["canvas"].update(v)
        elif k == "output" and isinstance(v, dict):
            p["output"].update(v)
        else:
            p[k] = v
    return p


def load_project(path: str) -> dict:
    if not os.path.isfile(path):
        raise EngineError(f"找不到项目文件: {path}")
    p = _merge_project(read_json(path))
    if not p.get("source"):
        raise EngineError("项目文件缺少 source（源视频绝对路径）")
    p["source"] = os.path.abspath(p["source"])
    if not os.path.isfile(p["source"]):
        raise EngineError(f"源文件不存在: {p['source']}")
    out = p["output"].get("dir") or os.path.join(os.path.dirname(p["source"]), "hsd_out")
    p["output"]["dir"] = os.path.abspath(out)
    ensure_dir(p["output"]["dir"])
    return p


# ------------------------------------------------------------------ status
def cmd_status(_args):
    cfg = read_json(CONFIG) or {}
    from .asr import DEFAULT_MODELS, find_model, sherpa_available
    resolved = find_model(cfg.get("asrModelDir")) or ""
    res = {
        "ok": True,
        "version": __version__,
        "python": sys.version.split()[0],
        "ffmpeg": _which("ffmpeg"),
        "ffprobe": _which("ffprobe"),
        "ffmpegVersion": _ffmpeg_version(),
        "sherpa": sherpa_available(),
        "asrModel": resolved,
        "asrModelCandidates": DEFAULT_MODELS,
        "configPath": CONFIG,
        "config": cfg,
        "homeDir": HOME,
        "numpy": np.__version__,
        "ready": bool(_which("ffmpeg") and resolved and sherpa_available()),
        "hint": "",
    }
    if not res["ready"]:
        miss = []
        if not _which("ffmpeg"):
            miss.append("PATH 里找不到 ffmpeg")
        if not sherpa_available():
            miss.append("当前 Python 没装 sherpa-onnx（pip install sherpa-onnx）")
        if not resolved:
            miss.append("找不到 SenseVoice 模型目录（写进 config.json 的 asrModelDir 或设 HSD_LC_ASR_MODEL）")
        res["hint"] = "缺：" + "；".join(miss)
    return res


# ------------------------------------------------------------------ probe
def cmd_probe(args):
    info = probe_media(args.media)
    dec = videomod.decide_rotation(info, {"width": 1080, "height": 1920}, "auto")
    info["rotationDecision"] = dec
    info["path"] = os.path.abspath(args.media)
    return info


# ------------------------------------------------------------------ analyze
def _decode_source(p, work_dir):
    wav = os.path.join(work_dir, "src48k.wav")
    st = os.stat(p["source"])
    stamp = os.path.join(work_dir, "src48k.stamp")
    old = ""
    if os.path.isfile(stamp):
        with open(stamp, "r", encoding="utf-8") as f:
            old = f.read().strip()
    cur = f"{st.st_size}-{int(st.st_mtime)}"
    if os.path.isfile(wav) and old == cur:
        return wav
    _log("解码源音频 → 48kHz 立体声")
    decode_audio(p["source"], wav, sr=SR, channels=2)
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(cur)
    return wav


def _analyze_core(p, work_dir, use_keep_override=True):
    from .asr import find_model, transcribe
    wav = _decode_source(p, work_dir)
    model = find_model((p.get("asr") or {}).get("modelDir"))
    if not model:
        raise EngineError("找不到语音识别模型：把 SenseVoice 模型目录写进 config.json 的 "
                          "asrModelDir，或设置环境变量 HSD_LC_ASR_MODEL；也可以跳过识别，"
                          "在项目文件里直接手写 keep 与 groups。")
    _log("语音识别中（本地 SenseVoice）")
    tr = transcribe(p["source"], wav48k=wav, model_dir=model)
    _log(f"识别到 {len(tr['chars'])} 个字")

    sents = planmod.sentences(tr["chars"])
    kept, dropped = planmod.dedupe(sents)
    fps = float(p["canvas"]["fps"])

    # 用声音包络切气口（ASR 的时间戳常常首尾相接，看不出停顿）
    sr, data = read_wav(wav)
    mono = data.mean(axis=1) if data.ndim > 1 else data
    win = max(1, int(0.01 * sr))
    n = max(1, len(mono) // win)
    rms = np.sqrt((mono[: n * win].reshape(n, win) ** 2).mean(axis=1) + 1e-12)
    keep = planmod.keep_ranges_energy(rms, win / sr, kept, tr["duration"], fps=fps)
    return {"transcript": tr, "sentences": kept, "dropped": dropped, "keep": keep, "wav": wav}


def cmd_analyze(args):
    p = load_project(args.project)
    work_dir = ensure_dir(os.path.join(p["output"]["dir"], "work"))
    core = _analyze_core(p, work_dir)

    if p.get("keep"):
        keep = [(round(float(a), 3), round(float(b), 3)) for a, b in p["keep"]]
        _log(f"使用项目里手写的 keep（{len(keep)} 段），跳过自动剪辑结果")
    else:
        keep = core["keep"]
    groups = p.get("groups")

    if groups:
        g = [(str(x[0]), float(x[1]), float(x[2]), list(x[3])) for x in groups]
    else:
        g = planmod.suggest_groups(core["sentences"], keep,
                                   max_chars=int((p.get("style") or {}).get("maxChars", 9)))

    starts = starts_from_keep(keep)
    events = subsmod.build_events(
        g, keep, starts, chars=core["transcript"]["chars"], hero=p.get("hero") or [],
        keywords=p.get("keywords") or [], group_keywords=p.get("groupKeywords") or {})
    lines = [ln for x in g for ln in x[3]]
    total = round(sum(b - a for a, b in keep), 3)
    res = {
        "ok": True,
        "duration": core["transcript"]["duration"],
        "keptSeconds": total,
        "savedSeconds": round(core["transcript"]["duration"] - total, 3),
        "segments": len(keep),
        "keep": keep,
        "sentences": [{"t0": round(s["t0"], 2), "t1": round(s["t1"], 2), "text": s["text"]}
                      for s in core["sentences"]],
        "dropped": [{"t0": round(s["t0"], 2), "t1": round(s["t1"], 2), "text": s["text"]}
                    for s in core["dropped"]],
        "text": "".join(s["text"] for s in core["sentences"]),
        "suggestedGroups": [{"id": x[0], "t0": x[1], "t2": x[2], "lines": x[3]} for x in g],
        "suggestedKeywords": planmod.suggest_keywords(lines, p.get("keywords") or []),
        "events": [{"text": e["text"], "start": e["start"], "end": e["end"],
                    "hero": e["hero"], "kw": e["kw"]} for e in events],
        "heroCards": sum(1 for e in events if e["hero"]),
        "analysisPath": os.path.join(work_dir, "analysis.json"),
    }
    write_json(res["analysisPath"], res)
    return res


# ------------------------------------------------------------------ render
def cmd_render(args):
    t_start = time.time()
    p = load_project(args.project)
    out_dir = p["output"]["dir"]
    work_dir = ensure_dir(os.path.join(out_dir, "work"))
    canvas = p["canvas"]
    fps = float(canvas["fps"])
    style = p.get("style") or {}

    # 1) 剪辑计划（手写 keep+groups 优先；缺哪样补哪样）
    transcript = None
    if p.get("keep") and p.get("groups"):
        keep = [(round(float(a), 3), round(float(b), 3)) for a, b in p["keep"]]
        groups = [(str(x[0]), float(x[1]), float(x[2]), list(x[3])) for x in p["groups"]]
    else:
        core = _analyze_core(p, work_dir)
        transcript = core["transcript"]
        keep = ([(round(float(a), 3), round(float(b), 3)) for a, b in p["keep"]]
                if p.get("keep") else core["keep"])
        if p.get("groups"):
            groups = [(str(x[0]), float(x[1]), float(x[2]), list(x[3])) for x in p["groups"]]
        else:
            groups = planmod.suggest_groups(core["sentences"], keep,
                                            max_chars=int(style.get("maxChars", 9)))
    _log(f"保留 {len(keep)} 段，共 {sum(b - a for a, b in keep):.1f}s")

    # 2) 人声
    wav48 = _decode_source(p, work_dir)
    voice, starts = mixmod.build_voice(wav48, keep)
    total = len(voice) / SR
    _log(f"人声 {total:.2f}s")

    # 3) 字幕
    kw = p.get("keywords") or []
    chars = (transcript or {}).get("chars")
    events = subsmod.build_events(groups, keep, starts, chars=chars, hero=p.get("hero") or [],
                                  keywords=kw, group_keywords=p.get("groupKeywords") or {})
    ass = subsmod.write_ass(events, os.path.join(work_dir, "subs.ass"),
                            int(canvas["width"]), int(canvas["height"]), style)
    srt = subsmod.write_srt(events, os.path.join(work_dir, "subs.srt"))
    _log(f"字幕 {len(events)} 条（大字卡 {sum(1 for e in events if e.get('hero'))} 个）")

    # 4) 配乐 + 音效 + 混音
    bg = p.get("bgm") or {}
    if bg.get("path"):
        _log(f"准备配乐 {os.path.basename(bg['path'])}")
        b = mixmod.prep_bgm(bg["path"], total + 0.3, start=bg.get("start"), work_dir=work_dir)
        bgm_audio = b["audio"]
        _log(f"配乐起点 {b['start']:.2f}s（源 {b['sourceDuration']:.1f}s）")
    else:
        bgm_audio = np.zeros((int((total + 0.3) * SR), 2), dtype=np.float32)
        b = {"start": None, "sourceDuration": 0}

    mix_audio, mixinfo = mixmod.build_mix(voice, bgm_audio, events,
                                          level_db=float(bg.get("levelDb", -27.0)),
                                          duck_db=float(bg.get("duckDb", 6.0)))
    raw = os.path.join(work_dir, "mix_raw.wav")
    final_a = os.path.join(work_dir, "mix.wav")
    write_wav(raw, SR, mix_audio)
    mixmod.loudnorm(raw, final_a)
    _log("混音完成（loudnorm -14 LUFS）")

    # 5) 画面
    master = os.path.join(work_dir, "master.mp4")
    src_st = os.stat(p["source"])
    mstamp = os.path.join(work_dir, "master.stamp")
    cur = f"{src_st.st_size}-{int(src_st.st_mtime)}-{canvas['width']}x{canvas['height']}-{canvas['fps']}-{p.get('rotate')}"
    reuse = os.path.isfile(master) and os.path.isfile(mstamp) and open(mstamp, encoding="utf-8").read().strip() == cur
    if reuse:
        _log("复用已转正的母版")
        rotation = {"filter": "cached", "why": "母版已存在且源未变", "guessed": False}
    else:
        _log("转正/缩放母版")
        mv = videomod.build_master(p["source"], master, canvas, rotate=p.get("rotate") or "auto")
        rotation = mv["rotation"]
        with open(mstamp, "w", encoding="utf-8") as f:
            f.write(cur)
    if rotation.get("guessed"):
        emit({"type": "warn", "msg": "画面方向是猜的：" + rotation.get("why", "")})

    body = os.path.join(work_dir, "body.mp4")
    videomod.build_body(master, keep, body, fps=fps, work_dir=work_dir)
    _log("按保留段裁切完成")

    name = (p["output"].get("name") or "final").strip() or "final"
    final = os.path.join(out_dir, f"{name}.mp4")
    videomod.burn(body, final_a, ass, final)
    _log("字幕烧录完成")

    samples = []
    sec = float(p["output"].get("sampleSeconds") or 0)
    if sec > 0 and sec < total - 1:
        sp = os.path.join(out_dir, f"{name}.sample{int(sec)}s.mp4")
        from .util import run
        run(["ffmpeg", "-v", "error", "-t", f"{sec:.2f}", "-i", final, "-c:v", "libx264", "-crf", "20",
             "-preset", "veryfast", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-y", sp])
        samples.append(sp)
        thumb_at = min(3.6, sec / 3)
    else:
        thumb_at = 3.6
    thumb = videomod.thumbnail(final, os.path.join(out_dir, f"{name}.thumb.jpg"), at=thumb_at)

    qa = videomod.qa(final)
    res = {
        "ok": True,
        "video": final,
        "srt": srt,
        "ass": ass,
        "thumbnail": thumb,
        "samples": samples,
        "duration": qa["duration"],
        "keptSeconds": round(total, 3),
        "segments": len(keep),
        "subtitles": len(events),
        "heroCards": sum(1 for e in events if e.get("hero")),
        "bgm": {"file": bg.get("path") or "", "start": b.get("start"),
                "sourceDuration": b.get("sourceDuration"), "levelDb": mixinfo["bgmTargetDb"]},
        "loudness": {"lufs": qa["lufs"], "truePeak": qa["truePeak"], "lra": qa["lra"]},
        "rotation": rotation,
        "qa": {"black": qa["black"], "flags": qa["flags"],
               "video": qa.get("video"), "audio": qa.get("audio")},
        "elapsed": round(time.time() - t_start, 1),
        "workDir": work_dir,
    }
    write_json(os.path.join(out_dir, f"{name}.report.json"), res)
    return res


# ------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(prog="hsd-live-commentary", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="检查 ffmpeg / 识别模型 / 配置")
    q = sub.add_parser("probe", help="读源文件信息并给出转正建议")
    q.add_argument("--media", required=True)
    a = sub.add_parser("analyze", help="识别 + 去重 + 建议分句（不渲染）")
    a.add_argument("--project", required=True)
    r = sub.add_parser("render", help="完整出片")
    r.add_argument("--project", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    fn = {"status": cmd_status, "probe": cmd_probe, "analyze": cmd_analyze, "render": cmd_render}[args.cmd]
    try:
        res = fn(args)
        emit({"type": "result", **res})
        return 0
    except EngineError as e:
        emit({"type": "error", "msg": str(e)})
        return 2
    except Exception as e:  # noqa: BLE001
        import traceback
        emit({"type": "error", "msg": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:]})
        return 1


if __name__ == "__main__":
    sys.exit(main())
