"""字幕：普通行（重点词黄字放大弹一下）+ 大字卡（拉开字距）+ ASS/SRT 写出。"""
from __future__ import annotations

import numpy as np

from .util import EngineError

YELLOW = "&H0000D4FF&"      # ASS 是 BGR：00D4FF = RGB FFD400（琥珀黄）
WHITE = "&H00FFFFFF&"

DEFAULT_STYLE = {
    "font": "Microsoft YaHei",
    "size": 90,             # 普通字幕字号（1080 宽基准）
    "outline": 7,
    "shadow": 2,
    "marginV": 470,
    "keywordSize": 126,     # 行内重点词字号
    "heroSize": 142,        # 大字卡最大字号
    "heroWidth": 940,       # 大字卡最宽（1080 宽基准）
    "heroSpacing": 0.26,    # 字距 = 字号的多少倍
    "heroY": 1150,          # 大字卡中心 y（1080x1920 基准）
    "color": YELLOW,
}


def _scale(style, w, h):
    """所有尺寸按画布宽度等比缩放（基准 1080x1920）。"""
    s = dict(DEFAULT_STYLE)
    s.update({k: v for k, v in (style or {}).items() if v is not None})
    k = w / 1080.0
    for key in ("size", "keywordSize", "heroSize", "heroWidth", "outline", "shadow"):
        s[key] = max(1, int(round(s[key] * k)))
    s["marginV"] = int(round(s["marginV"] * h / 1920.0))
    s["heroY"] = int(round(s["heroY"] * h / 1920.0))
    return s


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _source_to_output(t, keep, starts):
    for (a, b), st in zip(keep, starts):
        if a - 1e-6 <= t <= b + 1e-6:
            return st + (t - a)
    return None


def _clamped(t, keep, starts):
    exact = _source_to_output(t, keep, starts)
    if exact is not None:
        return exact
    best = None
    for (a, b), st in zip(keep, starts):
        for cand, dist in ((st, abs(t - a)), (st + (b - a), abs(t - b))):
            if best is None or dist < best[1]:
                best = (cand, dist)
    return best[0] if best else 0.0


def _chars_in(chars, t0, t1):
    return [c for c in chars if t0 - 0.35 <= c["t0"] <= t1 + 0.35]


def _time_at(chars, frac):
    n = len(chars)
    if n == 0:
        return None
    x = max(0.0, min(1.0, frac)) * n
    i = int(np.floor(x))
    if i >= n:
        return chars[-1]["t1"]
    return chars[i]["t0"] + (x - i) * (chars[i]["t1"] - chars[i]["t0"])


def _pick_keywords(text, kw_list, max_hits=2):
    """在一行里找重点词：长词优先，互相包含的不重复标。"""
    hits = []
    for w in sorted({k for k in (kw_list or []) if k}, key=len, reverse=True):
        if w and w in text and not any(w in h or h in w for h in hits):
            hits.append(w)
        if len(hits) >= max_hits:
            break
    return sorted(hits, key=text.find)


def build_events(groups, keep, starts, chars=None, hero=(), keywords=None, group_keywords=None,
                 min_line=0.42, hero_min=0.95, join_gap=0.35):
    """字幕事件表（时间已是成片时间）。

    chars 给了就按字级时间对齐（更准）；没给（例如纯手写项目）就在组内按字数比例铺开。
    keywords 可以是全局词表 list，也可以是 {行文本: [词…]} 的 dict；
    group_keywords = {组 id: [词…]} 覆盖某一组。
    """
    hero_set = {_norm_key(h) for h in (hero or [])}
    if isinstance(keywords, dict):
        kw_map = {_norm_key(k): v for k, v in keywords.items()}
        kw_all = []
    else:
        kw_map = {}
        kw_all = list(keywords or [])
    gkw = {str(k): v for k, v in (group_keywords or {}).items()}

    events = []
    for gid, t0, t1, lines in groups:
        cs = _chars_in(chars or [], t0, t1)
        total = sum(len(_norm_key(x)) for x in lines) or 1
        cum = 0
        for idx, raw in enumerate(lines):
            text = raw.replace(" ", "")
            n_here = len(_norm_key(text))
            f0, f1 = cum / total, (cum + n_here) / total
            cum += n_here
            if cs:
                st = _time_at(cs, f0)
                en = _time_at(cs, f1)
                if idx == 0:
                    st = cs[0]["t0"] - 0.04
                if idx == len(lines) - 1:
                    en = cs[-1]["t1"] + 0.14
                else:
                    en = _time_at(cs, cum / total)
            else:                                    # 没有字级时间：组内按比例
                st = t0 + (t1 - t0) * f0
                en = t0 + (t1 - t0) * f1
            o0 = _clamped(st, keep, starts)
            o1 = _clamped(en, keep, starts)
            if o1 <= o0:
                o1 = o0 + max(0.45, min(1.6, en - st))
            kw = list(gkw.get(str(gid)) or kw_map.get(_norm_key(text)) or _pick_keywords(text, kw_all))
            events.append({
                "text": text,
                "start": round(o0, 3),
                "end": round(o1, 3),
                "hero": _norm_key(text) in hero_set,
                "kw": kw,
            })

    # 时间轴兜底：保持单调、去掉零长度与紧贴重复行（跨剪切点的组会算出这种值）
    clean = []
    for e in events:
        if clean and e["text"] == clean[-1]["text"] and e["start"] - clean[-1]["start"] < 3.0:
            clean[-1]["end"] = max(clean[-1]["end"], e["end"])
            continue
        if clean and e["start"] < clean[-1]["start"]:
            e["start"] = clean[-1]["end"]
        if e["end"] <= e["start"] + 0.05:
            e["end"] = e["start"] + 0.35
        clean.append(e)
    events = clean

    for i in range(len(events) - 1):
        if events[i]["end"] > events[i + 1]["start"]:
            events[i]["end"] = events[i + 1]["start"]
        elif events[i + 1]["start"] - events[i]["end"] < join_gap:
            events[i]["end"] = events[i + 1]["start"]
    for e in events:
        if e["end"] - e["start"] < min_line:
            e["end"] = e["start"] + min_line
    for i, e in enumerate(events):
        if not e["hero"] or e["end"] - e["start"] >= hero_min:
            continue
        cap = events[i + 1]["start"] - 0.06 if i + 1 < len(events) else e["start"] + 1.4
        e["end"] = max(e["end"], min(cap, e["start"] + hero_min))
    for e in events:                      # 大字卡至少 0.65s，避免一闪而过
        if e["hero"] and e["end"] - e["start"] < 0.65:
            e["end"] = e["start"] + 0.65
    for i in range(len(events) - 1):
        if events[i]["end"] > events[i + 1]["start"]:
            events[i]["end"] = events[i + 1]["start"]
    return events


def _norm_key(text: str) -> str:
    return "".join(ch for ch in text if ch not in " \t\u3000")


# ------------------------------------------------------------------ ASS
def _inline(text, kws, st):
    if not kws:
        return _esc(text)
    marks, i = [], 0
    while i < len(text):
        hit = next((kw for kw in kws if text.startswith(kw, i)), None)
        if hit:
            marks.append((i, i + len(hit)))
            i += len(hit)
        else:
            i += 1
    if not marks:
        return _esc(text)
    out, cursor = [], 0
    for a, b in marks:
        if a > cursor:
            out.append(_esc(text[cursor:a]))
        out.append(
            "{\\c" + st["color"] + f"\\fs{st['keywordSize']}\\b1\\fscx88\\fscy88"
            "\\t(0,110,\\fscx106\\fscy106)\\t(110,260,\\fscx100\\fscy100)}"
            + _esc(text[a:b]) + "{\\c" + WHITE + f"\\fs{st['size']}\\b1}}"
        )
        cursor = b
    if cursor < len(text):
        out.append(_esc(text[cursor:]))
    return "".join(out)


def _hero(text, st):
    n = max(1, len(text))
    fs = int(min(st["heroSize"], st["heroWidth"] / (1.26 * n - 0.26)))
    fsp = int(round(st["heroSpacing"] * fs))
    spaced = "".join(_esc(ch) for ch in text)
    head = ("{\\c" + st["color"] + f"\\fs{fs}\\b1\\fsp{int(fsp * 1.45)}\\bord{st['outline'] + 2}"
            f"\\shad{st['shadow']}\\blur3\\alpha&HFF&\\fscx108\\fscy108")
    tail = f"\\t(0,220,\\alpha&H00&\\fsp{fsp}\\blur0\\fscx100\\fscy100)}}"
    return head + tail + spaced


def write_ass(events, path, w, h, style=None):
    st = _scale(style, w, h)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{st['font']},{st['size']},{WHITE},&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,1,0,1,{st['outline']},{st['shadow']},2,44,44,{st['marginV']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for e in events:
        a, b = _ass_time(e["start"]), _ass_time(e["end"])
        if e["hero"]:
            body = f"{{\\an5\\pos({w // 2},{st['heroY']})}}" + _hero(e["text"], st)
        else:
            body = _inline(e["text"], e["kw"], st)
        lines.append(f"Dialogue: 0,{a},{b},Sub,,0,0,0,,{body}")
    if not lines:
        raise EngineError("没有生成任何字幕行。")
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ SRT
def _srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(events, path):
    out = []
    for i, e in enumerate(events, 1):
        out.append(str(i))
        out.append(f"{_srt_time(e['start'])} --> {_srt_time(e['end'])}")
        out.append(e["text"])
        out.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path
