"""把转写结果变成「可剪的段 + 可读的字幕组」。

三步，全部规则化、可解释：
  1. sentences()  按停顿/标点断句，得到每句的源时间
  2. dedupe()     同一句说了几遍 → 只保留最后一遍（重说/口误），前面的判死
  3. keep_ranges() 活句 + 极小呼吸 → 保留段（首尾在字与字之间的静音里，量化到帧栅格）

suggest_groups() 再把保留段变成字幕行（每行 ≤ maxChars，遇标点优先断），
suggest_keywords() 给每行挑重点词（黄字用），都允许外部覆盖。
"""
from __future__ import annotations

import difflib
import re

import numpy as np

from .util import EngineError

PUNCT = "。！？；，、,.!?;:：…—"
_STRIP = re.compile(r"[\s。！？；，、,.!?;:：…—“”\"'（）()《》]")


def _norm(text: str) -> str:
    return _STRIP.sub("", text)


def _similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


# ------------------------------------------------------------------ 断句
def sentences(chars, gap=0.52, max_len=26):
    """字符级时间戳 → 句子列表 [{text,t0,t1,c0,c1}]（c* 是 chars 下标）。"""
    if not chars:
        return []
    out = []
    buf = []
    for i, c in enumerate(chars):
        buf.append(i)
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        is_break = False
        if c["t"] in PUNCT:
            is_break = True
        elif nxt is None:
            is_break = True
        elif nxt["t0"] - c["t1"] > gap:
            is_break = True
        elif len(buf) >= max_len:
            is_break = True
        if is_break:
            text = "".join(chars[k]["t"] for k in buf).strip()
            if text:
                out.append({
                    "text": text,
                    "t0": chars[buf[0]]["t0"],
                    "t1": chars[buf[-1]]["t1"],
                    "c0": buf[0],
                    "c1": buf[-1],
                })
            buf = []
    return out


# ------------------------------------------------------------------ 去重说
def dedupe(sents, sim=0.72, containment=0.70):
    """同一段话说了多遍 → 保留最后一遍；返回 (alive, dropped_log)。"""
    n = len(sents)
    dead = [False] * n
    log = []
    for i in range(n):
        if dead[i]:
            continue
        for j in range(i + 1, n):
            if dead[j]:
                continue
            s, r = _similar(sents[i]["text"], sents[j]["text"]), None
            if s >= sim:
                r = f"相似度 {s:.2f}"
            else:
                a, b = _norm(sents[i]["text"]), _norm(sents[j]["text"])
                short, long_ = (a, b) if len(a) <= len(b) else (b, a)
                if short and short in long_ and len(short) / len(long_) >= containment:
                    r = "后半句重复"
            if r:
                dead[i] = True
                log.append({
                    "dropped": sents[i]["text"], "kept": sents[j]["text"],
                    "src": [round(sents[i]["t0"], 2), round(sents[i]["t1"], 2)], "why": r,
                })
                break
    alive = [s for i, s in enumerate(sents) if not dead[i]]
    return alive, log


# ------------------------------------------------------------------ 保留段
def keep_ranges_energy(rms, frame_dur, alive_sents, duration, fps=25, min_sil=0.45,
                       head=0.10, tail=0.16, min_keep=0.30):
    """按「声音包络」切保留段：句子内部/句子之间的静音只要长于 min_sil 就整段删掉。

    比「只看 ASR 句间间隔」可靠：识别给的时间戳往往首尾相接，看不出气口；
    声音是不骗人的。alive_sents 用来丢掉被判为「重说」的那几句。
    """
    n = len(rms)
    if n == 0:
        return [(0.0, duration)]
    floor = float(np.percentile(rms, 10))
    thr = max(floor * 2.5, 0.006)
    mask = rms > thr

    # 有声段（相邻有声帧间隔超过 keep 就断开，否则合并）——frames 级
    runs, i = [], 0
    min_gap = max(1, int(round(0.10 / frame_dur)))
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j < n:
            if mask[j]:
                gap = 0
            else:
                gap += 1
                if gap > min_gap:
                    break
            j += 1
        runs.append([i * frame_dur, min(duration, (j - gap + 1) * frame_dur)])
        i = j + 1

    # 只有落在「活句」里的声音才保留
    spans = [(s["t0"] - 0.05, s["t1"] + 0.05) for s in alive_sents] or [(0.0, duration)]
    kept = []
    for a, b in runs:
        for s0, s1 in spans:
            aa, bb = max(a, s0), min(b, s1)
            if bb - aa > 0.05:
                kept.append([aa, bb])
    kept.sort()
    merged = []
    for a, b in kept:
        if merged and a - merged[-1][1] < min_sil:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    q = []
    for a, b in merged:
        qa = round(round(max(0.0, a - head) * fps) / fps, 4)
        qb = round(round(min(duration, b + tail) * fps) / fps, 4)
        if qb - qa < min_keep:
            continue
        if q and qa - q[-1][1] < 2.0 / fps:
            q[-1][1] = qb
        else:
            q.append([qa, qb])
    return [(a, b) for a, b in q]


# 兼容旧名
keep_ranges_by_silence = keep_ranges_energy


def keep_ranges(sents, duration, fps=25, head=0.10, tail=0.16, join=0.30,
                min_keep=0.30, min_join_gap=0.30):
    """活句 → 保留段（只看 ASR 句间间隔的简化版；没有音频包络时用它）。"""
    blocks = []
    for s in sents:
        a = max(0.0, s["t0"] - head)
        b = min(duration, s["t1"] + tail)
        if not blocks or a - blocks[-1][1] > join:
            blocks.append([a, b])
        else:
            blocks[-1][1] = max(blocks[-1][1], b)

    q = []
    for a, b in blocks:
        qa = round(round(a * fps) / fps, 4)
        qb = round(round(b * fps) / fps, 4)
        if qb - qa < min_keep:
            continue
        if q and qa - q[-1][1] < min_join_gap:
            q[-1][1] = qb
        else:
            q.append([qa, qb])
    return [(a, b) for a, b in q]


# ------------------------------------------------------------------ 字幕组
def split_lines(text, max_chars=9):
    """一句 → 若干字幕行（长度优先，遇标点优先断）。"""
    text = text.strip()
    if not text:
        return []
    pieces = re.findall(r"[^" + PUNCT + r"]+[" + PUNCT + r"]?", text)
    lines, buf = [], ""
    for p in pieces:
        cand = (buf + p).strip()
        if buf and len(_norm(cand)) > max_chars:
            lines.append(buf.strip())
            buf = p
        else:
            buf = cand
    if buf.strip():
        lines.append(buf.strip())

    out = []
    for line in lines:
        body = _norm(line)
        while len(body) > max_chars:                # 一行太长就硬切（字幕超过 9 字就看不清了）
            out.append(body[:max_chars])
            body = body[max_chars:]
        if body:
            out.append(body)

    # 收尾：避免 1-2 个字的孤儿行（观众读不到就闪过去了），并回上一行
    i = len(out) - 1
    while i > 0:
        if len(out[i]) <= 2 and len(out[i - 1]) + len(out[i]) <= max_chars + 2:
            out[i - 1] = out[i - 1] + out[i]
            out.pop(i)
            i -= 1
        i -= 1
    return [x for x in out if x]


def suggest_groups(sents, keep, max_chars=9):
    """按保留段把句子折成字幕组：("G1", 段首源时间, 段尾源时间, [行…])。

    一句话只归到「中点落在哪个保留段」里，避免跨段重复出字幕。
    """
    groups = []
    used = set()
    for idx, (a, b) in enumerate(keep):
        mine = []
        for s in sents:
            mid = (s["t0"] + s["t1"]) / 2.0
            if a - 0.05 <= mid <= b + 0.05:
                mine.append(s)
        if not mine:
            inside = [s for s in sents if s["t1"] > a and s["t0"] < b and id(s) not in used]
            if inside:
                mine = [max(inside, key=lambda s: min(s["t1"], b) - max(s["t0"], a))]
        if not mine:
            continue
        for s in mine:
            used.add(id(s))
        lines = []
        for s in mine:
            lines.extend(split_lines(s["text"], max_chars))
        if not lines:
            continue
        t0 = max(a, min(s["t0"] for s in mine))
        t1 = min(b, max(s["t1"] for s in mine))
        if t1 - t0 < 0.15:
            continue
        groups.append((f"G{idx + 1}", round(t0, 2), round(t1, 2), lines))
    return groups


# ------------------------------------------------------------------ 重点词
DEFAULT_KEYWORDS = [
    "民法典", "合同法", "刑法", "最高人民法院", "司法解释",
    "合同无效", "无效", "本金", "利息", "违约金", "利率", "欠条", "借条",
    "拘留", "案底", "判决", "起诉", "诉讼时效", "举证", "责任", "过错",
    "赌博", "赌债", "违法所得", "返还", "赔偿", "止损", "违法", "犯罪",
]


def suggest_keywords(lines, extra=None, max_per_line=2):
    """给每行挑重点词：先用户词表，再内置词表，取最长匹配，最多 max_per_line 个。"""
    words = sorted(set((extra or []) + DEFAULT_KEYWORDS), key=len, reverse=True)
    out = {}
    for line in lines:
        body = _norm(line)
        hits = []
        for w in words:
            if w and w in body and not any(w in h for h in hits):
                hits.append(w)
            if len(hits) >= max_per_line:
                break
        if hits:
            out[body] = sorted(hits, key=lambda w: body.index(w))
    return out


# ------------------------------------------------------------------ 汇总
def analyze(transcript, duration, fps=25, keywords_extra=None, hero_extra=None):
    sents = sentences(transcript.get("chars") or [])
    if not sents:
        raise EngineError("转写结果里没有可用字符时间戳，无法分析。")
    alive, dropped = dedupe(sents)
    keep = keep_ranges(alive, duration, fps=fps)
    groups = suggest_groups(alive, keep)
    lines = [ln for _, _, _, ls in groups for ln in ls]
    keywords = suggest_keywords(lines, keywords_extra)
    hero_pool = list(hero_extra or []) + ["合同无效", "本金能要回", "收益一分没有"]
    hero = [ln for ln in lines if _norm(ln) in {_norm(h) for h in hero_pool}]
    return {
        "sentences": sents,
        "alive": alive,
        "dropped": dropped,
        "keep": keep,
        "groups": groups,
        "keywords": keywords,
        "hero": sorted(set(hero)),
        "cut_seconds": round(duration - sum(b - a for a, b in keep), 2),
    }
