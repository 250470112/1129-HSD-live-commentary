# 1129 HSD live commentary

把一条**口播视频**自动做成可发布的短视频：剪掉换气与重说、给重点词做字幕动画、配上背景音乐、出竖屏成片。

面向律师 IP / 知识博主的「一案一条」口播剪辑流程 —— 固定机位、一镜到底、有大量重复口播的那种素材。

- DSH 插件（Host 侧注册工具，前缀 `hsd_lc_`）
- 全部本地执行：ffmpeg + 本地语音识别（sherpa-onnx / SenseVoice），不联网、不上传素材
- 同一套参数可重复渲染，输出成片 / 16s 样片 / SRT / 首帧图 / 质检报告

---

![效果预览](docs/preview.jpg)

## 它到底做了什么

| 步骤 | 做法 |
| --- | --- |
| 1. 转正 | 手机或微信导出的素材常常画面躺倒，且没有旋转元数据。引擎识别方向后按目标画布转正、缩放、裁切到 1080×1920（或任意画布） |
| 2. 剪气口 | 本地识别出每个字的时间戳 → 按停顿断句 → 句子之间间隔小于 0.30s 才保留呼吸，长停顿整段删掉；切点量化到 1/25s 栅格，音画不漂移 |
| 3. 剪重说 | 同一句说了两遍（相似度 ≥0.72，或后半句包含 ≥70%）→ **只保留最后一遍**，前面读错的整句丢掉 |
| 4. 字幕 | 按语义断行（每行 ≤9 字），行与行首尾相接（间隙 <0.35s 也接上），行内重点词自动变成黄色、放大一档、弹出 90ms |
| 5. 大字卡 | 你指定的关键句（`hero`）变成拉开字距的大号黄字，带「划过 + 重音」两个合成音效 |
| 6. 配乐 | 用你自己的曲子；自动避开头几秒的前奏、把高潮放在全片约 2/3 处，说话时自动闪避 -6dB，响度统一到 -14 LUFS |
| 7. 质检 | 输出 LUFS / 真峰 / 黑场 / 时长 / 段数，附 `*.report.json` |

字幕与成片都是「参数化」的：字体、字号、颜色、字距、位置、音效电平、配乐电平都能在项目 JSON 里改，改完重跑即可。

---

## 安装

### 1. 作为 DSH 插件安装

```bash
# 先克隆到本地（推荐放在 DSH 以外的地方，方便 git pull 升级）
git clone https://github.com/250470112/1129-HSD-live-commentary.git
```

然后用 DSH 的插件管理器把它装进 profile（Agent 里直接说「把 E:\Tools\dsh-plugins\hsd-live-commentary 装成插件」也行）：

```
plugin_manager { action: "install_bundle", target: "<克隆目录的绝对路径>" }
```

安装后本会话里直接出现四个工具：
`hsd_lc_status` / `hsd_lc_probe` / `hsd_lc_analyze` / `hsd_lc_render`。
> 改过 `lib/index.js` 之后要 disable → enable 一次，宿主才会重新加载 Host 半侧。

### 2. 依赖

| 依赖 | 说明 |
| --- | --- |
| ffmpeg / ffprobe ≥ 6 | 必须在 `PATH` 里（`ffmpeg -version` 能出来） |
| Python ≥ 3.10 | numpy；识别需要 `sherpa-onnx` |
| SenseVoice 模型 | `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`，约 240MB |

```bash
pip install sherpa-onnx numpy
```

模型目录按这个顺序查找：项目文件 `asr.modelDir` → 环境变量 `HSD_LC_ASR_MODEL` →
`~/.dsh/hsd-live-commentary/config.json` 的 `asrModelDir` → 几个常见安装位置。
Python 解释器按 `HSD_LC_PYTHON` → 本机几个已知虚拟环境 → `python` 顺序找；要固定版本就设 `HSD_LC_PYTHON`。

先跑一次 `hsd_lc_status` 确认三项都就绪。

---

## 怎么用

### 一条命令出片

```bash
python -m engine.cli render --project my.json
```

### 先看方案，再调，再出片

```bash
python -m engine.cli analyze --project my.json   # 只看：怎么剪、字幕怎么断、重点词挑了哪些
python -m engine.cli render  --project my.json   # 按项目文件出片
```

`analyze` 会把结果写到 `输出目录/work/analysis.json`，里面的 `keep` / `suggestedGroups` / `suggestedKeywords`
可以直接抄进项目文件，改完再渲染 —— 这是推荐流程：机器给初稿，人改字和重点词。

### 项目文件

见 [`examples/project.example.json`](examples/project.example.json)：

```jsonc
{
  "source": "D:\\素材\\口播.m4v",      // 必填：源视频
  "canvas": { "width": 1080, "height": 1920, "fps": 25 },
  "rotate": "auto",                    // auto | cw | ccw | 180 | none
  "hero": ["合同无效", "没门"],          // 这些行变成大字卡（带音效）
  "keywords": ["赌博", "本金", "民法典"], // 行内标黄的重点词
  "style": {
    "font": "Microsoft YaHei", "size": 90, "outline": 7, "marginV": 470,
    "keywordSize": 126, "heroSize": 142, "heroWidth": 940,
    "heroSpacing": 0.26,               // 大字卡字距 = 字号的多少倍
    "heroY": 1150                      // 大字卡中心（1080×1920 基准）
  },
  "bgm": {
    "path": "D:\\音乐\\track.mp3",
    "start": null,                     // null = 自动挑段落；填秒数就固定
    "levelDb": -27,                    // 配乐床底电平（100ms RMS 中位数）
    "duckDb": 6                        // 说话时压低多少 dB
  },
  "keep": null,                        // 手写剪辑点 [[起,止],…]（秒，源时间）；null = 自动
  "groups": null,                      // 手写字幕组 [["G1", 起, 止, ["第一行","第二行"]], …]
  "output": { "dir": "D:\\out", "name": "成片", "sampleSeconds": 16 }
}
```

`keep` 与 `groups` 都是**源时间**，引擎负责映射到成片时间。

---

## 工具说明

| 工具 | 作用 |
| --- | --- |
| `hsd_lc_status` | 检查 ffmpeg / sherpa-onnx / 模型 / 配置路径，出片前先跑 |
| `hsd_lc_probe` | 读源文件参数，并给出「画面躺倒要不要转正」的建议（会标注「这是猜的」） |
| `hsd_lc_analyze` | 识别 + 剪重说 + 断句 + 挑重点词，输出方案与 `analysis.json` |
| `hsd_lc_render` | 完整出片，返回路径、响度、质检结论 |

命令行等价写法：`python -m engine.cli <status|probe|analyze|render>`。

---

## 输出

```
输出目录/
├── 成片.mp4                 # 1080×1920 h264 + aac
├── 成片.sample16s.mp4       # 前 16 秒样片（先给客户看节奏）
├── 成片.thumb.jpg
├── 成片.report.json         # 响度/真峰/黑场/段数/配乐起点
└── work/
    ├── master.mp4           # 转正后的母版（再次渲染会复用）
    ├── body.mp4             # 剪完的画面
    ├── subs.ass / subs.srt
    ├── mix_raw.wav / mix.wav
    └── analysis.json
```

- 视频 `libx264 -crf 17`，音频 AAC 192k / 48kHz，响度 `loudnorm I=-14 TP=-1.5`
- 母版按「源文件大小 + 修改时间 + 画布」做缓存，改字幕/改配乐不会重转 4K 源

---

## 已知限制

- **画面方向**：没有旋转元数据时只能按「横素材→竖画布就顺时针转」来猜，`probe` 会明确标注 `guessed`。转错了把 `rotate` 写成 `ccw` / `180` 再跑一次即可。
- **识别文字**：SenseVoice 对法律术语、姓氏偶尔听错。引擎只用识别结果做时间轴，文字以你在 `groups` 里写的为准；`analyze` 输出的句子仅作初稿。
- **去重说的判定是规则**：相似度 / 包含关系，不是语义理解。两句不同的话如果很像，可能被误删 —— 这时用 `keep` 手写剪辑点。
- **配乐版权**：用自己有的曲子；插件不做版权判断。
- **单机流程**：不做多机位、不做 B-roll 素材匹配、不做人脸跟踪。

---

## 许可

MIT。字体、音乐、素材的版权归各自权利人。
