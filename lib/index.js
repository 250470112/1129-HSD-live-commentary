import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineTool } from '@deepseek-ai/dsh-tools'

export const name = 'hsd-live-commentary'
export const inject = ['tools']

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '..')
const ENGINE = join(ROOT, 'engine')
const PY_CANDIDATES = [
  process.env.HSD_LC_PYTHON,
  'E:\\Tools\\eac-autocut\\venv\\Scripts\\python.exe',
  'E:\\Tools\\Python312\\python.exe',
  'python',
]

function pickPython () {
  for (const p of PY_CANDIDATES) {
    if (p && existsSync(p)) return p
  }
  return 'python'
}

function textOutput () {
  return {
    schema: { type: 'string' },
    render: (_args, value) => [{ type: 'text', text: String(value) }],
  }
}

/** 跑一次引擎命令：把 stdout 的「一行一个 JSON」收起来，返回最后一条 result/error。 */
function runEngine (cmd, args, onProgress) {
  return new Promise((resolvePromise, reject) => {
    const py = pickPython()
    const child = spawn(py, ['-m', 'engine.cli', cmd, ...args], {
      cwd: ROOT,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONPATH: ROOT },
      windowsHide: true,
    })
    let buf = ''
    let last = null
    const onLine = (line) => {
      line = line.trim()
      if (!line) return
      let obj = null
      try { obj = JSON.parse(line) } catch { if (onProgress) onProgress(line); return }
      if (obj.type === 'result' || obj.type === 'error') { last = obj; return }
      if (onProgress) onProgress(obj.msg || line)
    }
    child.stdout.on('data', (d) => {
      buf += d.toString('utf8')
      const parts = buf.split(/\r?\n/)
      buf = parts.pop() ?? ''
      for (const line of parts) onLine(line)
    })
    child.stderr.on('data', (d) => {
      const s = d.toString('utf8').trim()
      if (s && onProgress) onProgress(s.split(/\r?\n/).slice(-3).join(' | '))
    })
    child.on('error', reject)
    child.on('close', (code) => {
      if (buf.trim()) onLine(buf)
      if (!last) {
        reject(new Error(`hsd-live-commentary 引擎退出码 ${code}，没有返回结果`))
        return
      }
      if (last.type === 'error') {
        reject(new Error(last.msg + (last.trace ? `\n${last.trace}` : '')))
        return
      }
      resolvePromise(last)
    })
  })
}

export function apply (ctx) {
  ctx.tools.register(defineTool({
    name: 'hsd_lc_status',
    description: '检查 HSD live commentary（口播剪辑插件）的运行环境：ffmpeg/ffprobe 是否可用、本地语音识别模型是否就位、配置文件位置。出片前先跑它。',
    parameters: {},
    output: textOutput(),
    async execute () {
      const r = await runEngine('status', [])
      const lines = [
        `就绪: ${r.ready ? '是' : '否'}  版本 ${r.version}`,
        `ffmpeg: ${r.ffmpeg || '未找到'}（${r.ffmpegVersion || 'n/a'}）`,
        `ffprobe: ${r.ffprobe || '未找到'}`,
        `识别模型: ${r.asrModel || '未找到'}`,
        `配置: ${r.configPath}`,
      ]
      if (r.hint) lines.push(`提示: ${r.hint}`)
      return lines.join('\n')
    },
  }))

  ctx.tools.register(defineTool({
    name: 'hsd_lc_probe',
    description: '读取源视频信息（时长/分辨率/帧率/音轨/旋转元数据）并给出「画面躺倒要不要转正」的建议。手机或微信导出的素材常见无元数据的横躺画面。',
    parameters: {
      media: { type: 'string', required: true, description: '源视频/音频的绝对路径' },
    },
    output: textOutput(),
    async execute (args) {
      const r = await runEngine('probe', ['--media', args.media])
      const v = r.video || {}
      const a = r.audio || {}
      const d = r.rotationDecision || {}
      return [
        `文件: ${r.path}`,
        `时长: ${r.duration}s  大小: ${Math.round((r.size || 0) / 1048576)}MB`,
        `视频: ${v.codec} ${v.width}x${v.height} @${v.fps}fps ${v.pixFmt || ''}`,
        `音频: ${a.codec || '无'} ${a.sampleRate || ''}Hz ${a.channels || ''}ch`,
        `旋转元数据: ${v.rotation || 0}°`,
        `转正建议: ${d.filter ? `${d.filter}（${d.why}）` : `不转（${d.why}）`}`,
        d.guessed ? '注意: 这条建议是猜的，请抽一帧确认后把 rotate 写进项目文件。' : '',
      ].filter(Boolean).join('\n')
    },
  }))

  ctx.tools.register(defineTool({
    name: 'hsd_lc_analyze',
    description: '识别口播内容并给出剪辑与字幕方案（不渲染）：去掉长换气停顿、同一句多说只留最后一遍、按语义断字幕行、挑重点词。结果写到项目的 work/analysis.json，可据此手写 keep/groups 再交给 hsd_lc_render。',
    parameters: {
      project: { type: 'string', required: true, description: '项目 JSON 绝对路径（见 examples/project.example.json）' },
    },
    output: textOutput(),
    async execute (args) {
      const steps = []
      const r = await runEngine('analyze', ['--project', args.project], (m) => steps.push(m))
      const lines = [
        `源片 ${r.duration}s → 保留 ${r.keptSeconds}s（省 ${r.savedSeconds}s，${r.segments} 段）`,
        `丢掉的重说: ${r.dropped.length ? r.dropped.map((d) => `「${d.text}」`).join(' ') : '无'}`,
        '',
        '字幕与重点词（成片时间）:',
        ...r.events.map((e) => `${e.start.toFixed(2)}-${e.end.toFixed(2)}  ${e.hero ? '[大字卡] ' : ''}${e.text}${e.kw.length ? `  ← ${e.kw.join('/')}` : ''}`),
        '',
        `分析文件: ${r.analysisPath}`,
      ]
      return lines.join('\n')
    },
  }))

  ctx.tools.register(defineTool({
    name: 'hsd_lc_render',
    description: '按项目文件完整出片：转正竖屏 → 剪掉气口与重说 → 烧字幕（重点词黄字放大弹出、关键句大字卡 + 划过/重音音效）→ 混用户配乐（带闪避）→ 响度归一 -14 LUFS → 输出成片/样片/SRT/首帧图并做质检。',
    parameters: {
      project: { type: 'string', required: true, description: '项目 JSON 绝对路径' },
    },
    output: textOutput(),
    async execute (args) {
      const steps = []
      const r = await runEngine('render', ['--project', args.project], (m) => steps.push(m))
      const lu = r.loudness || {}
      const lines = [
        `成片: ${r.video}（${r.duration}s，${r.segments} 段，字幕 ${r.subtitles} 条 / 大字卡 ${r.heroCards} 个）`,
        r.samples.length ? `样片: ${r.samples.join(', ')}` : '',
        `字幕: ${r.srt}`,
        `首帧: ${r.thumbnail}`,
        `响度: ${lu.lufs} LUFS / 真峰 ${lu.truePeak} dBFS / LRA ${lu.lra}`,
        r.bgm.file ? `配乐: ${r.bgm.file}（起点 ${r.bgm.start}s，床底 ${r.bgm.levelDb}dB）` : '配乐: 无',
        r.rotation && r.rotation.why ? `转正: ${r.rotation.why}` : '',
        r.qa.flags.length ? `质检提醒: ${r.qa.flags.join('；')}` : '质检: 无黑场、响度达标',
        `耗时 ${r.elapsed}s，工程目录 ${r.workDir}`,
      ].filter(Boolean)
      return lines.join('\n')
    },
  }))
}
