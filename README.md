<p align="center">  
  <img src="assets/icon.svg" width="84" height="84" alt="VSubFlow Logo" />  
</p>

<h1 align="center">VSubFlow</h1>

<p align="center">
  <strong>面向 Windows 的一体化 AI 音视频字幕转写、双语翻译、画面实时调样式、成片导出与桌面悬浮字幕工作台</strong><br />
  All-in-one Windows AI subtitle workbench: video &amp; web audio transcription, bilingual translation, on-video WYSIWYG style studio, media export, and click-through desktop overlay.
</p>

<p align="center">
  <a href="https://github.com/dazzl0/VSubFlow/actions/workflows/ci.yml"><img src="https://github.com/dazzl0/VSubFlow/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Version-v0.3.0-0078D4" alt="Version v0.3.0" />
  <img src="https://img.shields.io/badge/Status-Early%20Development-F59E0B" alt="Status Early Development" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/UI-PySide6%20Fluent-0078D4?logo=qt&logoColor=white" alt="PySide6 Fluent" />
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11-00A4EF?logo=windows&logoColor=white" alt="Windows 10/11" />
  <img src="https://img.shields.io/badge/License-GPL--3.0-E85D2A" alt="License GPL-3.0" />
</p>

## 为什么做这个工具

平时黑听点管人录播的时候总想着要是那些听不懂的日语能有翻译用悬浮窗的形式出现在桌面上就好了，这样就可以又安心打游戏又黑听又知道说的是什么了，然后就顺手把一些要做切片熟肉的需求加进去了，所以就做成一个仅针对录播和切片的熟肉播放器和字幕编辑工具

---

## 核心特性 / Highlights

- **视频 & 纯音频双模转写**：基于 `faster-whisper` 进行高精度语音识别，自动检测并启用 NVIDIA RTX CUDA 加速，无 GPU 时平滑回退至 CPU；支持日语、英语、韩语、中文与自动语言检测，并支持长录播顺序分块识别与 ASR 断点恢复。
- **独立 SRT 翻译 & 历史重译**：支持直接导入外部原文 SRT 或从历史任务发起「仅重译」，无需源媒体存在，不触发下载、FFmpeg 提音或 Whisper 识别；每次重译输出到独立任务目录，保留原有译文与人工校对。
- **主流平台下载 & 通用网页音频嗅探**：内置 `yt-dlp` 一键获取 B 站 / YouTube / X 等音视频，同时提供「嗅探网页音频」工具，自动解析任意网页中的 `<audio>`、`<source>`、`og:audio`、JSON-LD、内联直链与 HLS (`.m3u8`) 音轨。
- **播放器画面直接叠字 + 实时调样式**：字幕以矢量描边与阴影直接渲染在视频画面上（支持拖拽微调底部边距），右侧面板可实时切换双语显示模式（双语对照 / 仅译文 / 仅原文）、预设风格、字体、描边、阴影与背景透明度，并支持时间轴搜索、双击行内校对、失败句定位及一键/单句局部重译（保护人工修改行）。
- **纯音频 Studio 舞台 & 歌词导出**：载入 `.mp3 / .m4a / .wav / .flac / .ogg / .aac / .opus` 时自动切换至暗调声波舞台，支持导出 `.lrc` 歌词或一键合成 720p 歌词字幕视频（MP4）。
- **成片与多格式导出**：支持将当前画面字幕样式转换为 ASS v4+ 字幕并硬压进视频（可选 CRF 画质），也支持软字幕封装（MP4，兼容音轨无损复制，不兼容的副音轨会自动转为 AAC）及 `.ass / .srt / .lrc / .txt` 导出；开启半透明背景框时，ASS 渲染与播放器实时预览在描边、阴影和圆角上存在细微差异。
- **置顶透明桌面悬浮字幕窗**：支持 Win32 鼠标穿透锁定——锁定空闲时自动完全隐藏锁按钮保持纯字幕显示，鼠标移入字幕区时柔和浮现解锁按钮，悬停可唤出迷你独立播放条；支持一键将播放器画面样式同步到桌面悬浮窗。
- **本地免费离线翻译 + 云端 / 中转 API + 术语表与上下文**：原生支持本地 `GalTransl` (`llama.cpp`) 零费用离线翻译，也支持 DeepSeek、通义千问、智谱 GLM、Kimi、硅基流动、Gemini、OpenAI、OpenRouter、Claude、Ollama、LM Studio 及第三方中转站（自动补全 `/v1`、兼容 Anthropic 思考模型与 `<think>` 标签清洗）；内置主播术语表（多表、别名、假名规范化、按批次命中注入、JSON 导入导出）、滑动只读上下文与面向结构化输出模型的字幕 ID 对齐校验。
- **现代扁平 Fluent 界面**：无卡片嵌套的清爽开阔画布、深浅双主题即时切换、悬停式 `?` 提示与极简无干扰信息层级。

---

## 界面预览 / Screenshots

### 播放器画面叠字 & 旁侧实时样式工坊

![Player On-Video Subtitle Studio](docs/screenshots/player-onvideo.png)

### 纯音频 Studio 舞台（声波可视化 + 同步双语歌词）

![Audio Studio Stage](docs/screenshots/audio-stage.png)

### 浅色模式转写工作台（视频 / 网页音频双模 + 悬停式提示）

![Light Transcribe Workbench](docs/screenshots/transcribe-light.png)

### 桌面悬浮字幕工坊 & 多格式成片导出

<table><tr><td><img src="docs/screenshots/overlay-workshop.png" alt="Overlay Style Workshop"></td><td><img src="docs/screenshots/export-dialog.png" alt="Export Media Dialog"></td></tr></table>

---

## 快速上手 / Quick Start

### 1. 环境准备

- **操作系统**：Windows 10 / 11 (64-bit)
- **Python**：3.11 ~ 3.13（安装时请勾选 `Add python.exe to PATH`）
- **FFmpeg**（必需，用于音轨提取、HLS 音频封装与成片压制）：
  ```powershell
  winget install Gyan.FFmpeg
  ```
  安装完成后重启终端，或在软件内「设置 → 本地工具路径」中手动指定 `ffmpeg.exe`。

### 2. 三步启动

```powershell
git clone https://github.com/dazzl0/VSubFlow.git
cd VSubFlow
```

1. **双击运行 `setup.bat`**：自动创建 `.venv` 虚拟环境、安装依赖（包含 `yt-dlp`），并询问是否安装 NVIDIA CUDA 12 运行库。
2. **双击运行 `启动 VSubFlow.bat`**（或在终端运行 `.venv\Scripts\python.exe run.py`）即可启动桌面客户端。

> **手动命令行安装（可选）**
>
> ```powershell
> python -m venv .venv
> .venv\Scripts\pip install -r requirements.txt
> # NVIDIA RTX 显卡加速（可选，推荐）：
> .venv\Scripts\pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
> .venv\Scripts\python run.py
> ```

---

## 翻译引擎配置 / Translation Setup

### 方式 A：云端 API / 第三方中转站（最省心）

进入左侧 **「模型」** 页 → 点击 **「添加供应商」** → 选择预设或填写任意 OpenAI / Anthropic 兼容中转站地址与 Key → 点击 **「拉取列表」** 从下拉框直接选择模型并测试连通。

| 预设名称                  | 协议类型               | 默认 Endpoint                                               | 推荐模型                       |
| :-------------------- | :----------------- | :-------------------------------------------------------- | :------------------------- |
| DeepSeek              | OpenAI 兼容          | `https://api.deepseek.com/v1`                             | `deepseek-chat`            |
| 通义千问 (DashScope)      | OpenAI 兼容          | `https://dashscope.aliyuncs.com/compatible-mode/v1`       | `qwen-plus`                |
| 智谱 GLM                | OpenAI 兼容          | `https://open.bigmodel.cn/api/paas/v4`                    | `glm-4-flash`              |
| Moonshot (Kimi)       | OpenAI 兼容          | `https://api.moonshot.cn/v1`                              | `moonshot-v1-8k`           |
| 硅基流动 (SiliconFlow)    | OpenAI 兼容          | `https://api.siliconflow.cn/v1`                           | `Qwen/Qwen2.5-7B-Instruct` |
| Gemini (OpenAI 兼容)    | OpenAI 兼容          | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.5-flash`         |
| OpenAI                | OpenAI 兼容          | `https://api.openai.com/v1`                               | `gpt-4o-mini`              |
| OpenRouter            | OpenAI 兼容          | `https://openrouter.ai/api/v1`                            | `google/gemini-2.5-flash`  |
| Claude (Anthropic)    | Anthropic Messages | `https://api.anthropic.com/v1`                            | `claude-3-5-haiku-latest`  |
| 本地 Ollama / LM Studio | OpenAI 兼容          | `http://127.0.0.1:11434/v1` / `:1234/v1`                  | 本地模型（无需 Key）               |

> 即使中转站地址省略了 `/v1`，VSubFlow 也会自动尝试补全 `/v1` 重试，并自动兼容 Anthropic 思考模型响应块与 `<think>` 标签清理。

### 方式 B：本地免费离线 GalTransl (`llama.cpp`)

1. 从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载 Windows 版本（如 CUDA 版），将 `llama-server.exe` 及同目录 DLL 放入 `data/llamacpp/bin/`（或在「设置」页手动指定路径）。
2. 下载 GalTransl / Sakura 等日译中 `.gguf` 模型文件，放入 `data/models/galtransl/` 或在「模型」页点击 **「选择 GGUF 模型…」** 指定。
3. 点击 **「启动服务」**，或保持「当前翻译模型」为本地 GalTransl，转写时将自动按需拉起。

---

## 隐私与安全说明 / Privacy

- 所有运行配置、API Key、缓存与输出文件均保存在本地 `data/` 目录（`data/config.json`）中，`.gitignore` 已默认完整排除 `data/`。
- **请勿将本地 `data/` 目录或 `data/config.json` 提交到公开仓库或分享给他人**，以免泄露个人 API Key。

---

## v0.3.0 更新内容

- **独立 SRT 翻译与历史任务仅重译**：转写页新增「导入字幕翻译」入口，最近任务新增「仅重译」操作。直接翻译 SRT 不依赖源媒体存在，不调用 `yt-dlp`、FFmpeg 提音或 Whisper；每次重译均写入独立任务目录并记录 `task_type`、`parent_task_id` 等元数据，不覆盖旧译文和人工校对。
- **主播术语表与别名管理**：支持创建多个独立术语表、启用/禁用、配置主播名/别名/昵称/联动成员/粉丝名/梗词/游戏术语与备注，以及 JSON 导入导出；翻译时按假名规范化与长词优先策略仅注入当前批次命中的相关术语。
- **滑动只读上下文辅助翻译**：支持配置参考前文句数或关闭上下文，前文原文/译文与当前待译批次隔离且不占用批次 ID，同时兼容原有背景信息与本地模型逐行协议。
- **字幕 ID 对齐与完整性校验**：面向支持结构化输出的模型使用稳定字幕 ID 校验缺失、重复、未知及空译文并按 ID 回填顺序；保留 GalTransl / Sakura 等模型的逐行翻译协议与回退兼容。
- **失败句与单句局部重译及人工校对保护**：区分翻译成功、失败回退原文、人工校对与待复核状态并持久化失败字幕 ID；播放器字幕列表支持标记状态、一键重译全部失败句或单句重译，保留其余正常译文并在重译人工修改行前进行确认。
- **长录播分块语音识别与 ASR 断点恢复**：长音频按分块与静音谷点切分、流式读取音频片段并在交界处执行去重合并。断点恢复适用于完整 16kHz PCM 内容及模型、语言、提示词与分块参数一致的场景，可在任务中断或原文写出失败后复用已完成分块；临时断点会在正式原文 SRT 与 `task.json` 成功保存后清理。当前为顺序分块转写，不支持边转写边播放。
- **取消响应、并发安全与缓存清理边界**：取消时及时中断挂起的网络请求与本地服务启动流程；配置存储改为线程安全原子写入，模型探活与拉取列表错误信息脱敏；缓存清理在存在活跃转写任务时拒绝执行，且仅清理已登记在 `video_cache` 中的缓存文件与由此变空的下载子目录，保留未登记目录（含日期格式目录）、正式输出、用户配置、术语表及可恢复断点。

---

## v0.2.1 稳定性与安全改进

- **导出防覆盖与原子写入**：切换导出格式自动同步文件扩展名；校验输出后缀并禁止输出路径与源媒体相同；目标文件已存在时弹窗确认；所有字幕与 FFmpeg 导出均先写入同目录临时文件再原子替换，以替换成功作为提交点，失败、提交前取消或文件被占用时保留原文件。
- **任务目录隔离与日志脱敏**：每次转写任务输出至独立的 `data/output/<stem>_<YYYYMMDD_HHMMSS>_<task_id>/` 子目录，避免同名媒体互相覆盖；异常与中间进度日志统一脱敏、拦截无效链接格式，`task.json` 仅记录白名单元数据；旧版历史记录继续兼容读取。
- **下载归属与多音轨封装**：下载使用独立任务缓存目录并包含媒体 ID，移除公共目录按修改时间猜测旧文件的兜底逻辑；FFmpeg 软/硬字幕导出均显式指定 `-map`，软字幕始终封装最新字幕轨，对 MP4 不兼容的副音轨选择性转码为 AAC。
- **数据保真修复**：修复翻译后处理误删小数/日期前缀、`player_volume=0` 与 `llama_gpu_layers=0` 被默认值覆盖，以及行内字幕编辑把正文中的 ` / ` 误当成换行的问题。

---

## 开源协议与致谢 / License & Acknowledgments

本项目基于 **GNU General Public License v3.0 ([LICENSE](LICENSE))** 开源发布，与 `PySide6` 及 `PySide6-Fluent-Widgets` 社区版协议完全兼容。

感谢以下优秀开源项目：

- [PySide6 (Qt for Python)](https://doc.qt.io/qtforpython-6/) & [PySide6-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) & [FFmpeg](https://ffmpeg.org/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & [GalTransl](https://github.com/xd2333/GalTransl)
