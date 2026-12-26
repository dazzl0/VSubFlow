"""Video/audio downloader (yt-dlp), media probing, FFmpeg extraction, and WYSIWYG subtitle export."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from .ass_export import build_ass_text, write_ass
from .audio_scraper import AUDIO_EXTS, is_audio_file
from .config import DEFAULT_VIDEO_SUB_STYLE, TMP_DIR, safe_env
from .srt import parse_srt

_CREATE_FLAGS = (0x08000000 | 0x00000200) if os.name == "nt" else 0
_PROGRESS_PREFIX = "__VSUB_PROG__"

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_VIDEO_RES_RE = re.compile(r",\s*([1-9]\d{1,4})x([1-9]\d{1,4})\b")
_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=0x08000000,
                timeout=5,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _cleanup_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        _kill_proc(proc)
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
    for pipe in (proc.stdout, proc.stderr, proc.stdin):
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass


def is_url(text: str) -> bool:
    t = (text or "").strip().lower()
    return t.startswith(("http://", "https://"))


def decode_process_line(raw: bytes) -> str:
    """Decode subprocess stdout/stderr on Windows (strict UTF-8 first, fallback GB18030)."""
    try:
        return raw.decode("utf-8").rstrip()
    except UnicodeDecodeError:
        return raw.decode("gb18030", errors="replace").rstrip()


def _iter_proc_lines(
    proc: subprocess.Popen,
    cancel_event: threading.Event | None = None,
    cancel_msg: str = "已取消",
) -> Iterator[str]:
    """Yield decoded lines from proc.stdout splitting on both CR and LF without buffering lag."""
    assert proc.stdout is not None
    buf = b""
    read_fn = getattr(proc.stdout, "read1", None) or proc.stdout.read
    while True:
        if cancel_event and cancel_event.is_set():
            _kill_proc(proc)
            raise InterruptedError(cancel_msg)
        chunk = read_fn(512)
        if not chunk:
            break
        buf += chunk
        parts = re.split(rb"[\r\n]+", buf)
        buf = parts.pop() if parts else b""
        for raw in parts:
            line = decode_process_line(raw)
            if line:
                yield line
    if buf:
        line = decode_process_line(buf)
        if line:
            yield line


def _parse_ffmpeg_time(line: str) -> float | None:
    m = _FFMPEG_TIME_RE.search(line)
    if not m:
        return None
    try:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    except ValueError:
        return None


def build_ytdlp_cmd(
    url: str,
    output_tpl: str,
    ytdlp_path: str,
    ffmpeg_path: str = "",
    cookies_browser: str = "none",
) -> list[str]:
    """Construct yt-dlp CLI arguments for video download (testable helper)."""
    cmd = [
        ytdlp_path,
        "--no-warnings",
        "--no-playlist",
        "--socket-timeout", "20",
        "--retries", "3",
        "--fragment-retries", "3",
        "--concurrent-fragments", "4",
        "--progress",
        "--newline",
        "--progress-template", f"{_PROGRESS_PREFIX}%(progress._percent_str)s",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "-o", output_tpl,
        "--print", "after_move:filepath",
        url.strip(),
    ]
    if ffmpeg_path and Path(ffmpeg_path).is_file():
        cmd[1:1] = ["--ffmpeg-location", str(Path(ffmpeg_path).parent)]
    cb = (cookies_browser or "").strip().lower()
    if cb and cb != "none":
        cmd[1:1] = ["--cookies-from-browser", cb]
    return cmd


def build_ytdlp_audio_cmd(
    url: str,
    output_tpl: str,
    ytdlp_path: str,
    ffmpeg_path: str = "",
    cookies_browser: str = "none",
) -> list[str]:
    """Construct yt-dlp CLI arguments for audio-only extraction (.m4a)."""
    cmd = [
        ytdlp_path,
        "--no-warnings",
        "--no-playlist",
        "--socket-timeout", "20",
        "--retries", "3",
        "--fragment-retries", "3",
        "--concurrent-fragments", "4",
        "--progress",
        "--newline",
        "--progress-template", f"{_PROGRESS_PREFIX}%(progress._percent_str)s",
        "-f", "ba/b",
        "-x",
        "--audio-format", "m4a",
        "--audio-quality", "0",
        "-o", output_tpl,
        "--print", "after_move:filepath",
        url.strip(),
    ]
    if ffmpeg_path and Path(ffmpeg_path).is_file():
        cmd[1:1] = ["--ffmpeg-location", str(Path(ffmpeg_path).parent)]
    cb = (cookies_browser or "").strip().lower()
    if cb and cb != "none":
        cmd[1:1] = ["--cookies-from-browser", cb]
    return cmd


def download_video(
    url: str,
    out_dir: Path,
    ytdlp_path: str,
    ffmpeg_path: str = "",
    cookies_browser: str = "none",
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Download video via yt-dlp with structured progress, optional browser cookies, and cancellation."""
    if not ytdlp_path or not Path(ytdlp_path).is_file():
        raise RuntimeError("未找到 yt-dlp，请在「设置」页配置路径")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl = str(out_dir / "%(title).80s.%(ext)s")
    cmd = build_ytdlp_cmd(url, tpl, ytdlp_path, ffmpeg_path, cookies_browser)

    if on_log:
        on_log(f"调用 yt-dlp 下载：{url.strip()}")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=safe_env(),
        creationflags=_CREATE_FLAGS,
    )

    last_path = ""
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if cancel_event and cancel_event.is_set():
                _kill_proc(proc)
                raise InterruptedError("下载已取消")
            line = decode_process_line(raw)
            if not line:
                continue
            if line.startswith(_PROGRESS_PREFIX):
                num = line[len(_PROGRESS_PREFIX):].strip().replace("%", "").strip()
                try:
                    pct = max(0.0, min(100.0, float(num)))
                    if on_progress:
                        on_progress(pct / 100.0, f"下载视频 {pct:.0f}%")
                except ValueError:
                    pass
                continue
            if line.startswith("[Merger]") and on_progress:
                on_progress(0.95, "合并音视频…")
            low = line.lower()
            if low.endswith((".mp4", ".mkv", ".webm", ".mov", ".m4a")):
                cand = Path(line.strip())
                if cand.is_file():
                    last_path = str(cand)
            if on_log:
                on_log(line)
        proc.wait()
    except InterruptedError:
        raise
    finally:
        _cleanup_proc(proc)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("下载已取消")

    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp 下载失败（退出码 {proc.returncode}）")

    if last_path and Path(last_path).is_file():
        return Path(last_path)

    # Fallback: pick newest media file in out_dir
    files = [
        f for f in out_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".m4a", ".mp3")
    ]
    if files:
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        return files[0]

    raise RuntimeError("下载完成但未找到输出视频文件")


def download_audio_only(
    url: str,
    out_dir: Path,
    ytdlp_path: str,
    ffmpeg_path: str = "",
    cookies_browser: str = "none",
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Download best audio via yt-dlp (-f ba/b -x --audio-format m4a)."""
    if not ytdlp_path or not Path(ytdlp_path).is_file():
        raise RuntimeError("未找到 yt-dlp，请在「设置」页配置路径")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time() - 1.0
    tpl = str(out_dir / "%(title).80s.%(ext)s")
    cmd = build_ytdlp_audio_cmd(url, tpl, ytdlp_path, ffmpeg_path, cookies_browser)

    if on_log:
        on_log(f"调用 yt-dlp 提取音频：{url.strip()}")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=safe_env(),
        creationflags=_CREATE_FLAGS,
    )

    last_path = ""
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if cancel_event and cancel_event.is_set():
                _kill_proc(proc)
                raise InterruptedError("下载已取消")
            line = decode_process_line(raw)
            if not line:
                continue
            if line.startswith(_PROGRESS_PREFIX):
                num = line[len(_PROGRESS_PREFIX):].strip().replace("%", "").strip()
                try:
                    pct = max(0.0, min(100.0, float(num)))
                    if on_progress:
                        on_progress(pct / 100.0, f"下载音频 {pct:.0f}%")
                except ValueError:
                    pass
                continue
            if line.startswith("[ExtractAudio]") and on_progress:
                on_progress(0.95, "转换音频格式…")
            low = line.lower()
            if low.endswith(AUDIO_EXTS + (".mp4", ".webm", ".mkv")):
                cand = Path(line.strip())
                if cand.is_file():
                    last_path = str(cand)
            if on_log:
                on_log(line)
        proc.wait()
    except InterruptedError:
        raise
    finally:
        _cleanup_proc(proc)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("下载已取消")

    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp 提取音频失败（退出码 {proc.returncode}）")

    if last_path and Path(last_path).is_file():
        return Path(last_path)

    files = [
        f for f in out_dir.iterdir()
        if f.is_file() and f.suffix.lower() in AUDIO_EXTS and f.stat().st_mtime >= started_at
    ]
    if not files:
        files = [f for f in out_dir.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS]
    if files:
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        return files[0]

    raise RuntimeError("音频提取完成但未找到输出音频文件")


def probe_media_info(media_path: Path | str, ffmpeg_path: str) -> dict[str, Any]:
    """Probe duration, resolution, and stream presence using `ffmpeg -hide_banner -i`."""
    p = Path(media_path)
    info: dict[str, Any] = {
        "duration": 0.0,
        "width": 0,
        "height": 0,
        "has_video": False,
        "has_audio": is_audio_file(p),
    }
    if not ffmpeg_path or not Path(ffmpeg_path).is_file() or not p.is_file():
        return info

    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-i", str(p)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=safe_env(),
            creationflags=_CREATE_FLAGS,
            timeout=15,
        )
        raw_out = proc.stdout or b""
        try:
            text = raw_out.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_out.decode("gb18030", errors="replace")
    except Exception:
        return info

    dm = _DURATION_RE.search(text)
    if dm:
        try:
            info["duration"] = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))
        except ValueError:
            pass

    has_video = False
    has_audio = False
    width = 0
    height = 0
    for line in text.splitlines():
        if "Stream #" not in line:
            continue
        low = line.lower()
        if "audio:" in low:
            has_audio = True
        elif "video:" in low:
            # Ignore embedded album cover art in MP3/M4A/FLAC files
            if "attached pic" in low:
                continue
            has_video = True
            if width == 0 or height == 0:
                rm = _VIDEO_RES_RE.search(line)
                if rm:
                    width = int(rm.group(1))
                    height = int(rm.group(2))

    info["has_video"] = has_video
    info["has_audio"] = has_audio
    info["width"] = width
    info["height"] = height
    return info


def extract_audio_wav(
    media_path: Path,
    ffmpeg_path: str,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[Path, float]:
    """Extract 16kHz mono PCM WAV for rock-solid Whisper input and return (wav_path, duration_sec)."""
    if not ffmpeg_path or not Path(ffmpeg_path).is_file():
        raise RuntimeError("未找到 ffmpeg，请在「设置」页配置路径")

    media_path = Path(media_path)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = TMP_DIR / f"asr_{os.getpid()}_{abs(hash(str(media_path))) % 100000}.wav"
    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-i", str(media_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    if on_log:
        on_log(f"提取 16kHz 单声道音频：{media_path.name}")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=safe_env(),
        creationflags=_CREATE_FLAGS,
    )
    tail = ""
    try:
        for line in _iter_proc_lines(proc, cancel_event=cancel_event, cancel_msg="已取消"):
            tail = (tail + "\n" + line)[-1500:]
        proc.wait()
    finally:
        _cleanup_proc(proc)

    if proc.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"ffmpeg 提取音频失败：{tail[-300:]}")

    # Exact duration from WAV byte size (16kHz * 2 bytes * 1 channel = 32000 B/s)
    size = wav_path.stat().st_size
    duration = max(0.0, (size - 44) / 32000.0)
    return wav_path, duration


def _escape_ffmpeg_sub_path(path: Path) -> str:
    """Escape a Windows path for FFmpeg subtitles/ass filter."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", r"\:")
    s = s.replace("'", r"\'")
    s = s.replace("[", r"\[").replace("]", r"\]")
    return s


def _run_ffmpeg_export(
    cmd: list[str],
    output_path: Path,
    duration: float,
    label_prefix: str,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=safe_env(),
        creationflags=_CREATE_FLAGS,
    )
    tail = ""
    try:
        for line in _iter_proc_lines(proc, cancel_event=cancel_event, cancel_msg="导出已取消"):
            tail = (tail + "\n" + line)[-1500:]
            t = _parse_ffmpeg_time(line)
            if t is not None and on_progress:
                if duration > 0:
                    frac = max(0.0, min(0.99, t / duration))
                    on_progress(frac, f"{label_prefix} {frac * 100:.0f}%")
                else:
                    frac = min(0.95, t / (t + 60.0))
                    on_progress(frac, f"{label_prefix} {int(t)}s")
            if on_log and ("frame=" in line or "error" in line.lower()):
                on_log(line)
        proc.wait()
    except InterruptedError:
        if output_path.is_file():
            try:
                output_path.unlink()
            except Exception:
                pass
        raise
    finally:
        _cleanup_proc(proc)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("导出已取消")

    if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        m = re.search(r"(Error.*)", tail, re.IGNORECASE)
        detail = m.group(1) if m else tail[-300:]
        raise RuntimeError(f"FFmpeg 压制失败：{detail}")

    if on_progress:
        on_progress(1.0, "导出完成")
    return output_path


def burn_subtitles(
    video_path: Path | str,
    srt_or_ass_path: Path | str,
    output_path: Path | str,
    ffmpeg_path: str,
    style: dict[str, Any] | None = None,
    font_size: int = 24,
    soft_sub: bool = False,
    crf: int = 20,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Burn WYSIWYG hard subtitles (ASS/SRT) or mux soft subtitles into an MP4 file."""
    if not ffmpeg_path or not Path(ffmpeg_path).is_file():
        raise RuntimeError("未找到 ffmpeg，请在「设置」页配置路径")

    video_p = Path(video_path)
    sub_p = Path(srt_or_ass_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    probe = probe_media_info(video_p, ffmpeg_path)
    duration = float(probe.get("duration") or 0.0)
    play_w = int(probe.get("width") or 1920)
    play_h = int(probe.get("height") or 1080)

    temp_ass: Path | None = None
    try:
        if soft_sub:
            cmd = [
                ffmpeg_path, "-y", "-hide_banner",
                "-i", str(video_p),
                "-i", str(sub_p),
                "-c", "copy",
                "-c:s", "mov_text",
                "-metadata:s:s:0", "language=chi",
                "-movflags", "+faststart",
                str(out_p),
            ]
        else:
            if sub_p.suffix.lower() == ".ass":
                esc = _escape_ffmpeg_sub_path(sub_p)
                vf = f"ass='{esc}'"
            elif style is not None:
                TMP_DIR.mkdir(parents=True, exist_ok=True)
                temp_ass = TMP_DIR / f"burn_{os.getpid()}_{threading.get_ident()}_{int(time.time() * 1000)}.ass"
                cues = parse_srt(sub_p)
                write_ass(temp_ass, cues, style=style, play_res_x=play_w, play_res_y=play_h)
                esc = _escape_ffmpeg_sub_path(temp_ass)
                vf = f"ass='{esc}'"
            else:
                esc = _escape_ffmpeg_sub_path(sub_p)
                force_style = (
                    f"FontName=Microsoft YaHei UI,FontSize={int(font_size)},"
                    "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1"
                )
                vf = f"subtitles='{esc}':force_style='{force_style}'"

            cmd = [
                ffmpeg_path, "-y", "-hide_banner",
                "-i", str(video_p),
                "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(out_p),
            ]

        if on_log:
            on_log(f"FFmpeg 导出视频（{'软字幕' if soft_sub else '硬压字幕'}）：{out_p.name}")
        if on_progress:
            on_progress(0.01, "正在封装软字幕…" if soft_sub else "正在压制硬字幕…")

        return _run_ffmpeg_export(
            cmd,
            output_path=out_p,
            duration=duration,
            label_prefix="封装软字幕" if soft_sub else "压制视频",
            cancel_event=cancel_event,
            on_log=on_log,
            on_progress=on_progress,
        )
    finally:
        if temp_ass and temp_ass.is_file():
            try:
                temp_ass.unlink()
            except Exception:
                pass


def export_audio_video(
    audio_path: Path | str,
    srt_or_ass_path: Path | str,
    output_path: Path | str,
    ffmpeg_path: str,
    style: dict[str, Any] | None = None,
    title: str = "",
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """Create a 1280x720 24fps dark-canvas MP4 from pure audio + WYSIWYG ASS subtitles."""
    if not ffmpeg_path or not Path(ffmpeg_path).is_file():
        raise RuntimeError("未找到 ffmpeg，请在「设置」页配置路径")

    audio_p = Path(audio_path)
    sub_p = Path(srt_or_ass_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    probe = probe_media_info(audio_p, ffmpeg_path)
    duration = float(probe.get("duration") or 0.0)

    temp_ass: Path | None = None
    try:
        if sub_p.suffix.lower() == ".ass":
            ass_target = sub_p
        else:
            TMP_DIR.mkdir(parents=True, exist_ok=True)
            temp_ass = TMP_DIR / f"audiovid_{os.getpid()}_{threading.get_ident()}_{int(time.time() * 1000)}.ass"
            cues = parse_srt(sub_p)
            eff_style = dict(DEFAULT_VIDEO_SUB_STYLE)
            if isinstance(style, dict):
                eff_style.update(style)
            ass_text = build_ass_text(
                cues,
                style=eff_style,
                play_res_x=1280,
                play_res_y=720,
                extra_title=(title or "").strip(),
                total_duration=duration,
            )
            temp_ass.write_text(ass_text, encoding="utf-8")
            ass_target = temp_ass

        esc = _escape_ffmpeg_sub_path(ass_target)
        cmd = [
            ffmpeg_path, "-y", "-hide_banner",
            "-f", "lavfi", "-i", "color=c=0x0E1117:s=1280x720:r=24",
            "-i", str(audio_p),
            "-vf", f"ass='{esc}'",
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_p),
        ]

        if on_log:
            on_log(f"FFmpeg 生成音频字幕视频（1280x720）：{out_p.name}")
        if on_progress:
            on_progress(0.01, "正在生成音频字幕视频…")

        return _run_ffmpeg_export(
            cmd,
            output_path=out_p,
            duration=duration,
            label_prefix="生成字幕视频",
            cancel_event=cancel_event,
            on_log=on_log,
            on_progress=on_progress,
        )
    finally:
        if temp_ass and temp_ass.is_file():
            try:
                temp_ass.unlink()
            except Exception:
                pass
