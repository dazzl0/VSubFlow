"""Commercial-grade unit, E2E pipeline, FFmpeg burn, GUI & visual audit tests for VSubFlow."""
from __future__ import annotations

import functools
import http.server
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_TMP = ROOT / "data" / "_tmp"
DATA_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(DATA_TMP)
os.environ["TEMP"] = str(DATA_TMP)
os.environ["TMPDIR"] = str(DATA_TMP)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QEventLoop, QRectF, QThread, QTimer, QUrl
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from vsubflow.core.ass_export import (
    build_ass_text,
    filter_cue_text,
    hex_to_ass_color,
    write_ass,
    write_lrc,
    write_txt,
)
from vsubflow.core.audio_scraper import (
    AUDIO_EXTS,
    WebAudioItem,
    download_direct_audio,
    extract_audio_items_from_html,
    is_audio_file,
    sniff_web_audio,
)
from vsubflow.core.config import (
    DEFAULT_VIDEO_SUB_STYLE,
    VIDEO_SUB_PRESETS,
    ConfigStore,
)
from vsubflow.core.downloader import (
    build_ytdlp_audio_cmd,
    burn_subtitles,
    export_audio_video,
    probe_media_info,
)
from vsubflow.core.llama_service import LlamaService
from vsubflow.core.pipeline import TaskResult, TranscribeWorker
from vsubflow.core.srt import Cue, parse_srt, write_srt
from vsubflow.core.tools import find_ffmpeg, find_galtransl_model, find_llama_server
from vsubflow.ui.export_dialog import ExportMediaDialog, _ExportWorker
from vsubflow.ui.main_window import MainWindow
from vsubflow.ui.overlay_painter import SubtitlePainter
from vsubflow.ui.pages.transcribe_page import WebAudioSnifferDialog
from vsubflow.ui.theme import apply_theme

REAL_CLIP_MP4 = ROOT / "data" / "work" / "clip60.mp4"
REAL_CLIP_SRT = ROOT / "data" / "work" / "clip60.srt"
CAPTURE_DIR_ENV = os.environ.get("VSUB_CAPTURE_DIR", "").strip()

_APP: QApplication | None = None


def get_app() -> QApplication:
    global _APP
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
        apply_theme("dark")
    _APP = inst
    return inst


def pump_events(ms: int = 120) -> None:
    app = get_app()
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    app.processEvents()


def _start_mock_server(routes: dict[str, tuple[int, str, bytes]]):
    """Spin up a lightweight local HTTP server in a daemon thread."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if path_only in routes:
                code, ctype, body = routes[path_only]
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, _fmt: str, *_args) -> None:
            return

    class _ReuseTCPServer(socketserver.TCPServer):
        allow_reuse_address = True

    srv = _ReuseTCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port


class TestCommercialUnit(unittest.TestCase):
    """Unit tests for ASS/LRC/TXT export, ConfigStore upgrades, and webpage audio scraping."""

    def test_ass_colors_styles_modes_and_escaping(self) -> None:
        # Exact inverted-alpha &HAABBGGRR conversion
        self.assertEqual(hex_to_ass_color("#FFFFFF", 100), "&H00FFFFFF")
        self.assertEqual(hex_to_ass_color("#FF8000", 100), "&H000080FF")
        # bgAlpha=55 -> ASS alpha = round((100 - 55) * 2.55) = 115 = 0x73
        self.assertEqual(hex_to_ass_color("#090A0D", 55), "&H730D0A09")
        self.assertEqual(hex_to_ass_color("#000000", 0), "&HFF000000")

        # filter_cue_text modes
        self.assertEqual(filter_cue_text("中文主行\nOriginal Line", "both"), ("中文主行", "Original Line"))
        self.assertEqual(filter_cue_text("中文主行\nOriginal Line", "zh"), ("中文主行", ""))
        self.assertEqual(filter_cue_text("中文主行\nOriginal Line", "orig"), ("Original Line", ""))
        self.assertEqual(filter_cue_text("单行字幕", "orig"), ("单行字幕", ""))

        cues = [
            Cue(1.25, 3.75, "你好{世界}\\测试\nHello {World}"),
            Cue(4.0, 6.5, "第二句\nSecond line"),
        ]

        # 1) BorderStyle=1 (outline+shadow) + right alignment + 720p proportional scaling
        st_outline = dict(DEFAULT_VIDEO_SUB_STYLE)
        st_outline.update({
            "fontFamily": "Microsoft YaHei UI",
            "fontSize": 36,
            "secondaryScale": 75,
            "color": "#FFE066",
            "secondaryColor": "#9DC3F5",
            "outlineColor": "#112233",
            "outlineWidth": 3,
            "shadow": 2,
            "bgTransparent": True,
            "align": "right",
            "marginV": 60,
            "bilingualMode": "both",
        })
        ass_outline = build_ass_text(cues, style=st_outline, play_res_x=1280, play_res_y=720)
        self.assertIn("PlayResX: 1280", ass_outline)
        self.assertIn("PlayResY: 720", ass_outline)
        # 36 * (720/1080) = 24, marginV = 60 * 2/3 = 40, alignment right = 3, BorderStyle=1
        self.assertIn("Style: Primary,Microsoft YaHei UI,24,&H0066E0FF,&H00F5C39D,&H00332211,", ass_outline)
        self.assertIn(",1,2.0,1.33,3,", ass_outline)
        self.assertIn(",40,1\n", ass_outline)
        # Curly braces escaped and inline secondary color override emitted
        self.assertIn(r"你好\{世界\}", ass_outline)
        self.assertIn(r"\N{\fs18\1c&H00F5C39D&}" if False else r"\N{\fs18\1c&HF5C39D&}", ass_outline)

        # 2) BorderStyle=3 (opaque box) + left alignment + zh-only / orig-only
        st_box = dict(DEFAULT_VIDEO_SUB_STYLE)
        st_box.update({
            "bgTransparent": False,
            "bgColor": "#090A0D",
            "bgAlpha": 55,
            "align": "left",
            "marginV": 48,
            "bilingualMode": "zh",
        })
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            ass_path = write_ass(Path(td) / "box.ass", cues, style=st_box, play_res_x=1920, play_res_y=1080)
            txt = ass_path.read_text(encoding="utf-8")
            self.assertIn("&H730D0A09,&H730D0A09,-1,0,0,0,100,100,0,0,3,", txt)
            self.assertIn(",1,48,48,48,1", txt)
            self.assertIn(r"你好\{世界\}", txt)
            self.assertNotIn("Hello", txt)

            st_orig = dict(st_box, bilingualMode="orig")
            ass_orig = build_ass_text(cues, style=st_orig)
            self.assertIn(r"Hello \{World\}", ass_orig)
            self.assertNotIn("你好", ass_orig)

    def test_lrc_and_txt_export(self) -> None:
        cues = [
            Cue(5.23, 8.0, "第一行中文\nFirst line"),
            Cue(65.5, 70.2, "第二句"),
        ]
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            lrc_p = write_lrc(Path(td) / "track.lrc", cues)
            lrc = lrc_p.read_text(encoding="utf-8")
            self.assertIn("[00:05.23]第一行中文", lrc)
            self.assertIn("[00:05.23]First line", lrc)
            self.assertIn("[01:05.50]第二句", lrc)

            txt_plain = write_txt(Path(td) / "plain.txt", cues, with_timestamps=False).read_text(encoding="utf-8")
            self.assertIn("第一行中文\nFirst line", txt_plain)
            self.assertNotIn("[00:05", txt_plain)

            txt_ts = write_txt(Path(td) / "ts.txt", cues, with_timestamps=True).read_text(encoding="utf-8")
            self.assertIn("[00:05 - 00:08] 第一行中文", txt_ts)
            self.assertIn("[01:05 - 01:10] 第二句", txt_ts)

    def test_config_store_video_style_and_recent_tasks(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            cfg_p = Path(td) / "config.json"
            store = ConfigStore(cfg_p)
            self.assertEqual(store.video_sub_style["bilingualMode"], "both")
            store.update_video_sub_style({"fontSize": 44, "bgTransparent": False, "marginV": 72})

            # Add 18 entries with a duplicate to verify dedup + cap at 15 newest first
            for i in range(18):
                store.add_recent_task({
                    "title": f"Task {i}",
                    "media_path": f"C:/media/item_{i}.mp4",
                    "srt_path": f"C:/media/item_{i}.srt",
                    "is_audio": (i % 2 == 1),
                    "cue_count": i + 1,
                })
            # Re-add item_5 -> should bubble to index 0 without duplicate
            store.add_recent_task({
                "title": "Task 5 Updated",
                "media_path": "c:/media/item_5.mp4",
                "srt_path": "c:/media/item_5.srt",
                "is_audio": True,
                "cue_count": 99,
            })

            reloaded = ConfigStore(cfg_p)
            self.assertEqual(reloaded.video_sub_style["fontSize"], 44)
            self.assertFalse(reloaded.video_sub_style["bgTransparent"])
            self.assertEqual(reloaded.video_sub_style["marginV"], 72)

            recents = reloaded.recent_tasks()
            self.assertEqual(len(recents), 15)
            self.assertEqual(recents[0]["title"], "Task 5 Updated")
            self.assertEqual(sum(1 for r in recents if r["media_path"].lower().endswith("item_5.mp4")), 1)

    def test_html_audio_sniffing_and_direct_download(self) -> None:
        self.assertTrue(is_audio_file("song.MP3"))
        self.assertTrue(is_audio_file("https://cdn.example.com/path/ep01.m4a?token=abc"))
        self.assertFalse(is_audio_file("movie.mp4"))

        mock_html = r"""<!doctype html>
        <html>
        <head>
            <title>播客测试页 - Episode 1</title>
            <meta property="og:audio" content="https://cdn.test.local/meta/og_track.mp3?sig=1&amp;v=2" />
            <script type="application/ld+json">
            {
                "@context": "https://schema.org",
                "@type": "PodcastEpisode",
                "name": "JSON-LD 播客节选",
                "audio": {"@type": "AudioObject", "contentUrl": "/media/jsonld_ep.m4a"}
            }
            </script>
        </head>
        <body>
            <audio src="/tracks/direct_audio.wav" title="Direct Tag"></audio>
            <audio controls>
                <source src="sub/source_track.ogg" type="audio/ogg" />
                <source src="/tracks/direct_audio.wav" type="audio/wav" />
            </audio>
            <script>
                /* unquoted absolute URL: https://cdn.test.local/raw/unquoted_track.flac */
                var cfg = {
                    escaped: "https:\/\/cdn.test.local\/js\/escaped_song.mp3?auth=ok",
                    uni: "https:\u002F\u002Fcdn.test.local\u002Fhls\u002Fstream.m3u8?q=hi"
                };
            </script>
        </body>
        </html>
        """
        items = extract_audio_items_from_html(mock_html, "https://site.test.local/podcast/ep1.html")
        urls = [it.url for it in items]
        types = {it.url: it.source_type for it in items}

        self.assertIn("https://cdn.test.local/meta/og_track.mp3?sig=1&v=2", urls)
        self.assertIn("https://site.test.local/tracks/direct_audio.wav", urls)
        self.assertIn("https://site.test.local/podcast/sub/source_track.ogg", urls)
        self.assertIn("https://site.test.local/media/jsonld_ep.m4a", urls)
        self.assertIn("https://cdn.test.local/raw/unquoted_track.flac", urls)
        self.assertIn("https://cdn.test.local/js/escaped_song.mp3?auth=ok", urls)
        self.assertIn("https://cdn.test.local/hls/stream.m3u8?q=hi", urls)
        self.assertEqual(types["https://cdn.test.local/hls/stream.m3u8?q=hi"], "hls")
        # Deduplicated
        self.assertEqual(len(urls), len(set(urls)))

        # End-to-end HTTP sniffing + direct download + cancellation against local mock server
        fake_mp3 = b"ID3" + b"\x00" * 1024 + b"\xff\xfb\x90\x00" * 2048
        page_bytes = (
            "<html><head><title>Local Radio</title></head>"
            '<body><audio src="/audio/demo.mp3?k=9"></audio></body></html>'
        ).encode("utf-8")
        srv, port = _start_mock_server({
            "/page": (200, "text/html; charset=utf-8", page_bytes),
            "/audio/demo.mp3": (200, "audio/mpeg", fake_mp3),
        })
        try:
            sniffed = sniff_web_audio(f"http://127.0.0.1:{port}/page")
            self.assertEqual(len(sniffed), 1)
            self.assertEqual(sniffed[0].ext, ".mp3")
            self.assertIn("Local Radio", sniffed[0].title)

            ticks: list[float] = []
            with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
                out_file = download_direct_audio(
                    sniffed[0],
                    Path(td),
                    on_progress=lambda f, _lbl: ticks.append(f),
                )
                self.assertTrue(out_file.is_file())
                self.assertEqual(out_file.suffix.lower(), ".mp3")
                self.assertEqual(out_file.read_bytes(), fake_mp3)
                self.assertGreater(len(ticks), 0)
                self.assertAlmostEqual(ticks[-1], 1.0, places=2)

                # Verify cancel_event aborts cleanly with no leftover .part
                ev = threading.Event()
                ev.set()
                with self.assertRaises(InterruptedError):
                    download_direct_audio(sniffed[0], Path(td), cancel_event=ev)
                self.assertFalse(list(Path(td).glob("*.part")))
        finally:
            srv.shutdown()
            srv.server_close()

        # Verify yt-dlp audio cmd structure
        cmd = build_ytdlp_audio_cmd("https://example.com/a", "%(title)s.%(ext)s", "yt-dlp", cookies_browser="edge")
        self.assertIn("-x", cmd)
        self.assertIn("--audio-format", cmd)
        self.assertIn("m4a", cmd)
        self.assertIn("--cookies-from-browser", cmd)


class TestRealE2EPipelineAndBurn(unittest.TestCase):
    """Real GPU ASR + local GalTransl + FFmpeg styled burn + audio-video export tests."""

    @unittest.skipUnless(
        REAL_CLIP_MP4.is_file() and bool(find_ffmpeg()),
        "Requires local sample clip60.mp4 and ffmpeg",
    )
    def test_real_styled_video_burn_and_soft_mux(self) -> None:
        self.assertTrue(REAL_CLIP_MP4.is_file(), f"Missing real clip: {REAL_CLIP_MP4}")
        ffmpeg = find_ffmpeg()
        self.assertTrue(ffmpeg and Path(ffmpeg).is_file(), "FFmpeg not found")

        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            td_p = Path(td)
            slice_mp4 = td_p / "slice5s.mp4"
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner",
                    "-ss", "26", "-t", "5",
                    "-i", str(REAL_CLIP_MP4),
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "128k",
                    str(slice_mp4),
                ],
                check=True,
                capture_output=True,
            )

            sample_srt = td_p / "bilingual.srt"
            write_srt(sample_srt, [
                Cue(0.3, 2.4, "哎呀，你叫我吗？\nおっとー"),
                Cue(2.6, 4.8, "在叫你呢！\n呼んでますよー"),
            ])

            custom_style = dict(VIDEO_SUB_PRESETS["经典黑金"])
            custom_style.update({
                "fontSize": 38,
                "color": "#FFF6D6",
                "secondaryColor": "#9DC3F5",
                "bgTransparent": False,
                "bgAlpha": 65,
                "marginV": 56,
                "bilingualMode": "both",
            })

            ticks: list[tuple[float, str]] = []
            burned_mp4 = td_p / "burned.mp4"
            out = burn_subtitles(
                slice_mp4,
                sample_srt,
                burned_mp4,
                ffmpeg_path=ffmpeg,
                style=custom_style,
                soft_sub=False,
                crf=22,
                on_progress=lambda f, lbl: ticks.append((f, lbl)),
            )
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 15_000)
            self.assertGreater(len(ticks), 1, f"Expected real progress ticks, got {ticks}")
            self.assertAlmostEqual(ticks[-1][0], 1.0, places=2)

            info = probe_media_info(out, ffmpeg)
            self.assertTrue(info["has_video"])
            self.assertTrue(info["has_audio"])
            self.assertGreater(info["width"], 0)
            self.assertGreater(info["height"], 0)
            self.assertGreater(info["duration"], 4.0)

            # Soft subtitle mux check
            soft_mp4 = td_p / "soft.mp4"
            out_soft = burn_subtitles(
                slice_mp4,
                sample_srt,
                soft_mp4,
                ffmpeg_path=ffmpeg,
                soft_sub=True,
            )
            self.assertTrue(out_soft.is_file())
            self.assertGreater(out_soft.stat().st_size, 10_000)

    @unittest.skipUnless(
        REAL_CLIP_MP4.is_file()
        and bool(find_ffmpeg())
        and bool(find_llama_server())
        and bool(find_galtransl_model()),
        "Requires local sample clip60.mp4, ffmpeg, llama-server, and GalTransl model",
    )
    def test_real_pure_audio_e2e_cuda_galtransl_and_exports(self) -> None:
        self.assertTrue(REAL_CLIP_MP4.is_file(), f"Missing real clip: {REAL_CLIP_MP4}")
        ffmpeg = find_ffmpeg()
        self.assertTrue(ffmpeg and Path(ffmpeg).is_file(), "FFmpeg not found")

        app = get_app()
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            td_p = Path(td)
            # Extract 22s pure audio slice (26s..48s contains clear Japanese dialogue)
            audio_m4a = td_p / "clip_dialogue.m4a"
            subprocess.run(
                [
                    ffmpeg, "-y", "-hide_banner",
                    "-ss", "26", "-t", "22",
                    "-i", str(REAL_CLIP_MP4),
                    "-vn", "-c:a", "aac", "-b:a", "160k",
                    str(audio_m4a),
                ],
                check=True,
                capture_output=True,
            )
            self.assertTrue(audio_m4a.is_file())
            audio_probe = probe_media_info(audio_m4a, ffmpeg)
            self.assertFalse(audio_probe["has_video"])
            self.assertTrue(audio_probe["has_audio"])

            cfg_store = ConfigStore(td_p / "config.json")
            cfg_store.set("output_dir", str(td_p / "output"), autosave=False)
            cfg_store.set("cache_dir", str(td_p / "cache"), autosave=True)
            llama_svc = LlamaService(port=8129)

            result_holder: dict[str, object] = {}
            logs: list[str] = []
            loop = QEventLoop()

            worker = TranscribeWorker(
                source=str(audio_m4a),
                cfg_store=cfg_store,
                llama_service=llama_svc,
                language="ja",
                asr_model="small",
                output_mode="bilingual",
                extra_info="日常对话",
                reuse_video=False,
                media_mode="audio",
            )

            def _on_ok(res: TaskResult) -> None:
                result_holder["ok"] = res
                loop.quit()

            def _on_fail(err: str) -> None:
                result_holder["err"] = err
                loop.quit()

            worker.logMessage.connect(logs.append)
            worker.finishedOk.connect(_on_ok)
            worker.failed.connect(_on_fail)
            worker.cancelled.connect(loop.quit)

            try:
                worker.start()
                # Safety timeout 180s
                QTimer.singleShot(180_000, loop.quit)
                loop.exec()
                worker.wait(5000)

                self.assertNotIn("err", result_holder, f"Pipeline failed: {result_holder.get('err')}\nLogs:\n" + "\n".join(logs[-20:]))
                self.assertIn("ok", result_holder, "Pipeline timed out without finishing")
                res: TaskResult = result_holder["ok"]  # type: ignore[assignment]

                self.assertTrue(res.is_audio, "Pure .m4a must set TaskResult.is_audio=True")
                self.assertGreaterEqual(res.cue_count, 2)
                self.assertTrue(Path(res.raw_srt).is_file())
                self.assertTrue(Path(res.zh_srt).is_file())
                self.assertTrue(Path(res.bilingual_srt).is_file())
                self.assertEqual(res.primary_srt, res.bilingual_srt)
                self.assertEqual(res.failed_translations, 0, f"Unexpected translation fallbacks: {res.failed_translations}")

                # Confirm recent task was persisted
                recents = cfg_store.recent_tasks()
                self.assertEqual(len(recents), 1)
                self.assertTrue(recents[0]["is_audio"])

                # Export LRC, ASS, and audio-video MP4 from the real generated bilingual cues
                bi_cues = parse_srt(res.bilingual_srt)
                self.assertGreaterEqual(len(bi_cues), 2)

                lrc_out = write_lrc(td_p / "output" / "clip_dialogue.lrc", bi_cues)
                ass_out = write_ass(td_p / "output" / "clip_dialogue.ass", bi_cues, style=VIDEO_SUB_PRESETS["日系清爽"])
                self.assertTrue(lrc_out.is_file() and "[00:" in lrc_out.read_text(encoding="utf-8"))
                self.assertTrue(ass_out.is_file() and "[Events]" in ass_out.read_text(encoding="utf-8"))

                av_ticks: list[float] = []
                av_mp4 = td_p / "output" / "clip_dialogue-lyrics.mp4"
                export_audio_video(
                    audio_m4a,
                    res.bilingual_srt,
                    av_mp4,
                    ffmpeg_path=ffmpeg,
                    style=VIDEO_SUB_PRESETS["日系清爽"],
                    title="Clip Dialogue Test",
                    on_progress=lambda f, _lbl: av_ticks.append(f),
                )
                self.assertTrue(av_mp4.is_file())
                self.assertGreater(av_mp4.stat().st_size, 25_000)
                self.assertGreater(len(av_ticks), 1)

                av_info = probe_media_info(av_mp4, ffmpeg)
                self.assertTrue(av_info["has_video"])
                self.assertTrue(av_info["has_audio"])
                self.assertEqual(av_info["width"], 1280)
                self.assertEqual(av_info["height"], 720)
                self.assertGreater(av_info["duration"], 18.0)
            finally:
                if worker.isRunning():
                    worker.cancel()
                    worker.wait(5000)
                llama_svc.shutdown()
                app.processEvents()


class TestCommercialGUIAndVisuals(unittest.TestCase):
    """Real MainWindow GUI integration + visual screenshot captures (Dark & Light)."""

    def _grab_and_save(self, widget, filename: str, out_dir: Path) -> Path:
        pump_events(220)
        pm = widget.grab()
        self.assertFalse(pm.isNull(), f"Null screenshot for {filename}")
        target = out_dir / filename
        ok = pm.save(str(target), "PNG")
        self.assertTrue(ok and target.is_file() and target.stat().st_size > 5_000, f"Failed saving {target}")
        return target

    def test_full_commercial_gui_flows_and_screenshots(self) -> None:
        app = get_app()
        apply_theme("dark")
        ffmpeg = find_ffmpeg()

        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            td_p = Path(td)
            shot_dir = Path(CAPTURE_DIR_ENV) if CAPTURE_DIR_ENV else (td_p / "shots")
            shot_dir.mkdir(parents=True, exist_ok=True)

            # Prepare real bilingual SRT + pure audio sample from clip60.mp4
            bilingual_srt = td_p / "clip60-bilingual.srt"
            write_srt(bilingual_srt, [
                Cue(0.0, 26.0, "早上好，今天天气真不错呢\nおはようございます、今日もいい天気ですね"),
                Cue(26.5, 28.8, "哎呀——\nおっとー"),
                Cue(29.3, 32.3, "正在叫你呢！\n呼んでますよー"),
                Cue(36.9, 38.0, "好近啊\n近いな"),
                Cue(38.8, 39.8, "离远一点吧\n離れよ"),
                Cue(44.0, 46.9, "早上好呀——\nおはようございまーす"),
            ])

            pure_audio = td_p / "night_podcast_sample.m4a"
            if REAL_CLIP_MP4.is_file() and ffmpeg:
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner",
                        "-ss", "26", "-t", "10",
                        "-i", str(REAL_CLIP_MP4),
                        "-vn", "-c:a", "aac", "-b:a", "128k",
                        str(pure_audio),
                    ],
                    check=True,
                    capture_output=True,
                )

            cfg_store = ConfigStore(td_p / "config.json")
            cfg_store.set("output_dir", str(td_p / "output"), autosave=False)
            # Pre-seed recent tasks so TranscribePage recent strip is exercised
            cfg_store.add_recent_task({
                "title": "clip60 精彩片段双语字幕",
                "media_path": str(REAL_CLIP_MP4),
                "srt_path": str(bilingual_srt),
                "is_audio": False,
                "cue_count": 6,
            }, autosave=False)
            if pure_audio.is_file():
                cfg_store.add_recent_task({
                    "title": "深夜播客 · 日语访谈 EP.12",
                    "media_path": str(pure_audio),
                    "srt_path": str(bilingual_srt),
                    "is_audio": True,
                    "cue_count": 6,
                }, autosave=True)

            win = MainWindow(cfg_store=cfg_store)
            win.resize(1240, 780)
            win.show()
            pump_events(250)

            try:
                # ── 1. Dark PlayerPage: real video + on-video subtitle + live side style editor ──
                win.switchTo(win.player_page)
                if REAL_CLIP_MP4.is_file():
                    win.player_page.load_video(str(REAL_CLIP_MP4), autoplay=False)
                cnt = win.player_page.load_srt(str(bilingual_srt))
                self.assertEqual(cnt, 6)
                self.assertFalse(win.player_page.stage.is_audio_mode())

                # Decode a real video frame at ~27s then pause cleanly
                if REAL_CLIP_MP4.is_file():
                    win.player_page.audio.setMuted(True)
                    win.player_page.player.play()
                    pump_events(350)
                    win.player_page.player.setPosition(27_000)
                    pump_events(350)
                    win.player_page.player.pause()
                    pump_events(200)

                win.player_page.stage.set_subtitle("早上好，今天天气真不错呢\nおはようございます、今日もいい天気ですね", "哎呀——\nおっとー")
                win.player_page.apply_video_preset("经典黑金")
                pump_events(200)

                # Grab stage before & after style tweak to verify live pixel update
                before_img = win.player_page.stage.grab().toImage()
                win.player_page.sl_size.setValue(46)
                win.player_page.sl_margin.setValue(96)
                pump_events(120)
                after_img = win.player_page.stage.grab().toImage()
                self.assertNotEqual(before_img.constBits().tobytes(), after_img.constBits().tobytes(), "Side style editor did not visually update VideoSubtitleStage")

                # Restore crisp preset for screenshot 1
                win.player_page.apply_video_preset("经典黑金")
                win.player_page.set_side_tab(0)
                self._grab_and_save(win, "dark_player_onvideo_style.png", shot_dir)

                # Verify syncStyleToOverlayRequested maps secondaryColor->nextColor, preserves overlay geometry/lock,
                # and shows only a single InfoBar toast (never duplicate stacked toasts)
                from qfluentwidgets import InfoBar as _InfoBar
                for bar in win.findChildren(_InfoBar):
                    bar.close()
                pump_events(80)
                win.cfg_store.update_overlay({"x": 321, "y": 456, "width": 888, "locked": True, "showLock": True})
                win.player_page.apply_video_preset("日系清爽")
                win.player_page._on_sync_to_overlay()
                pump_events(120)
                visible_bars = [b for b in win.findChildren(_InfoBar) if b.isVisible()]
                self.assertEqual(len(visible_bars), 1, f"Expected 1 InfoBar toast, got {len(visible_bars)}")
                for bar in visible_bars:
                    bar.close()
                pump_events(80)
                self.assertEqual(win.cfg_store.overlay["nextColor"], VIDEO_SUB_PRESETS["日系清爽"]["secondaryColor"])
                self.assertEqual(win.cfg_store.overlay["nextScale"], VIDEO_SUB_PRESETS["日系清爽"]["secondaryScale"])
                self.assertEqual(win.cfg_store.overlay["x"], 321)
                self.assertEqual(win.cfg_store.overlay["y"], 456)
                self.assertEqual(win.cfg_store.overlay["width"], 888)
                self.assertTrue(win.cfg_store.overlay["locked"])

                # Verify Timeline tab search filter uses UserRole mapping cleanly
                win.player_page.set_side_tab(1)
                win.player_page.search_edit.setText("好近")
                pump_events(100)
                visible_items = [
                    win.player_page.cue_list.item(i)
                    for i in range(win.player_page.cue_list.count())
                    if not win.player_page.cue_list.item(i).isHidden()
                ]
                self.assertEqual(len(visible_items), 1)
                self.assertEqual(visible_items[0].data(256), 3)  # Qt.ItemDataRole.UserRole == 256
                win.player_page.search_edit.clear()
                win.player_page.set_side_tab(0)

                # ── 2. Dark ExportMediaDialog (video mode + live worker export) ──
                exp_dlg = ExportMediaDialog(
                    cfg_store=cfg_store,
                    media_path=str(REAL_CLIP_MP4),
                    cues=list(win.player_page.index.cues),
                    style=win.player_page._current_video_style(),
                    offset_ms=0,
                    is_audio=False,
                    parent=win,
                )
                exp_dlg.show()
                self._grab_and_save(exp_dlg, "dark_export_dialog.png", shot_dir)
                # Test real ASS export through _ExportWorker
                exp_dlg._radios["ass"].setChecked(True)
                exp_dlg._start_export()
                pump_events(350)
                self.assertTrue(exp_dlg._last_output and Path(exp_dlg._last_output).is_file())
                exp_dlg.close()

                # ── 3. Dark Audio Stage (pure audio mode) ──
                if pure_audio.is_file():
                    win.player_page.load_video(str(pure_audio), autoplay=False, clear_sub=False)
                    self.assertTrue(win.player_page.stage.is_audio_mode(), "Audio Stage must activate for .m4a")
                    win.player_page.stage.set_subtitle(
                        "欢迎收听深夜播客节目，今天我们聊一聊独立开发\n深夜ポッドキャストへようこそ、今日は個人開発について話します",
                        "请戴上耳机，放松享受这段旅程\nヘッドホンをつけてお楽しみください",
                    )
                    win.player_page.stage.set_playing(True)
                    win.player_page.apply_video_preset("日系清爽")
                    self._grab_and_save(win, "dark_audio_stage.png", shot_dir)
                    win.player_page.stage.set_playing(False)

                    # Verify ExportMediaDialog disables soft_mp4 in audio mode
                    exp_aud = ExportMediaDialog(
                        cfg_store=cfg_store,
                        media_path=str(pure_audio),
                        cues=list(win.player_page.index.cues),
                        style=win.player_page._current_video_style(),
                        is_audio=True,
                        parent=win,
                    )
                    self.assertFalse(exp_aud._radios["soft_mp4"].isEnabled())
                    self.assertTrue(exp_aud._radios["hard_mp4"].isChecked())
                    exp_aud.close()

                # ── 4. Dark TranscribePage (Audio / Web Audio Sniffer mode + Recent Tasks) ──
                win.switchTo(win.transcribe_page)
                win.transcribe_page.set_media_mode("audio", save=True)
                win.transcribe_page.refresh_recent_tasks()
                self.assertEqual(win.transcribe_page.media_mode, "audio")
                self.assertTrue(win.transcribe_page.recent_section.isVisible())
                # Verify recent task timestamps are human-readable (never raw 10-digit Unix epoch)
                import re as _re
                from PySide6.QtWidgets import QLabel as _QLabel
                recent_texts = [lb.text() for lb in win.transcribe_page.recent_section.findChildren(_QLabel)]
                joined_recent = " | ".join(recent_texts)
                self.assertIsNone(_re.search(r"\b1[6-9]\d{8}\b", joined_recent), f"Raw epoch leaked in Recent Tasks: {joined_recent}")
                self.assertIn("#E85D2A", win.transcribe_page.btn_mode_audio.styleSheet().upper())
                self._grab_and_save(win, "dark_transcribe_audio.png", shot_dir)

                # Test WebAudioSnifferDialog instantiation & theme styling
                sniff_dlg = WebAudioSnifferDialog(initial_url="", parent=win)
                sniff_dlg.show()
                pump_events(120)
                sniff_dlg.close()

                # ── 5. Dark OverlayPage Workshop + bilingualMode verification ──
                win.switchTo(win.overlay_page)
                self._grab_and_save(win, "dark_overlay_workshop.png", shot_dir)

                # Verify SubtitlePainter respects bilingualMode ('both' vs 'zh' vs 'orig')
                cur_bi = "中文主行字幕\nOriginal English Line"
                rendered = {}
                for bm in ("both", "zh", "orig"):
                    st = dict(win.cfg_store.overlay, bilingualMode=bm, showNext=False)
                    h = SubtitlePainter.measure_height(cur_bi, "", st, 800)
                    im = QImage(800, h, QImage.Format.Format_ARGB32_Premultiplied)
                    im.fill(0)
                    pt = QPainter(im)
                    SubtitlePainter.paint(pt, QRectF(0, 0, 800, h), cur_bi, "", st)
                    pt.end()
                    rendered[bm] = (h, im.constBits().tobytes())
                self.assertNotEqual(rendered["both"][1], rendered["zh"][1])
                self.assertNotEqual(rendered["zh"][1], rendered["orig"][1])
                self.assertNotEqual(rendered["both"][1], rendered["orig"][1])

                # ── 6. Light Mode full window verification ──
                apply_theme("light")
                pump_events(250)
                self.assertIn("#D9501E", win.player_page.btn_tab_style.styleSheet().upper())
                self.assertIn("#D9501E", win.transcribe_page.btn_mode_audio.styleSheet().upper())
                win.switchTo(win.player_page)
                if REAL_CLIP_MP4.is_file():
                    win.player_page.load_video(str(REAL_CLIP_MP4), autoplay=False, clear_sub=False)
                    win.player_page.player.play()
                    pump_events(300)
                    win.player_page.player.setPosition(27_000)
                    pump_events(300)
                    win.player_page.player.pause()
                    pump_events(180)
                win.player_page.stage.set_subtitle("早上好，今天天气真不错呢\nおはようございます、今日もいい天気ですね", "")
                win.player_page.apply_video_preset("电影无底")
                self._grab_and_save(win, "light_player_style.png", shot_dir)

                win.switchTo(win.transcribe_page)
                self._grab_and_save(win, "light_transcribe_audio.png", shot_dir)

                # Switch back to dark cleanly
                apply_theme("dark")
                pump_events(150)
            finally:
                win.player_page.stop_media()
                win.player_page.player.setSource(QUrl())
                win.close()
                pump_events(200)

    def test_ux_polish_lock_hover_brand_and_tooltips(self) -> None:
        from unittest.mock import patch
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QColor, QLinearGradient
        from PySide6.QtWidgets import QLabel
        from vsubflow.ui.overlay import SubtitleOverlay
        from vsubflow.ui.theme import attach_hover_tip, make_info_tip

        app = get_app()
        apply_theme("dark")

        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            td_p = Path(td)
            shot_dir = Path(CAPTURE_DIR_ENV) if CAPTURE_DIR_ENV else (td_p / "shots")
            shot_dir.mkdir(parents=True, exist_ok=True)

            # ── 1. Offscreen pixel verification of SubtitlePainter locked reveal_lock=False vs True ──
            cur = "今天天气真好，我们去海边散步吧\n今日はいい天気ですね"
            nxt = "太棒了，我也正想出去透透气呢！"
            ov_style = {
                "fontFamily": "Microsoft YaHei UI",
                "fontWeight": "bold",
                "fontSize": 32,
                "nextScale": 72,
                "color": "#FFFFFF",
                "nextColor": "#DCE1EB",
                "outlineColor": "#000000",
                "outlineWidth": 3,
                "shadow": 2,
                "nextPos": "bottom",
                "align": "center",
                "lineGap": 8,
                "width": 920,
                "radius": 14,
                "bgColor": "#090A0D",
                "bgAlpha": 72,
                "bgTransparent": False,
                "showAccent": True,
                "accentColor": "#E85D2A",
                "showCur": True,
                "showNext": True,
                "showLock": True,
                "bilingualMode": "both",
            }
            w = 920
            h = SubtitlePainter.measure_height(cur, nxt, ov_style, w, locked=True)

            img_idle = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            img_idle.fill(0)
            p = QPainter(img_idle)
            res_idle = SubtitlePainter.paint(
                p, QRectF(0, 0, w, h), cur, nxt, ov_style,
                locked=True, hover_lock=False, peeking=False, reveal_lock=False,
            )
            p.end()
            self.assertFalse(res_idle.lock_btn_rect.isEmpty(), "lock_btn_rect must still be computed for hit-testing")

            lr = res_idle.lock_btn_rect.toAlignedRect()
            idle_lock_px = sum(
                1
                for x in range(max(0, lr.left()), min(w, lr.right() + 1))
                for y in range(max(0, lr.top()), min(h, lr.bottom() + 1))
                if img_idle.pixelColor(x, y).alpha() > 0
            )
            self.assertEqual(idle_lock_px, 0, f"Expected 0 drawn pixels in lock_btn_rect when reveal_lock=False, got {idle_lock_px}")

            img_reveal = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            img_reveal.fill(0)
            p2 = QPainter(img_reveal)
            res_reveal = SubtitlePainter.paint(
                p2, QRectF(0, 0, w, h), cur, nxt, ov_style,
                locked=True, hover_lock=True, peeking=True, reveal_lock=True,
            )
            p2.end()
            lr2 = res_reveal.lock_btn_rect.toAlignedRect()
            reveal_lock_px = sum(
                1
                for x in range(max(0, lr2.left()), min(w, lr2.right() + 1))
                for y in range(max(0, lr2.top()), min(h, lr2.bottom() + 1))
                if img_reveal.pixelColor(x, y).alpha() > 0
            )
            self.assertGreater(reveal_lock_px, 200, f"Expected revealed lock pill pixels > 200, got {reveal_lock_px}")

            # Save high-contrast composited visual captures for locked-idle vs locked-hover-reveal
            for fname, src_img in (
                ("overlay_locked_idle.png", img_idle),
                ("overlay_locked_hover_reveal.png", img_reveal),
            ):
                canvas = QImage(w + 48, h + 48, QImage.Format.Format_ARGB32_Premultiplied)
                cp = QPainter(canvas)
                grad = QLinearGradient(0, 0, canvas.width(), canvas.height())
                grad.setColorAt(0.0, QColor("#182130"))
                grad.setColorAt(0.5, QColor("#253042"))
                grad.setColorAt(1.0, QColor("#0E131D"))
                cp.fillRect(0, 0, canvas.width(), canvas.height(), grad)
                cp.drawImage(24, 24, src_img)
                cp.end()
                out_f = shot_dir / fname
                self.assertTrue(canvas.save(str(out_f), "PNG"))

            # ── 2. Real SubtitleOverlay._poll_lock_hover() state machine ──
            ov = SubtitleOverlay(style=ov_style)
            ov.set_text(cur, nxt)
            ov.show_overlay()
            pump_events(120)
            ov.set_locked(True, emit=False)
            pump_events(100)
            self.assertFalse(ov._lock_rect.isEmpty())

            # (a) Cursor outside overlay -> hidden + click-through ON
            with patch("vsubflow.ui.overlay.QCursor.pos", return_value=QPoint(-5000, -5000)):
                ov._poll_lock_hover()
            self.assertFalse(ov._locked_hover_area)
            self.assertFalse(ov._peeking)
            self.assertFalse(ov._hover_lock)

            # (b) Cursor inside subtitle body (bottom-left, outside lock rect) -> reveal pill, click-through STAYS ON
            body_pt = ov.mapToGlobal(QPoint(ov.width() // 2, ov.height() - 20))
            with patch("vsubflow.ui.overlay.QCursor.pos", return_value=body_pt):
                ov._poll_lock_hover()
            self.assertTrue(ov._locked_hover_area)
            self.assertFalse(ov._peeking)
            self.assertFalse(ov._hover_lock)

            # (c) Cursor moves onto lock pill -> peeking=True (clickable unlock!)
            lock_center = ov.mapToGlobal(ov._lock_rect.center().toPoint())
            with patch("vsubflow.ui.overlay.QCursor.pos", return_value=lock_center):
                ov._poll_lock_hover()
            self.assertTrue(ov._locked_hover_area)
            self.assertTrue(ov._peeking)
            self.assertTrue(ov._hover_lock)

            # (d) Unlock resets locked hover state cleanly
            ov.set_locked(False, emit=False)
            self.assertFalse(ov._locked_hover_area)
            self.assertFalse(ov._peeking)
            ov.hide_overlay()
            ov.close()
            pump_events(80)

            # ── 3. MainWindow top-left brand (NO back arrow), hover tooltips, Dark & Light screenshots ──
            cfg_store = ConfigStore(td_p / "config.json")
            win = MainWindow(cfg_store=cfg_store)
            win.resize(1240, 780)
            win.show()
            pump_events(220)

            try:
                # Top-left back arrow must be hidden; titleBar anchored at (0, 0) with VSubFlow logo
                self.assertFalse(win.navigationInterface.panel.returnButton.isVisible())
                self.assertEqual(win.titleBar.x(), 0)
                self.assertEqual(win.titleBar.y(), 0)
                self.assertTrue(win.titleBar.iconLabel.isVisible())
                self.assertFalse(win.titleBar.iconLabel.pixmap().isNull())
                self.assertEqual(win.titleBar.titleLabel.text(), "VSubFlow")

                # Verify make_info_tip & attach_hover_tip helpers
                tip = make_info_tip("测试悬停提示")
                self.assertEqual(tip.objectName(), "VSubInfoTip")
                self.assertEqual(tip.toolTip(), "测试悬停提示")
                dummy = QLabel("项")
                attach_hover_tip(dummy, "附加提示")
                self.assertEqual(dummy.toolTip(), "附加提示")

                # Verify ? info tip badges exist across pages and verbose sub-lines are gone
                for page in (win.transcribe_page, win.player_page, win.overlay_page, win.model_page, win.settings_page):
                    tips = [lb for lb in page.findChildren(QLabel) if lb.objectName() == "VSubInfoTip"]
                    self.assertGreater(len(tips), 0, f"Expected VSubInfoTip hover badges on {page.objectName()}")

                all_labels = "\n".join(lb.text() for lb in win.findChildren(QLabel))
                for banned in (
                    "切换深色、浅色或跟随系统外观",
                    "单击跳转 · 双击直接编辑文本",
                    "拖动画面字幕可调底边距 · 双击画面播停",
                    "一键载入本机已有的测试视频与字幕",
                ):
                    self.assertNotIn(banned, all_labels, f"Verbose sub-line still visible: {banned}")

                # Dark SettingsPage screenshot (allow NavigationPanel indicator animation to settle)
                win.switchTo(win.settings_page)
                pump_events(450)
                self._grab_and_save(win, "dark_settings_clean.png", shot_dir)

                # Verify ExportMediaDialog hover tips & clean compact layout
                exp_dlg = ExportMediaDialog(
                    cfg_store=cfg_store,
                    media_path=str(REAL_CLIP_MP4) if REAL_CLIP_MP4.is_file() else "",
                    cues=[Cue(0.0, 2.0, "你好\nHello")],
                    style=win.player_page._current_video_style(),
                    parent=win,
                )
                exp_tips = [lb for lb in exp_dlg.findChildren(QLabel) if lb.objectName() == "VSubInfoTip"]
                self.assertGreaterEqual(len(exp_tips), 6)
                exp_dlg.show()
                self._grab_and_save(exp_dlg, "dark_export_dialog.png", shot_dir)
                exp_dlg.close()

                # Light TranscribePage screenshot (confirm NO <- arrow, crisp orange logo, clean layout)
                apply_theme("light")
                pump_events(250)
                win.switchTo(win.transcribe_page)
                pump_events(450)
                self.assertFalse(win.navigationInterface.panel.returnButton.isVisible())
                self._grab_and_save(win, "light_transcribe_clean.png", shot_dir)

                apply_theme("dark")
                pump_events(150)
            finally:
                win.player_page.stop_media()
                win.player_page.player.setSource(QUrl())
                win.close()
                pump_events(150)

    def test_deep_audit_regressions(self) -> None:
        """Automated regressions for every bug caught in Deep Functional & Code Audit (#30)."""
        from unittest.mock import MagicMock
        from PySide6.QtCore import QMimeData, QPointF, Qt
        from PySide6.QtGui import QDragEnterEvent
        from vsubflow.ui.pages.model_page import ProviderDialog, _FnWorker
        from vsubflow.ui.pages.transcribe_page import _SniffWorker
        from vsubflow.ui.video_stage import _SUPPORTED_DROP_EXTS

        app = get_app()
        apply_theme("dark")

        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            td_p = Path(td)
            cfg_store = ConfigStore(td_p / "config.json")
            cfg_store.set("providers", [{
                "id": "p1",
                "name": "Test Cloud",
                "kind": "openai_compat",
                "base_url": "https://api.example.com/v1",
                "api_key": "dummy-api-key-placeholder",
                "model": "test-model",
            }], autosave=True)

            win = MainWindow(cfg_store=cfg_store)
            win.resize(1180, 740)
            win.show()
            pump_events(150)

            try:
                # 1. PlayerPage seek_slider click & drag + zero feedback loop
                srt_p = td_p / "cues.srt"
                write_srt(srt_p, [
                    Cue(0.0, 10.0, "第一句"),
                    Cue(28.0, 35.0, "中间句"),
                    Cue(42.0, 50.0, "后面句"),
                ])
                win.player_page.load_srt(str(srt_p))
                win.player_page._on_duration_changed(60_000)

                seek_calls: list[int] = []
                orig_set_pos = win.player_page.player.setPosition
                win.player_page.player.setPosition = lambda ms: (seek_calls.append(int(ms)), orig_set_pos(int(ms)))  # type: ignore[method-assign]
                try:
                    # Programmatic position update must NOT call setPosition back
                    win.player_page._on_position_changed(5_000)
                    self.assertEqual(seek_calls, [])

                    # Click-to-seek on qfluentwidgets.Slider
                    win.player_page.seek_slider.clicked.emit(30_000)
                    self.assertIn(30_000, seek_calls)
                    self.assertEqual(win.player_page.time_cur.text(), "00:30")
                    self.assertEqual(win.player_page.stage._subtitle_item._cur_text, "中间句")

                    # Drag-to-seek via sliderMoved
                    seek_calls.clear()
                    win.player_page.seek_slider.sliderMoved.emit(45_000)
                    self.assertIn(45_000, seek_calls)
                    self.assertEqual(win.player_page.time_cur.text(), "00:45")
                    self.assertEqual(win.player_page.stage._subtitle_item._cur_text, "后面句")
                finally:
                    win.player_page.player.setPosition = orig_set_pos  # type: ignore[method-assign]

                # 2. .ass excluded from drag-drop accept list & inline cue edit preserves [MM:SS] + rejects empty
                self.assertNotIn(".ass", _SUPPORTED_DROP_EXTS)
                it0 = win.player_page.cue_list.item(0)
                self.assertIsNotNone(it0)
                it0.setText("改后的第一句")
                self.assertTrue(it0.text().startswith("[00:00]"))
                self.assertEqual(win.player_page.index.cues[0].text, "改后的第一句")
                it0.setText("")
                self.assertIn("改后的第一句", it0.text())
                self.assertEqual(win.player_page.index.cues[0].text, "改后的第一句")

                # 3. ExportMediaDialog reject() (Escape) cleanly cancels & stops active worker
                exp_dlg = ExportMediaDialog(
                    cfg_store=cfg_store,
                    media_path="",
                    cues=list(win.player_page.index.cues),
                    style=win.player_page._current_video_style(),
                    parent=win,
                )
                stop_ev = threading.Event()

                class _SlowExportWorker(QThread):
                    def __init__(self, parent=None) -> None:
                        super().__init__(parent)
                        self.cancelled_called = False

                    def cancel(self) -> None:
                        self.cancelled_called = True
                        stop_ev.set()

                    def run(self) -> None:
                        stop_ev.wait(2.0)

                sw = _SlowExportWorker(exp_dlg)
                exp_dlg._worker = sw  # type: ignore[assignment]
                sw.start()
                exp_dlg.reject()
                self.assertTrue(sw.cancelled_called)
                self.assertFalse(sw.isRunning())

                # 4. ProviderDialog EditableComboBox fetched models + safe reject() while worker runs
                pdlg = ProviderDialog(parent=win)
                pdlg._on_fetch_done((True, (True, ["deepseek-chat", "gemini-2.5-flash", "gpt-4o-mini"], "获取到 3 个模型")))
                self.assertEqual(pdlg.ed_model.count(), 3)
                self.assertEqual(pdlg.ed_model.currentText(), "deepseek-chat")
                pdlg.ed_model.setCurrentIndex(1)
                self.assertEqual(pdlg.result_provider()["model"], "gemini-2.5-flash")

                w_ev = threading.Event()
                pw = _FnWorker(lambda _p: w_ev.wait(0.35), pdlg)
                pdlg._worker = pw
                pw.start()
                pdlg.reject()
                w_ev.set()
                pump_events(120)

                # 5. WebAudioSnifferDialog safe reject() while worker runs
                sdlg = WebAudioSnifferDialog(initial_url="", parent=win)
                s_ev = threading.Event()
                sw2 = _SniffWorker("http://127.0.0.1:1/never", sdlg)
                sw2.run = lambda: s_ev.wait(0.35)  # type: ignore[method-assign]
                sdlg._worker = sw2
                sw2.start()
                sdlg.reject()
                s_ev.set()
                pump_events(120)

                # 6. ModelPage auto-selects row 0 in prov_list
                win.model_page.refresh_providers()
                self.assertEqual(win.model_page.prov_list.currentRow(), 0)

                # 7. SettingsPage.cmb_media_mode syncs with TranscribePage mode change
                win.transcribe_page.set_media_mode("audio", save=True)
                win.switchTo(win.settings_page)
                pump_events(80)
                self.assertEqual(win.settings_page.cmb_media_mode.currentData(), "audio")

                # 8. TranscribePage rejects file drops while running
                win.transcribe_page.set_running(True)
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(srt_p))])
                ev = QDragEnterEvent(QPointF(20, 20), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                win.transcribe_page.dragEnterEvent(ev)
                self.assertFalse(ev.isAccepted(), "TranscribePage must reject drops while a task is running")
                win.transcribe_page.set_running(False)
            finally:
                win.player_page.stop_media()
                win.player_page.player.setSource(QUrl())
                win.close()
                pump_events(120)

            # 9. Post-close theme switch must NOT crash on closed MainWindow
            apply_theme("light")
            pump_events(80)
            apply_theme("dark")
            pump_events(80)


if __name__ == "__main__":
    unittest.main()
