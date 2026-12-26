"""Automated unit tests + offscreen painter & Qt GUI smoke test for VSubFlow."""
from __future__ import annotations

import os
import sys
import tempfile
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

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from vsubflow.core.asr import list_asr_models, load_wav_float32
from vsubflow.core.config import OVERLAY_PRESETS, ConfigStore
from vsubflow.core.downloader import build_ytdlp_cmd, decode_process_line
from vsubflow.core.srt import (
    Cue,
    SubtitleIndex,
    format_short_time,
    format_timestamp,
    merge_bilingual,
    parse_srt,
    parse_srt_text,
    split_bilingual,
    write_srt,
)
from vsubflow.core.tools import discover_all, find_cuda_lib_dirs, register_cuda_dll_dirs
from vsubflow.core.translator import clean_translation_output, normalize_base_url
from vsubflow.ui.main_window import MainWindow, _BurnWorker
from vsubflow.ui.overlay import SubtitleOverlay, clamp_rect_to_screen
from vsubflow.ui.overlay_painter import SubtitlePainter
from vsubflow.ui.theme import apply_theme

_APP: QApplication | None = None


def get_app() -> QApplication:
    global _APP
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
        apply_theme("dark")
    _APP = inst
    return inst


class TestSRT(unittest.TestCase):
    def test_parse_and_roundtrip(self) -> None:
        raw = (
            "1\n00:00:01,250 --> 00:00:03,500\nこんにちは\n\n"
            "2\n00:00:04,000 --> 00:00:06,800\n你好世界\nHello world\n"
        )
        cues = parse_srt_text(raw)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0].start, 1.25, places=3)
        self.assertEqual(split_bilingual(cues[1].text), ("你好世界", "Hello world"))
        self.assertEqual(format_timestamp(3661.05), "01:01:01,050")
        self.assertEqual(format_short_time(125), "02:05")

        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            p = Path(td) / "out.srt"
            write_srt(p, cues)
            reloaded = parse_srt(p)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded[0].text, "こんにちは")

    def test_merge_bilingual_and_index_lookup(self) -> None:
        raw = [Cue(0.0, 2.0, "おはよう"), Cue(3.0, 5.0, "ありがとう")]
        zh = [Cue(0.0, 2.0, "早上好"), Cue(3.0, 5.0, "谢谢")]
        merged = merge_bilingual(raw, zh)
        self.assertEqual(merged[0].text, "早上好\nおはよう")

        idx = SubtitleIndex(merged)
        cur, nxt, i = idx.text_at(1.0)
        self.assertEqual(i, 0)
        self.assertIn("早上好", cur)
        self.assertIn("谢谢", nxt)

        # Between cues -> empty cur, upcoming next
        cur2, nxt2, i2 = idx.text_at(2.5)
        self.assertEqual(cur2, "")
        self.assertEqual(i2, -1)
        self.assertIn("谢谢", nxt2)

        # With positive offset (+1000ms shifts cues later by 1s)
        cur3, _nxt3, i3 = idx.text_at(0.5, offset_ms=1000)
        self.assertEqual(i3, -1)
        self.assertEqual(cur3, "")


class TestConfigAndTools(unittest.TestCase):
    def test_config_persistence(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            cfg_file = Path(td) / "config.json"
            store = ConfigStore(cfg_file)
            store.update_overlay({"fontSize": 42, "nextPos": "right"})
            reloaded = ConfigStore(cfg_file)
            self.assertEqual(reloaded.overlay["fontSize"], 42)
            self.assertEqual(reloaded.overlay["nextPos"], "right")

    def test_tool_and_whisper_discovery(self) -> None:
        from vsubflow.core.config import DATA_DIR

        found = discover_all()
        for key in ("ffmpeg", "ytdlp", "llama_server", "galtransl_model"):
            self.assertIn(key, found)
            if found[key]:
                self.assertTrue(Path(found[key]).is_file(), f"Discovered {key} path missing: {found[key]}")

        models = {m["key"]: m for m in list_asr_models()}
        self.assertEqual(set(models.keys()), {"base", "small", "medium", "large-v3-turbo"})

        # Strict assertions when running on a configured local dev machine with local_paths.json
        if (DATA_DIR / "local_paths.json").is_file():
            self.assertTrue(found["ffmpeg"], "ffmpeg should be auto-discovered")
            self.assertTrue(found["ytdlp"], "yt-dlp should be auto-discovered")
            self.assertTrue(found["llama_server"], "llama-server should be auto-discovered")
            self.assertTrue(found["galtransl_model"], "GalTransl gguf should be auto-discovered")
            self.assertTrue(models["small"]["installed"], "local faster-whisper-small should be detected")
            self.assertFalse(models["base"]["installed"], "incomplete/empty base cache must not be falsely flagged installed")
            cuda_dirs = find_cuda_lib_dirs()
            self.assertTrue(cuda_dirs, "local CUDA 12 DLL directory should be auto-discovered")
            self.assertTrue(register_cuda_dll_dirs())
        else:
            # Clean CI runner: functions must return gracefully without raising
            self.assertIsInstance(find_cuda_lib_dirs(), list)
            self.assertIsInstance(register_cuda_dll_dirs(), list)

    def test_wav_loader_and_ytdlp_cookies(self) -> None:
        import wave
        import numpy as np
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            wp = Path(td) / "tone.wav"
            samples = (np.sin(np.linspace(0, 100, 1600)) * 10000).astype(np.int16)
            with wave.open(str(wp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(samples.tobytes())
            arr = load_wav_float32(wp)
            self.assertEqual(arr.dtype, np.float32)
            self.assertEqual(arr.shape, (1600,))

        cmd_no_ck = build_ytdlp_cmd("https://example.com/v", "%(title)s.%(ext)s", "yt-dlp", cookies_browser="none")
        self.assertNotIn("--cookies-from-browser", cmd_no_ck)
        cmd_edge = build_ytdlp_cmd("https://example.com/v", "%(title)s.%(ext)s", "yt-dlp", cookies_browser="edge")
        self.assertIn("--cookies-from-browser", cmd_edge)
        self.assertIn("edge", cmd_edge)

        bw = _BurnWorker("a.mp4", "b.srt", "c.mp4", "ffmpeg", soft_sub=True)
        self.assertFalse(bw._cancel.is_set())
        bw.cancel()
        self.assertTrue(bw._cancel.is_set())

        sample = "【双语字幕】VSubFlow 语音识别与翻译测试 | 中文编码校验"
        self.assertEqual(decode_process_line((sample + "\r\n").encode("utf-8")), sample)
        self.assertEqual(decode_process_line((sample + "\r\n").encode("gb18030")), sample)
        self.assertNotIn("\ufffd", decode_process_line(sample.encode("gb18030")))


class TestTranslatorHelpers(unittest.TestCase):
    def test_clean_output_and_url_norm(self) -> None:
        raw = "```\n1. 第一句译文\n\n2、第二句译文\n3) 第三句译文\n```"
        self.assertEqual(clean_translation_output(raw), ["第一句译文", "第二句译文", "第三句译文"])
        self.assertEqual(normalize_base_url("https://api.deepseek.com/v1/chat/completions/"), "https://api.deepseek.com/v1")


class TestOverlayAndGUI(unittest.TestCase):
    def test_painter_all_layouts_and_states(self) -> None:
        get_app()
        cur = "测试主字幕内容\nテスト字幕テキスト"
        nxt = "下一句预览"
        for next_pos in ("bottom", "top", "left", "right"):
            for locked in (False, True):
                for bg_tr in (False, True):
                    style = {
                        "fontFamily": "Microsoft YaHei UI",
                        "fontWeight": "bold",
                        "fontSize": 30,
                        "nextScale": 72,
                        "color": "#FFFFFF",
                        "nextColor": "#C8CDD6",
                        "outlineColor": "#000000",
                        "outlineWidth": 3,
                        "shadow": 2,
                        "nextPos": next_pos,
                        "align": "center",
                        "lineGap": 8,
                        "width": 960,
                        "radius": 14,
                        "bgColor": "#090A0D",
                        "bgAlpha": 72,
                        "bgTransparent": bg_tr,
                        "showAccent": True,
                        "accentColor": "#E85D2A",
                        "showCur": True,
                        "showNext": True,
                        "showLock": True,
                    }
                    h = SubtitlePainter.measure_height(cur, nxt, style, 960, locked=locked)
                    self.assertGreaterEqual(h, 68)
                    self.assertLessEqual(h, 600)
                    img = QImage(960, h, QImage.Format.Format_ARGB32_Premultiplied)
                    img.fill(0)
                    p = QPainter(img)
                    res = SubtitlePainter.paint(p, QRectF(0, 0, 960, h), cur, nxt, style, locked=locked)
                    p.end()
                    self.assertFalse(res.lock_btn_rect.isEmpty())
                    # Verify image is not blank (check alpha channel > 0)
                    non_zero = any(img.pixelColor(x, y).alpha() > 0 for x in range(0, 960, 8) for y in range(0, h, 8))
                    self.assertTrue(non_zero, f"Blank render for pos={next_pos} locked={locked} tr={bg_tr}")

    def test_main_window_and_overlay_smoke(self) -> None:
        app = get_app()
        with tempfile.TemporaryDirectory(dir=str(DATA_TMP)) as td:
            store = ConfigStore(Path(td) / "config.json")
            win = MainWindow(cfg_store=store)

            # Switch across all 5 pages
            for page in (
                win.transcribe_page,
                win.player_page,
                win.overlay_page,
                win.model_page,
                win.settings_page,
                win.transcribe_page,
            ):
                win.switchTo(page)
                app.processEvents()

            # Apply all 4 overlay presets
            for name in OVERLAY_PRESETS:
                win.overlay_page.apply_preset(name)
                app.processEvents()

            # Clamp check
            r = clamp_rect_to_screen(-99999, -99999, 900, 120)
            self.assertGreaterEqual(r.width(), 320)
            self.assertGreaterEqual(r.height(), 68)

            # Shared SubtitleIndex + live edit sync + standalone overlay playback
            self.assertIs(win.overlay._index, win.player_page.index)
            win.player_page.index.set_cues([Cue(0.0, 5.0, "原始句"), Cue(6.0, 12.0, "第二句")])
            win.overlay.show_overlay()
            win.overlay.set_standalone_time(1.0)
            self.assertEqual(win.overlay._cur_text, "原始句")
            win.player_page.index.cues[0] = Cue(0.0, 5.0, "已修改句")
            win.player_page.cuesEdited.emit()
            win.overlay.sync_time(1.0)
            self.assertEqual(win.overlay._cur_text, "已修改句")

            win.overlay.start_standalone()
            self.assertTrue(win.overlay.is_standalone_playing)
            win.overlay.seek_standalone(6.0)
            self.assertEqual(win.overlay._cur_text, "第二句")
            win.overlay.pause_standalone()
            self.assertFalse(win.overlay.is_standalone_playing)

            # Real overlay toggle, SRT load, sync, lock/unlock
            clip_srt = ROOT / "data" / "work" / "clip60.srt"
            if clip_srt.is_file():
                cnt = win.player_page.load_srt(str(clip_srt))
                self.assertGreater(cnt, 0)
                win.overlay.sync_time(5.0)
            app.processEvents()
            self.assertTrue(win.overlay.isVisible())

            win.overlay.set_locked(True, emit=True)
            app.processEvents()
            self.assertTrue(win.overlay.is_locked)

            win.overlay.set_locked(False, emit=True)
            app.processEvents()
            self.assertFalse(win.overlay.is_locked)

            win.overlay.hide_overlay()
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
