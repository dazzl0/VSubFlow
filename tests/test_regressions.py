"""VSubFlow v0.2.1 stability regression tests (self-contained, no network/real models)."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
DATA_TMP = ROOT / "data" / "_tmp"
DATA_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(DATA_TMP)
os.environ["TEMP"] = str(DATA_TMP)
os.environ["TMPDIR"] = str(DATA_TMP)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPlainTextEdit

from vsubflow.core import ass_export, downloader, pipeline
from vsubflow.core.config import ConfigStore
from vsubflow.core.llama_service import LlamaService
from vsubflow.core.srt import Cue, parse_srt, split_bilingual, write_srt
from vsubflow.core.translator import clean_translation_output
from vsubflow.ui.export_dialog import ExportMediaDialog
from vsubflow.ui.main_window import MainWindow
from vsubflow.ui.pages.player_page import PlayerPage
from vsubflow.ui.pages.transcribe_page import TranscribePage

FF = shutil.which("ffmpeg")


def _ff(*args: object) -> bytes:
    assert FF is not None
    return subprocess.check_output(
        [FF, "-v", "error", "-nostdin", *[str(a) for a in args]],
        timeout=25,
    )


def _ff_probe_streams(path: Path) -> str:
    assert FF is not None
    proc = subprocess.run(
        [FF, "-hide_banner", "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=15,
        check=False,
    )
    return proc.stdout.decode("utf-8", errors="replace")


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


class TestVSubFlowRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _get_app()

    def setUp(self) -> None:
        td = tempfile.TemporaryDirectory(dir=str(DATA_TMP))
        self.addCleanup(td.cleanup)
        self.p = Path(td.name)
        self.cfg = ConfigStore(self.p / "config.json")
        self.cfg.set("output_dir", str(self.p / "output"), autosave=False)
        self.cfg.set("cache_dir", str(self.p / "cache"), autosave=False)
        self.cfg.set("ffmpeg_path", FF or "", autosave=True)

    def _make_video(self, name: str = "base.mp4", with_audio: bool = True, audio_tracks: int = 1) -> Path:
        src = self.p / name
        args: list[object] = ["-y", "-f", "lavfi", "-i", "color=s=320x240:r=12:d=2"]
        if with_audio and audio_tracks >= 1:
            for i in range(audio_tracks):
                freq = 440 + i * 220
                args += ["-f", "lavfi", "-i", f"sine=f={freq}:r=44100:d=2"]
            args += ["-map", "0:v:0"]
            for i in range(audio_tracks):
                args += ["-map", f"{i + 1}:a:0"]
            args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", src]
        else:
            args += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", src]
        _ff(*args)
        return src

    def _pump(self, ms: int = 120) -> None:
        end = time.monotonic() + ms / 1000.0
        while time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)

    # ── P0-1: Export format switch, overwrite confirmation, atomic replace, same-path guard ──

    @unittest.skipUnless(FF, "ffmpeg unavailable")
    def test_format_switch_preserves_completed_video_and_exports_srt(self) -> None:
        out_dir = self.p / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_dir / "result.mp4"
        out_srt = out_dir / "result.srt"

        dlg = ExportMediaDialog(self.cfg, str(self._make_video()), [Cue(0.2, 1.2, "hello world")], {})
        self.addCleanup(dlg.close)
        dlg._radios["soft_mp4"].setChecked(True)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(out_mp4), "mp4")):
            dlg._browse_output()
        dlg._start_export()
        self.assertTrue(dlg._worker is not None and dlg._worker.wait(20000), dlg.status_label.text())
        self.app.processEvents()

        before_mp4 = out_mp4.read_bytes()
        self.assertEqual(before_mp4[4:8], b"ftyp")

        # Switch to SRT: extension MUST auto-sync even after manual browse
        dlg._radios["srt"].setChecked(True)
        self.app.processEvents()
        self.assertEqual(Path(dlg.path_edit.text()).resolve(), out_srt.resolve())

        # Actually perform the second export to SRT
        dlg._start_export()
        self.assertTrue(dlg._worker is not None and dlg._worker.wait(15000), dlg.status_label.text())
        self.app.processEvents()

        self.assertTrue(out_srt.is_file())
        self.assertIn("hello world", out_srt.read_text(encoding="utf-8"))
        self.assertEqual(out_mp4.read_bytes(), before_mp4, "Completed MP4 must be byte-for-byte untouched")

        # Manually typing a mismatched suffix must be rejected without touching MP4
        dlg.path_edit.setText(str(out_mp4))
        dlg._worker = None
        dlg._start_export()
        self.assertIsNone(dlg._worker)
        self.assertEqual(out_mp4.read_bytes(), before_mp4)

    def test_overwrite_refused_does_not_start_worker(self) -> None:
        existing = self.p / "keep.srt"
        sentinel = "KEEP ME SAFE\n"
        existing.write_text(sentinel, encoding="utf-8")

        dlg = ExportMediaDialog(self.cfg, "", [Cue(0.0, 1.0, "new text")], {})
        self.addCleanup(dlg.close)
        dlg._radios["srt"].setChecked(True)
        dlg.path_edit.setText(str(existing))

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as mock_q:
            dlg._start_export()
            mock_q.assert_called_once()

        self.assertIsNone(dlg._worker)
        self.assertEqual(existing.read_text(encoding="utf-8"), sentinel)

    @unittest.skipUnless(FF, "ffmpeg unavailable")
    def test_export_cancel_or_ffmpeg_failure_preserves_existing_target(self) -> None:
        sentinel = b"\x00\x00\x00\x18ftypSENTINEL_DATA_DO_NOT_TOUCH"
        target = self.p / "existing.mp4"
        target.write_bytes(sentinel)

        # (a) FFmpeg failure (bad/unreadable subtitle path or non-existent input)
        bad_video = self.p / "does_not_exist.mp4"
        sub = write_srt(self.p / "sub.srt", [Cue(0.1, 1.0, "hi")])
        with self.assertRaises(RuntimeError):
            downloader.burn_subtitles(bad_video, sub, target, FF, soft_sub=True)
        self.assertEqual(target.read_bytes(), sentinel)
        self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(".existing.")], [])

        # (b) Cancelled export
        src = self._make_video()
        cancel_ev = threading.Event()
        cancel_ev.set()
        with self.assertRaises(InterruptedError):
            downloader.burn_subtitles(src, sub, target, FF, soft_sub=True, cancel_event=cancel_ev)
        self.assertEqual(target.read_bytes(), sentinel)
        self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(".existing.")], [])

    @unittest.skipUnless(FF, "ffmpeg unavailable")
    def test_export_rejects_same_source_and_output_path(self) -> None:
        src = self._make_video("source.mp4")
        before = src.read_bytes()
        sub = write_srt(self.p / "sub.srt", [Cue(0.1, 1.0, "hi")])

        # Core functions reject same file directly
        with self.assertRaises(RuntimeError):
            downloader.burn_subtitles(src, sub, src, FF, soft_sub=True)
        self.assertEqual(src.read_bytes(), before)

        with self.assertRaises(RuntimeError):
            downloader.export_audio_video(src, sub, src, FF)
        self.assertEqual(src.read_bytes(), before)

        # Hardlink alias (samefile check)
        alias = self.p / "source_alias.mp4"
        try:
            os.link(src, alias)
        except OSError:
            alias = src
        with self.assertRaises(RuntimeError):
            downloader.burn_subtitles(src, sub, alias, FF, soft_sub=True)
        self.assertEqual(src.read_bytes(), before)

        # Dialog rejects same source & output path without starting worker
        dlg = ExportMediaDialog(self.cfg, str(src), [Cue(0.1, 1.0, "hi")], {})
        self.addCleanup(dlg.close)
        dlg._radios["soft_mp4"].setChecked(True)
        dlg.path_edit.setText(str(src))
        dlg._start_export()
        self.assertIsNone(dlg._worker)
        self.assertEqual(src.read_bytes(), before)

        # MainWindow._burn_video legacy entry rejects same source & output path
        win = MainWindow(cfg_store=self.cfg)
        self.addCleanup(win.close)
        # Name source so output_dir / f"{stem}-subbed.mp4" matches via alias or direct check
        src_in_out = self.cfg.output_dir() / "clip.mp4"
        shutil.copy2(src, src_in_out)
        win.cfg_store.set("burn_soft_sub", False, autosave=False)
        out_subbed = self.cfg.output_dir() / "clip-subbed.mp4"
        if out_subbed.exists():
            out_subbed.unlink()
        try:
            os.link(src_in_out, out_subbed)
        except OSError:
            shutil.copy2(src_in_out, out_subbed)
        with patch("vsubflow.ui.main_window.InfoBar") as mock_ib, \
             patch("vsubflow.ui.main_window.paths_refer_to_same_file", return_value=True):
            win._burn_video(str(src_in_out), str(sub))
            mock_ib.error.assert_called_once()
        self.assertIsNone(win._burn_worker)

    def test_atomic_replace_failure_preserves_target_and_no_success_signal(self) -> None:
        target = self.p / "locked.srt"
        sentinel = "ORIGINAL CONTENT\n"
        target.write_text(sentinel, encoding="utf-8")

        # Core write_srt atomic replace failure
        with patch("vsubflow.core.file_ops.os.replace", side_effect=PermissionError("file in use")):
            with self.assertRaises(RuntimeError):
                write_srt(target, [Cue(0.0, 1.0, "NEW CONTENT")])
        self.assertEqual(target.read_text(encoding="utf-8"), sentinel)
        leftovers = [f.name for f in self.p.iterdir() if f.name.startswith(".locked.")]
        self.assertEqual(leftovers, [])

        # Dialog worker emits failed (NOT finishedOk) when os.replace fails
        dlg = ExportMediaDialog(self.cfg, "", [Cue(0.0, 1.0, "NEW CONTENT")], {})
        self.addCleanup(dlg.close)
        dlg._radios["srt"].setChecked(True)
        dlg.path_edit.setText(str(target))
        ok_events: list[str] = []
        fail_events: list[str] = []

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
             patch("vsubflow.core.file_ops.os.replace", side_effect=PermissionError("locked by player")):
            dlg._start_export()
            self.assertIsNotNone(dlg._worker)
            dlg._worker.finishedOk.connect(ok_events.append)
            dlg._worker.failed.connect(fail_events.append)
            self.assertTrue(dlg._worker.wait(10000))
            self.app.processEvents()

        self.assertEqual(ok_events, [])
        self.assertTrue(fail_events or "失败" in dlg.status_label.text() or "占用" in dlg.status_label.text())
        self.assertEqual(target.read_text(encoding="utf-8"), sentinel)

        # FFmpeg burn atomic replace failure
        if FF:
            src = self._make_video("src_lock.mp4")
            mp4_target = self.p / "locked.mp4"
            mp4_sentinel = b"\x00\x00\x00\x18ftypLOCKED_MP4"
            mp4_target.write_bytes(mp4_sentinel)
            sub = write_srt(self.p / "sub2.srt", [Cue(0.1, 1.0, "hi")])
            with patch("vsubflow.core.file_ops.os.replace", side_effect=PermissionError("locked")):
                with self.assertRaises(RuntimeError):
                    downloader.burn_subtitles(src, sub, mp4_target, FF, soft_sub=True)
            self.assertEqual(mp4_target.read_bytes(), mp4_sentinel)
            self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(".locked.")], [])

    # ── P1-1: Explicit FFmpeg stream mapping ──

    @unittest.skipUnless(FF, "ffmpeg unavailable")
    def test_soft_mux_replaces_existing_subtitle_stream_and_audio_variants(self) -> None:
        src = self._make_video("with_audio.mp4", with_audio=True, audio_tracks=1)
        for text in ("ORIGINAL", "CORRECTED"):
            sub = write_srt(self.p / f"{text}.srt", [Cue(0.2, 1.2, text)])
            src = downloader.burn_subtitles(src, sub, self.p / f"{text}.mp4", FF, soft_sub=True)
            extracted = _ff("-i", src, "-map", "0:s:0", "-f", "srt", "-").decode("utf-8", errors="replace")
            self.assertIn(text, extracted)
            if text == "CORRECTED":
                self.assertNotIn("ORIGINAL", extracted)
            probe_txt = _ff_probe_streams(src)
            self.assertEqual(len(re.findall(r"Stream #\d+:\d+.*Subtitle:", probe_txt)), 1)

        # No-audio video: both soft and hard burn succeed
        no_audio = self._make_video("no_audio.mp4", with_audio=False)
        sub_na = write_srt(self.p / "na.srt", [Cue(0.2, 1.2, "SILENT_OK")])
        out_na_soft = downloader.burn_subtitles(no_audio, sub_na, self.p / "na_soft.mp4", FF, soft_sub=True)
        extracted_na = _ff("-i", out_na_soft, "-map", "0:s:0", "-f", "srt", "-").decode("utf-8", errors="replace")
        self.assertIn("SILENT_OK", extracted_na)
        out_na_hard = downloader.burn_subtitles(no_audio, sub_na, self.p / "na_hard.mp4", FF, soft_sub=False)
        self.assertTrue(out_na_hard.is_file() and out_na_hard.stat().st_size > 1000)

        # Multi-audio video: soft mux succeeds and preserves audio stream(s) + new sub
        multi_a = self._make_video("multi_audio.mp4", with_audio=True, audio_tracks=2)
        sub_ma = write_srt(self.p / "ma.srt", [Cue(0.2, 1.2, "MULTI_AUDIO_OK")])
        out_ma = downloader.burn_subtitles(multi_a, sub_ma, self.p / "ma_soft.mp4", FF, soft_sub=True)
        extracted_ma = _ff("-i", out_ma, "-map", "0:s:0", "-f", "srt", "-").decode("utf-8", errors="replace")
        self.assertIn("MULTI_AUDIO_OK", extracted_ma)
        self.assertIn("Audio:", _ff_probe_streams(out_ma))

    # ── P0-2: Task ID & isolated output directories, legacy history, translation failure ──

    def test_distinct_tasks_same_filename_and_same_second_keep_distinct_subtitles(self) -> None:
        errors: list[str] = []
        results: list[pipeline.TaskResult] = []
        for name in ("first", "second"):
            clip = self.p / name / "clip.wav"
            clip.parent.mkdir(parents=True, exist_ok=True)
            clip.write_bytes(b"RIFF")
            worker = pipeline.TranscribeWorker(str(clip), self.cfg, None, "ja", "small", "raw-only")
            worker.failed.connect(errors.append)
            worker.finishedOk.connect(results.append)
            with patch.object(pipeline, "extract_audio_wav", return_value=(self.p / "mock.wav", 2.0)), \
                 patch.object(pipeline, "transcribe_audio", return_value=[Cue(0.0, 1.0, name)]):
                worker.run()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertNotEqual(Path(results[0].output_dir).resolve(), Path(results[1].output_dir).resolve())
        self.assertNotEqual(results[0].raw_srt, results[1].raw_srt)

        # Verify task_id format (>=8 hex) and task.json metadata safety
        for res in results:
            out_dir = Path(res.output_dir)
            self.assertRegex(out_dir.name, r"_[0-9]{8}_[0-9]{6}_[0-9a-f]{8,}$")
            meta_file = out_dir / "task.json"
            self.assertTrue(meta_file.is_file())
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "completed")
            self.assertNotIn("api_key", meta)
            self.assertNotIn("providers", meta)

        history = {Path(r["media_path"]).parent.name: parse_srt(r["srt_path"])[0].text for r in self.cfg.recent_tasks()}
        self.assertEqual(history, {"first": "first", "second": "second"})

    def test_legacy_history_and_translation_failure_preserve_raw(self) -> None:
        # Legacy flat history entry (no task_id / output_dir)
        legacy_srt = write_srt(self.p / "output" / "old-zh.srt", [Cue(0.0, 1.0, "旧历史字幕")])
        self.cfg.set("recent_tasks", [{
            "title": "旧任务",
            "media_path": str(self.p / "old.mp4"),
            "srt_path": str(legacy_srt),
            "timestamp": 1700000000,
        }], autosave=True)
        tp = TranscribePage(self.cfg)
        self.addCleanup(tp.close)
        tp.refresh_recent_tasks()
        self.assertEqual(self.cfg.recent_tasks()[0]["title"], "旧任务")
        self.assertEqual(parse_srt(self.cfg.recent_tasks()[0]["srt_path"])[0].text, "旧历史字幕")

        # Translation failure MUST preserve generated raw.srt and mark task.json as failed
        clip = self.p / "trans_fail" / "clip.wav"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"RIFF")
        self.cfg.set("providers", [{
            "id": "mock_p",
            "name": "Mock",
            "kind": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "sk-super-secret-do-not-leak",
            "model": "mock-model",
        }], autosave=False)
        self.cfg.set("active_provider_id", "mock_p", autosave=True)
        # Verify URL query sanitization helper strips signed tokens
        from vsubflow.core.task_store import sanitize_source_for_metadata
        sanitized = sanitize_source_for_metadata("https://user:pass@example.invalid/v?token=secret123#frag")
        self.assertEqual(sanitized, "https://example.invalid/v")
        self.assertNotIn("secret123", sanitized)
        self.assertNotIn("pass", sanitized)

        worker_local = pipeline.TranscribeWorker(str(clip), self.cfg, None, "ja", "small", "bilingual")
        errs: list[str] = []
        worker_local.failed.connect(errs.append)
        with patch.object(pipeline, "extract_audio_wav", return_value=(self.p / "mock.wav", 2.0)), \
             patch.object(pipeline, "transcribe_audio", return_value=[Cue(0.0, 1.0, "原文保留")]), \
             patch.object(pipeline, "translate_cues", side_effect=RuntimeError("mock translate crash")):
            worker_local.run()
        self.assertEqual(len(errs), 1)
        task_dirs = [d for d in (self.p / "output").iterdir() if d.is_dir()]
        self.assertEqual(len(task_dirs), 1)
        raw_files = list(task_dirs[0].glob("*-raw.srt"))
        self.assertEqual(len(raw_files), 1)
        self.assertEqual(parse_srt(raw_files[0])[0].text, "原文保留")
        meta = json.loads((task_dirs[0] / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "failed")
        self.assertNotIn("sk-super-secret-do-not-leak", json.dumps(meta))

    # ── P1-2: Strict download output ownership ──

    def test_download_video_and_audio_strict_ownership(self) -> None:
        # Verify CLI template & single --print after_move:filepath
        cmd_v = downloader.build_ytdlp_cmd("https://example.invalid/v", "%(title).80s_[%(id)s].%(ext)s", "yt-dlp")
        cmd_a = downloader.build_ytdlp_audio_cmd("https://example.invalid/a", "%(title).80s_[%(id)s].%(ext)s", "yt-dlp")
        self.assertEqual(cmd_v.count("--print"), 1)
        self.assertEqual(cmd_a.count("--print"), 1)
        self.assertIn("after_move:filepath", cmd_v)
        self.assertIn("after_move:filepath", cmd_a)

        # (a) Exit 0 with empty stdout while unrelated pre-existing media exists -> MUST raise
        dl_dir = self.p / "dl"
        dl_dir.mkdir(parents=True, exist_ok=True)
        old_mp4 = dl_dir / "unrelated.mp4"
        old_m4a = dl_dir / "unrelated.m4a"
        old_mp4.write_bytes(b"old")
        old_m4a.write_bytes(b"old")

        def _empty_proc(*_args: object, **_kwargs: object) -> MagicMock:
            proc = MagicMock(stdout=io.BytesIO(b""), returncode=0)
            proc.poll.return_value = 0
            return proc

        with patch.object(downloader.subprocess, "Popen", side_effect=_empty_proc):
            with self.assertRaises(RuntimeError):
                downloader.download_video("https://example.invalid/new", dl_dir, sys.executable)
            with self.assertRaises(RuntimeError):
                downloader.download_audio_only("https://example.invalid/new", dl_dir, sys.executable)

        # (b) Template passed to Popen contains [%(id)s] and valid reported path inside dl_dir succeeds
        real_new = dl_dir / "good_[abc].mp4"
        real_new.write_bytes(b"new video")
        seen_cmds: list[list[str]] = []

        def _good_proc(cmd: list[str], *_args: object, **_kwargs: object) -> MagicMock:
            seen_cmds.append(list(cmd))
            proc = MagicMock(stdout=io.BytesIO((str(real_new) + "\n").encode("utf-8")), returncode=0)
            proc.poll.return_value = 0
            return proc

        with patch.object(downloader.subprocess, "Popen", side_effect=_good_proc):
            got = downloader.download_video("https://example.invalid/ok", dl_dir, sys.executable)
        self.assertEqual(got.resolve(), real_new.resolve())
        self.assertTrue(any("[%(id)s]" in arg for arg in seen_cmds[0]))

        # (c) Reported path OUTSIDE dl_dir MUST raise
        outside = self.p / "outside.mp4"
        outside.write_bytes(b"escape")

        def _outside_proc(*_args: object, **_kwargs: object) -> MagicMock:
            proc = MagicMock(stdout=io.BytesIO((str(outside) + "\n").encode("utf-8")), returncode=0)
            proc.poll.return_value = 0
            return proc

        with patch.object(downloader.subprocess, "Popen", side_effect=_outside_proc):
            with self.assertRaises(RuntimeError):
                downloader.download_video("https://example.invalid/escape", dl_dir, sys.executable)

        # (d) Multiple newly created candidates without reported path -> MUST raise
        multi_dir = self.p / "dl_multi"
        multi_dir.mkdir(parents=True, exist_ok=True)

        def _multi_proc(*_args: object, **_kwargs: object) -> MagicMock:
            (multi_dir / "a.mp4").write_bytes(b"a")
            (multi_dir / "b.mp4").write_bytes(b"b")
            proc = MagicMock(stdout=io.BytesIO(b""), returncode=0)
            proc.poll.return_value = 0
            return proc

        with patch.object(downloader.subprocess, "Popen", side_effect=_multi_proc):
            with self.assertRaises(RuntimeError):
                downloader.download_video("https://example.invalid/multi", multi_dir, sys.executable)

        # (e) Download failure in TranscribeWorker must NOT record video_cache
        fail_url = "https://example.invalid/fail-cache?sig=secret"
        worker = pipeline.TranscribeWorker(fail_url, self.cfg, None, "ja", "small", "raw-only", media_mode="video")
        with patch.object(pipeline, "find_ytdlp", return_value=sys.executable), \
             patch.object(pipeline, "download_video", side_effect=RuntimeError("boom")):
            worker.run()
        self.assertIsNone(self.cfg.get_cached_video(fail_url))

    # ── P2-1: Legitimate zero config values ──

    def test_zero_value_configs_and_missing_defaults(self) -> None:
        # player_volume = 0 stays 0; missing defaults to 80
        self.cfg.set("player_volume", 0, autosave=True)
        p_zero = PlayerPage(ConfigStore(self.cfg.path))
        self.addCleanup(p_zero.close)
        self.assertEqual(p_zero.audio.volume(), 0.0)

        cfg_missing = ConfigStore(self.p / "cfg_missing.json")
        cfg_missing.data.pop("player_volume", None)
        cfg_missing.save()
        p_def = PlayerPage(ConfigStore(cfg_missing.path))
        self.addCleanup(p_def.close)
        self.assertAlmostEqual(p_def.audio.volume(), 0.8, places=2)

        # llama_gpu_layers = 0 stays "0"; missing defaults to "99"
        svc = LlamaService(port=18124)
        captured: list[list[str]] = []

        def _fake_popen(args: list[str], **_kwargs: object) -> MagicMock:
            captured.append(list(args))
            m = MagicMock()
            m.stdout = io.BytesIO(b"")
            m.poll.return_value = None
            m.returncode = 0
            return m

        with patch("vsubflow.core.llama_service.find_llama_server", return_value="llama-server.exe"), \
             patch("vsubflow.core.llama_service.find_galtransl_model", return_value="model.gguf"), \
             patch.object(svc, "probe", side_effect=[False, True, False, True]), \
             patch.object(svc, "fetch_model_id", return_value="galtransl"), \
             patch("vsubflow.core.llama_service.subprocess.Popen", side_effect=_fake_popen):
            ok1, _ = svc.start({"llama_gpu_layers": 0, "llama_ctx_size": 4096}, timeout_sec=1)
            svc.stop()
            ok2, _ = svc.start({}, timeout_sec=1)
            svc.stop()

        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0][captured[0].index("-ngl") + 1], "0")
        self.assertEqual(captured[0][captured[0].index("-c") + 1], "4096")
        self.assertEqual(captured[1][captured[1].index("-ngl") + 1], "99")
        self.assertEqual(captured[1][captured[1].index("-c") + 1], "8192")

    # ── P2-2: Inline cue editing keeps raw text separate from display ──

    def test_cue_inline_edit_preserves_slash_multiline_and_modes(self) -> None:
        page = PlayerPage(self.cfg)
        self.addCleanup(page.close)
        page.load_srt(str(write_srt(self.p / "sample.srt", [
            Cue(1.0, 2.0, "A / B"),
            Cue(3.0, 4.0, "第一行译文\nOriginal line"),
            Cue(5.0, 6.0, "[BGM] 音乐响起"),
        ])))

        # 1. Editing item text containing " / " keeps literal " / "
        it0 = page.cue_list.item(0)
        self.assertIsNotNone(it0)
        it0.setText(it0.text().replace("B", "C"))
        self.assertEqual(page.index.cues[0].text, "A / C")
        self.assertEqual(split_bilingual(page.index.cues[0].text), ("A / C", ""))

        # 2. Inline delegate multiline edit preserves real newline & literal slash
        delegate = page.cue_list.itemDelegate()
        idx1 = page.cue_list.model().index(1, 0)
        editor = delegate.createEditor(page.cue_list, None, idx1)
        self.assertIsInstance(editor, QPlainTextEdit)
        delegate.setEditorData(editor, idx1)
        self.assertEqual(editor.toPlainText(), "第一行译文\nOriginal line")
        editor.setPlainText("修改后译文 / 注释\nOriginal line")
        delegate.setModelData(editor, page.cue_list.model(), idx1)
        self.assertEqual(page.index.cues[1].text, "修改后译文 / 注释\nOriginal line")
        self.assertEqual(split_bilingual(page.index.cues[1].text), ("修改后译文 / 注释", "Original line"))

        # Check bilingual vs zh-only filtering
        self.assertEqual(ass_export.filter_cue_text(page.index.cues[0].text, "zh"), ("A / C", ""))
        self.assertEqual(ass_export.filter_cue_text(page.index.cues[1].text, "zh"), ("修改后译文 / 注释", ""))
        self.assertEqual(ass_export.filter_cue_text(page.index.cues[1].text, "both"), ("修改后译文 / 注释", "Original line"))

        # 3. Cue starting with [BGM] does not truncate at ']'
        it2 = page.cue_list.item(2)
        self.assertIsNotNone(it2)
        it2.setText("[BGM] 音乐渐弱")
        self.assertEqual(page.index.cues[2].text, "[BGM] 音乐渐弱")

        # 4. Empty edit preserves original text
        it0.setText("   ")
        self.assertEqual(page.index.cues[0].text, "A / C")

    # ── P1-3: Translation output cleaning preserves decimals/dates ──

    def test_translation_cleaning_preserves_decimals_dates_and_cleans_lists(self) -> None:
        self.assertEqual(clean_translation_output("1.5 倍速"), ["1.5 倍速"])
        self.assertEqual(clean_translation_output("3.14 米"), ["3.14 米"])
        self.assertEqual(clean_translation_output("12.25 开播"), ["12.25 开播"])
        self.assertEqual(clean_translation_output("2026.12.26"), ["2026.12.26"])
        self.assertEqual(
            clean_translation_output("3.14 米\n1.5 倍速\n12.25 开播"),
            ["3.14 米", "1.5 倍速", "12.25 开播"],
        )
        # Sequential mixed list starting from 1 MUST still be cleaned
        self.assertEqual(
            clean_translation_output("```\n1. 第一句译文\n\n2、第二句译文\n3) 第三句译文\n```"),
            ["第一句译文", "第二句译文", "第三句译文"],
        )
        # Non-1-based / non-sequential lines MUST be preserved
        self.assertEqual(clean_translation_output("2. 第二\n3. 第三"), ["2. 第二", "3. 第三"])
        # <think> tag cleanup still works
        self.assertEqual(clean_translation_output("<think>推理过程</think>\n1.5 倍速"), ["1.5 倍速"])

    # ── R1 (P0): Text subtitle export cancellation & commit-point semantics ──

    def test_text_export_cancel_commit_and_failure_semantics(self) -> None:
        from vsubflow.ui.export_dialog import _ExportWorker

        for fmt in ("srt", "ass", "lrc", "txt"):
            with self.subTest(fmt=fmt):
                # (1) Cancel before start
                dest = self.p / f"pre_{fmt}.{fmt}"
                dest.write_bytes(b"previous")
                w = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "new")], {}, str(dest), "", False)
                events: list[str] = []
                w.cancelled.connect(lambda: events.append("cancel"))
                w.finishedOk.connect(lambda _: events.append("ok"))
                w.failed.connect(lambda _: events.append("failed"))
                w.cancel()
                w.run()
                self.assertEqual(events, ["cancel"])
                self.assertEqual(dest.read_bytes(), b"previous")
                self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(f".pre_{fmt}.")], [])

                # (2) Cancel at first progress signal (before temp file created)
                dest2 = self.p / f"prog_{fmt}.{fmt}"
                dest2.write_bytes(b"previous")
                w2 = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "new")], {}, str(dest2), "", False)
                ev2: list[str] = []
                w2.cancelled.connect(lambda: ev2.append("cancel"))
                w2.finishedOk.connect(lambda _: ev2.append("ok"))
                w2.failed.connect(lambda _: ev2.append("failed"))
                w2.progressChanged.connect(lambda *_: w2.cancel())
                w2.run()
                self.assertEqual(ev2, ["cancel"])
                self.assertEqual(dest2.read_bytes(), b"previous")
                self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(f".prog_{fmt}.")], [])

                # (3) Cancel after temp file is written, BEFORE os.replace commit
                dest3 = self.p / f"mid_{fmt}.{fmt}"
                dest3.write_bytes(b"previous")
                w3 = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "new")], {}, str(dest3), "", False)
                ev3: list[str] = []
                w3.cancelled.connect(lambda: ev3.append("cancel"))
                w3.finishedOk.connect(lambda _: ev3.append("ok"))
                w3.failed.connect(lambda _: ev3.append("failed"))
                real_stat = Path.stat

                def _cancel_before_replace(path_obj: Path, *args: object, **kwargs: object):
                    res = real_stat(path_obj, *args, **kwargs)
                    if path_obj.name.startswith(f".mid_{fmt}."):
                        w3.cancel()
                    return res

                with patch.object(Path, "stat", _cancel_before_replace):
                    w3.run()
                self.assertEqual(ev3, ["cancel"])
                self.assertEqual(dest3.read_bytes(), b"previous")
                self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(f".mid_{fmt}.")], [])

                # (4) Late cancel AFTER os.replace commit -> must emit finishedOk ONLY
                dest4 = self.p / f"late_{fmt}.{fmt}"
                dest4.write_bytes(b"previous")
                w4 = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "committed")], {}, str(dest4), "", False)
                ev4: list[str] = []
                w4.cancelled.connect(lambda: ev4.append("cancel"))
                w4.finishedOk.connect(lambda _: ev4.append("ok"))
                w4.failed.connect(lambda _: ev4.append("failed"))
                real_replace = os.replace

                def _replace_then_cancel(src_p: Path, dst_p: Path) -> None:
                    real_replace(src_p, dst_p)
                    w4.cancel()

                with patch("vsubflow.core.file_ops.os.replace", side_effect=_replace_then_cancel):
                    w4.run()
                self.assertEqual(ev4, ["ok"])
                self.assertIn("committed", dest4.read_text(encoding="utf-8"))

                # (5) Replace failure -> single failed, target preserved, temp cleaned
                dest5 = self.p / f"err_{fmt}.{fmt}"
                dest5.write_bytes(b"previous")
                w5 = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "new")], {}, str(dest5), "", False)
                ev5: list[str] = []
                w5.cancelled.connect(lambda: ev5.append("cancel"))
                w5.finishedOk.connect(lambda _: ev5.append("ok"))
                w5.failed.connect(lambda _: ev5.append("failed"))
                with patch("vsubflow.core.file_ops.os.replace", side_effect=PermissionError("locked")):
                    w5.run()
                self.assertEqual(ev5, ["failed"])
                self.assertEqual(dest5.read_bytes(), b"previous")
                self.assertEqual([f.name for f in self.p.iterdir() if f.name.startswith(f".err_{fmt}.")], [])

                # (6) Normal success -> single finishedOk
                dest6 = self.p / f"ok_{fmt}.{fmt}"
                w6 = _ExportWorker(fmt, "", [Cue(0.0, 1.0, "hello")], {}, str(dest6), "", False)
                ev6: list[str] = []
                w6.cancelled.connect(lambda: ev6.append("cancel"))
                w6.finishedOk.connect(lambda _: ev6.append("ok"))
                w6.failed.connect(lambda _: ev6.append("failed"))
                w6.run()
                self.assertEqual(ev6, ["ok"])
                self.assertIn("hello", dest6.read_text(encoding="utf-8"))

        # Empty cues export must be rejected while save (allow_empty=True) remains allowed
        dest_empty = self.p / "empty.srt"
        dest_empty.write_bytes(b"keep")
        with self.assertRaises(RuntimeError):
            write_srt(dest_empty, [], allow_empty=False)
        self.assertEqual(dest_empty.read_bytes(), b"keep")
        write_srt(dest_empty, [], allow_empty=True)
        self.assertEqual(dest_empty.read_text(encoding="utf-8"), "")

    # ── R2 (P1): Error metadata redaction & controlled error classification ──

    def test_task_metadata_logs_and_signals_exclude_provider_detail(self) -> None:
        import httpx
        from vsubflow.core.translator import _raise_for_http_status

        marker = "SYNTHETIC_TEST_DETAIL_7042"
        src = self.p / "clip.wav"
        src.write_bytes(b"RIFF")
        w = pipeline.TranscribeWorker(str(src), self.cfg, None, "ja", "small", "bilingual")
        fails: list[str] = []
        logs: list[str] = []
        w.failed.connect(fails.append)
        w.logMessage.connect(logs.append)
        with patch.object(pipeline, "extract_audio_wav", return_value=(self.p / "tmp.wav", 1.0)), \
             patch.object(pipeline, "transcribe_audio", return_value=[Cue(0.0, 1.0, "原文保留")]), \
             patch.object(self.cfg, "get_provider", return_value={"kind": "openai_compat"}), \
             patch.object(pipeline, "translate_cues", side_effect=RuntimeError(
                 f"HTTP 403: https://example.invalid/q?signature={marker}"
             )):
            w.run()

        self.assertEqual(len(fails), 1)
        self.assertNotIn(marker, fails[0])
        self.assertNotIn(marker, "\n".join(logs))

        task_json_files = list((self.p / "output").glob("*/task.json"))
        self.assertEqual(len(task_json_files), 1)
        meta_text = task_json_files[0].read_text(encoding="utf-8")
        meta = json.loads(meta_text)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["error_stage"], "translate")
        self.assertEqual(meta["error_code"], "TRANSLATE_HTTP_403")
        self.assertNotIn(marker, meta_text)

        raw_files = list(task_json_files[0].parent.glob("*-raw.srt"))
        self.assertEqual(len(raw_files), 1)
        self.assertEqual(parse_srt(raw_files[0])[0].text, "原文保留")

        # _raise_for_http_status must never include raw response body
        for status_code in (401, 402, 403, 404, 500):
            resp = httpx.Response(status_code, text=f'{{"error":"{marker}"}}')
            with self.assertRaises(Exception) as ctx:
                _raise_for_http_status(resp)
            self.assertNotIn(marker, str(ctx.exception))

    # ── R3 (P1): Malformed URLs always emit exactly one sanitized failed signal ──

    def test_malformed_urls_emit_single_failed_signal_and_restore_ui(self) -> None:
        bad_urls = (
            "https://example.invalid:abc/clip",
            "https://example.invalid:99999/clip",
            "https://[::1/clip",
        )
        for bad_url in bad_urls:
            with self.subTest(url=bad_url):
                w = pipeline.TranscribeWorker(bad_url, self.cfg, None, "ja", "small", "raw-only")
                events: list[str] = []
                w.failed.connect(events.append)
                with patch.object(pipeline, "download_video") as mock_dl:
                    w.run()
                    mock_dl.assert_not_called()
                self.assertEqual(len(events), 1)
                self.assertIn("无效", events[0])

        # Verify MainWindow restores runnable state after malformed URL failure
        win = MainWindow(cfg_store=self.cfg)
        self.addCleanup(win.close)
        win._start_task({
            "source": "https://example.invalid:abc/clip",
            "language": "ja",
            "asr_model": "small",
            "output_mode": "raw-only",
            "extra_info": "",
            "reuse_video": True,
            "media_mode": "video",
        })
        deadline = time.monotonic() + 5.0
        while win._worker is not None and win._worker.isRunning() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self._pump(80)
        self.assertTrue(win.transcribe_page.btn_start.isEnabled())

    # ── R4 (P1): Mixed-codec multi-audio MKV selectively transcodes incompatible tracks ──

    @unittest.skipUnless(FF, "ffmpeg unavailable")
    def test_mixed_audio_codecs_selective_transcode_and_variants(self) -> None:
        def _run(*args: object) -> bytes:
            return _ff(*args)

        sub = write_srt(self.p / "r4.srt", [Cue(0.1, 0.9, "R4_SUB_OK")])

        # 1. No-audio MKV
        no_audio = self.p / "r4_no_audio.mkv"
        _run("-y", "-f", "lavfi", "-i", "color=d=1:s=320x240", "-an", "-c:v", "libx264", no_audio)
        for soft in (True, False):
            with self.subTest(case="no_audio", soft=soft):
                out = self.p / f"r4_na_{soft}.mp4"
                downloader.burn_subtitles(no_audio, sub, out, FF, soft_sub=soft)
                _run("-i", out, "-f", "null", "-")
                probe = _ff_probe_streams(out)
                self.assertEqual(len(re.findall(r"Stream #\d+:\d+.*Audio:", probe)), 0)
                if soft:
                    self.assertIn(b"R4_SUB_OK", _run("-i", out, "-map", "0:s:0", "-f", "srt", "-"))

        # 2. Dual AAC MKV (both copied losslessly)
        dual_aac = self.p / "r4_dual_aac.mkv"
        _run(
            "-y", "-f", "lavfi", "-i", "color=d=1:s=320x240",
            "-f", "lavfi", "-i", "anullsrc=d=1:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "1:a:0",
            "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "aac",
            "-disposition:a:0", "default", dual_aac,
        )
        for soft in (True, False):
            with self.subTest(case="dual_aac", soft=soft):
                out = self.p / f"r4_da_{soft}.mp4"
                logs: list[str] = []
                downloader.burn_subtitles(dual_aac, sub, out, FF, soft_sub=soft, on_log=logs.append)
                _run("-i", out, "-map", "0:v:0", "-map", "0:a:0", "-map", "0:a:1", "-f", "null", "-")
                probe = _ff_probe_streams(out)
                self.assertEqual(len(re.findall(r"Stream #\d+:\d+.*Audio:", probe)), 2)
                self.assertFalse(any("转码" in ln for ln in logs))
                if soft:
                    self.assertIn(b"R4_SUB_OK", _run("-i", out, "-map", "0:s:0", "-f", "srt", "-"))

        # 3. Default AAC + WavPack MKV (AAC copied, WavPack selectively transcoded to AAC)
        mixed = self.p / "r4_mixed.mkv"
        _run(
            "-y", "-f", "lavfi", "-i", "color=d=1:s=320x240",
            "-f", "lavfi", "-i", "anullsrc=d=1:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0", "-map", "1:a:0",
            "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "wavpack",
            "-disposition:a:0", "default", mixed,
        )
        for soft in (True, False):
            with self.subTest(case="aac_wavpack", soft=soft):
                out = self.p / f"r4_mx_{soft}.mp4"
                logs = []
                downloader.burn_subtitles(mixed, sub, out, FF, soft_sub=soft, on_log=logs.append)
                _run("-i", out, "-map", "0:v:0", "-map", "0:a:0", "-map", "0:a:1", "-f", "null", "-")
                probe = _ff_probe_streams(out)
                self.assertEqual(len(re.findall(r"Stream #\d+:\d+.*Audio:", probe)), 2)
                self.assertTrue(any("wavpack" in ln.lower() and "aac" in ln.lower() for ln in logs))
                if soft:
                    self.assertIn(b"R4_SUB_OK", _run("-i", out, "-map", "0:s:0", "-f", "srt", "-"))

    # ── R2 Round-3: Intermediate log redaction contract ──

    def test_audio_sniff_log_omits_query_but_request_keeps_it(self) -> None:
        from vsubflow.core import audio_scraper

        marker = "TEST_QUERY_8021"
        source = f"https://example.invalid/clip?signature={marker}"
        logs: list[str] = []
        w = pipeline.TranscribeWorker(source, self.cfg, None, "ja", "small", "raw-only", media_mode="audio")
        w.logMessage.connect(logs.append)
        with patch.object(pipeline, "find_ytdlp", return_value=""), \
             patch.object(pipeline, "sniff_web_audio", return_value=[]) as sniff:
            w.run()
        sniff.assert_called_once_with(source)
        self.assertFalse(any(marker in msg for msg in logs), "网页音频进度日志含原始查询参数")

        # Defense-in-depth: direct downloader & audio_scraper on_log omit query markers
        dl_logs: list[str] = []
        dl_dir = self.p / "dl_log_check"
        dl_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = dl_dir / "ok_[1].mp4"
        out_mp4.write_bytes(b"ok")

        def _proc_with_url(*_args: object, **_kwargs: object) -> MagicMock:
            body = f"GET https://example.invalid/v?token={marker}\n{out_mp4}\n".encode("utf-8")
            m = MagicMock(stdout=io.BytesIO(body), returncode=0)
            m.poll.return_value = 0
            return m

        with patch.object(downloader.subprocess, "Popen", side_effect=_proc_with_url):
            downloader.download_video(source, dl_dir, sys.executable, on_log=dl_logs.append)
        self.assertFalse(any(marker in msg for msg in dl_logs), "下载日志含原始查询参数")

        direct_logs: list[str] = []
        item = audio_scraper.WebAudioItem(
            url=f"https://example.invalid/a.mp3?token={marker}",
            title="sample",
            ext=".mp3",
            source_type="audio",
        )
        fake_resp = MagicMock()
        fake_resp.headers = {"content-type": "audio/mpeg", "content-length": "4"}
        fake_resp.iter_bytes.return_value = [b"ID3!"]
        fake_resp.raise_for_status.return_value = None
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False
        fake_client = MagicMock()
        fake_client.stream.return_value = fake_resp
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = False
        with patch.object(audio_scraper.httpx, "Client", return_value=fake_client):
            audio_scraper.download_direct_audio(item, dl_dir, on_log=direct_logs.append)
        self.assertFalse(any(marker in msg for msg in direct_logs), "直链音频下载日志含原始查询参数")

    def test_retry_log_omits_provider_detail_even_when_retry_succeeds(self) -> None:
        import httpx
        from vsubflow.core import translator

        marker = "TEST_DETAIL_8022"
        src = self.p / "sample.wav"
        src.write_bytes(b"RIFF")
        provider = {"kind": "openai_compat", "base_url": "https://example.invalid/v1", "model": "test"}
        replies = [
            httpx.Response(200, json={"error": {"message": marker}}),
            httpx.Response(200, json={"choices": [{"message": {"content": "译文"}}]}),
        ]
        logs: list[str] = []
        completed: list[pipeline.TaskResult] = []
        w = pipeline.TranscribeWorker(str(src), self.cfg, None, "ja", "small", "bilingual")
        w.logMessage.connect(logs.append)
        w.finishedOk.connect(completed.append)
        with patch.object(pipeline, "extract_audio_wav", return_value=(self.p / "mock.wav", 1.0)), \
             patch.object(pipeline, "transcribe_audio", return_value=[Cue(0.0, 1.0, "original")]), \
             patch.object(self.cfg, "get_provider", return_value=provider), \
             patch.object(translator, "_request_with_retry", side_effect=replies) as call:
            w.run()

        self.assertEqual(call.call_count, 2)
        self.assertEqual(len(completed), 1)
        self.assertEqual(parse_srt(completed[0].zh_srt)[0].text, "译文")
        self.assertFalse(any(marker in msg for msg in logs), "重试日志含供应商返回的错误详情")


if __name__ == "__main__":
    unittest.main(verbosity=2)
