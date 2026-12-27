"""Stage 2 tests: cancellation, thread safety, cache boundaries, redaction, and P2 fixes."""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from vsubflow.core import llama_service, pipeline, translator
from vsubflow.core.config import ConfigStore, get_active_task_ids
from vsubflow.core.glossary import Glossary, GlossaryEntry, match_glossary_for_texts
from vsubflow.core.srt import Cue
from vsubflow.core.translation_state import (
    CueTranslationRecord,
    STATUS_OK,
    STATUS_REVIEW,
    TranslationState,
    save_translation_state,
)
from vsubflow.ui.pages.transcribe_page import TranscribePage


class TestLifecycleAndSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_01_stalled_http_call_aborts_promptly_on_cancel(self) -> None:
        # Local loopback server that accepts the connection and stalls until closed
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        accepted = threading.Event()
        conns: list[socket.socket] = []

        def _serve() -> None:
            srv.settimeout(5.0)
            try:
                conn, _addr = srv.accept()
                conns.append(conn)
                accepted.set()
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                time.sleep(4.0)
            except OSError:
                pass
            finally:
                for c in conns:
                    try:
                        c.close()
                    except OSError:
                        pass
                try:
                    srv.close()
                except OSError:
                    pass

        t = threading.Thread(target=_serve, daemon=True)
        t.start()

        cancel = threading.Event()
        prov = {
            "kind": "openai_compat",
            "base_url": f"http://127.0.0.1:{port}/v1",
            "model": "test",
            "api_key": "",
        }
        err_holder: list[Exception] = []

        def _worker() -> None:
            try:
                translator._call_llm(
                    prov,
                    [{"role": "user", "content": "hi"}],
                    timeout=30.0,
                    cancel_event=cancel,
                )
            except Exception as exc:
                err_holder.append(exc)

        w = threading.Thread(target=_worker, daemon=True)
        t0 = time.monotonic()
        w.start()
        self.assertTrue(accepted.wait(3.0), "server did not accept connection")
        cancel.set()
        w.join(timeout=3.0)
        elapsed = time.monotonic() - t0

        self.assertFalse(w.is_alive(), "cancelled HTTP request hung past 3s")
        self.assertLess(elapsed, 2.5)
        self.assertEqual(len(err_holder), 1)
        self.assertIsInstance(err_holder[0], InterruptedError)

    def test_02_test_provider_and_fetch_models_redact_secrets(self) -> None:
        secret = "sk-SUPERSECRETPROBE123456"
        signed = "https://example.invalid/v1/models?token=SECRETTOKEN99"
        with mock.patch.object(
            translator,
            "_call_llm",
            side_effect=RuntimeError(f"bad auth {secret} at {signed}"),
        ):
            ok, msg = translator.test_provider({"kind": "openai_compat", "base_url": "https://example.invalid/v1"})
        self.assertFalse(ok)
        self.assertNotIn(secret, msg)
        self.assertNotIn("SECRETTOKEN99", msg)

        with mock.patch.object(
            translator,
            "_request_with_retry",
            side_effect=RuntimeError(f"probe failed {secret} at {signed}"),
        ):
            ok2, models2, msg2 = translator.fetch_models("https://example.invalid/v1", api_key=secret)
        self.assertFalse(ok2)
        self.assertEqual(models2, [])
        self.assertNotIn(secret, msg2)
        self.assertNotIn("SECRETTOKEN99", msg2)

    def test_03_llama_start_cancel_stops_process(self) -> None:
        svc = llama_service.LlamaService(port=18999)
        cancel = threading.Event()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.stdout = None
        fake_proc.stderr = None
        fake_proc.stdin = None

        def _cancel_soon() -> None:
            time.sleep(0.15)
            cancel.set()

        threading.Thread(target=_cancel_soon, daemon=True).start()
        with (
            mock.patch.object(svc, "probe", return_value=False),
            mock.patch.object(llama_service, "find_llama_server", return_value="C:/fake/llama-server.exe"),
            mock.patch.object(llama_service, "find_galtransl_model", return_value="C:/fake/model.gguf"),
            mock.patch.object(llama_service.subprocess, "Popen", return_value=fake_proc),
        ):
            ok, msg = svc.start({"llama_port": 18999}, timeout_sec=10, cancel_event=cancel)
        self.assertFalse(ok)
        self.assertIn("取消", msg)
        fake_proc.terminate.assert_called_once()

    def test_04_config_store_concurrent_writes_stay_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = ConfigStore(Path(td) / "config.json")
            errors: list[Exception] = []

            def _writer(tid: int) -> None:
                try:
                    for i in range(25):
                        cfg.set(f"k_{tid}_{i}", i, autosave=True)
                        cfg.add_recent_task({"task_id": f"{tid:04x}{i:04x}", "title": f"t-{tid}-{i}"}, autosave=True)
                        _ = cfg.recent_tasks()
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_writer, args=(n,)) for n in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15.0)
            self.assertEqual(errors, [])
            parsed = json.loads(cfg.path.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertEqual(len(parsed["recent_tasks"]), 15)

    def test_05_clear_media_cache_preserves_outputs_and_glossaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = ConfigStore(root / "config.json")
            out_dir = root / "output"
            cache_dir = root / "cache"
            out_dir.mkdir()
            cache_dir.mkdir()
            cfg.set("output_dir", str(out_dir))
            cfg.set("cache_dir", str(cache_dir))

            formal = out_dir / "keep.srt"
            formal.write_text("1\n00:00:00,000 --> 00:00:01,000\nkeep\n", encoding="utf-8")
            gl_file = cfg.glossaries_path()
            gl_file.write_text('{"schema_version":1,"glossaries":[]}', encoding="utf-8")
            cached = cache_dir / "dl.mp4"
            cached.write_bytes(b"mp4")
            done_dl = cache_dir / "downloads" / "deadbeef"
            done_dl.mkdir(parents=True)
            done_file = done_dl / "old.mp4"
            done_file.write_bytes(b"old")
            active_dl = cache_dir / "downloads" / "cafebabe"
            active_dl.mkdir(parents=True)
            active_file = active_dl / "running.mp4"
            active_file.write_bytes(b"run")
            date_note = cache_dir / "downloads" / "20261227" / "notes.txt"
            date_note.parent.mkdir(parents=True)
            date_note.write_text("user date folder", encoding="utf-8")
            unrelated = cache_dir / "other-project" / "notes.txt"
            unrelated.parent.mkdir()
            unrelated.write_text("not a VSubFlow file", encoding="utf-8")
            ckpt_file = cache_dir / "asr_checkpoints" / "x.json"
            ckpt_file.parent.mkdir()
            ckpt_file.write_text("{}", encoding="utf-8")
            cfg.remember_video("https://example.com/v", cached)
            cfg.remember_video("https://example.com/old", done_file)
            cfg.remember_video("https://example.com/active", active_file)

            # Active task present: refuse cleanup completely so reused/running media and indexes survive
            self.assertEqual(cfg.clear_media_cache(active_task_ids={"cafebabe"}), 0)
            self.assertTrue(cached.is_file())
            self.assertTrue(done_file.is_file())
            self.assertTrue(active_file.is_file())
            self.assertEqual(cfg.get_cached_video("https://example.com/v"), cached)
            self.assertEqual(cfg.get_cached_video("https://example.com/old"), done_file)
            self.assertEqual(cfg.get_cached_video("https://example.com/active"), active_file)
            self.assertTrue(date_note.is_file())
            self.assertTrue(unrelated.is_file())
            self.assertTrue(ckpt_file.is_file())
            self.assertTrue(formal.is_file())
            self.assertTrue(gl_file.is_file())

            # Idle cleanup: removes explicitly tracked files and now-empty parent download dirs only
            removed = cfg.clear_media_cache()
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(cached.exists())
            self.assertFalse(done_file.exists())
            self.assertFalse(done_dl.exists())
            self.assertFalse(active_file.exists())
            self.assertFalse(active_dl.exists())
            self.assertIsNone(cfg.get_cached_video("https://example.com/v"))
            self.assertIsNone(cfg.get_cached_video("https://example.com/old"))
            self.assertIsNone(cfg.get_cached_video("https://example.com/active"))
            # Unowned date-like dir, unrelated user files, checkpoints, formal outputs, and glossaries MUST survive
            self.assertTrue(date_note.is_file())
            self.assertTrue(unrelated.is_file())
            self.assertTrue(ckpt_file.is_file())
            self.assertTrue(formal.is_file())
            self.assertTrue(gl_file.is_file())

            # Safety guard: cache_dir == output_dir must NOT delete formal outputs
            cfg.set("cache_dir", str(out_dir))
            self.assertEqual(cfg.clear_media_cache(), 0)
            self.assertTrue(formal.is_file())

            # Safety guard: cache_dir INSIDE output_dir (reverse subdir) must NOT delete formal outputs
            sub_cache = out_dir / "task_subdir"
            sub_cache.mkdir()
            sub_formal = sub_cache / "formal-bilingual.srt"
            sub_formal.write_text("1\n00:00:00,000 --> 00:00:01,000\nkeep\n", encoding="utf-8")
            cfg.set("cache_dir", str(sub_cache))
            self.assertEqual(cfg.clear_media_cache(), 0)
            self.assertTrue(sub_formal.is_file())

            # Safety guard: cache_dir == config/glossaries dir must NOT delete config.json or glossaries.json
            cfg.set("cache_dir", str(root))
            self.assertEqual(cfg.clear_media_cache(), 0)
            self.assertTrue(gl_file.is_file())
            self.assertTrue(cfg.path.is_file())

    def test_06_glossary_single_kana_and_latin_case(self) -> None:
        g = Glossary(
            name="edge",
            enabled=True,
            entries=[
                GlossaryEntry(source="あ", target="啊"),
                GlossaryEntry(source="星", target="星"),
                GlossaryEntry(source="AI", target="人工智能"),
            ],
        )
        # Single hiragana must NOT match inside 'あした', single kanji still matches
        t1 = [e.target for e in match_glossary_for_texts(g, ["あした 星を見る"])]
        self.assertNotIn("啊", t1)
        self.assertIn("星", t1)
        # Standalone single hiragana separated by non-kana matches
        t2 = [e.target for e in match_glossary_for_texts(g, ["「あ」と言った"])]
        self.assertIn("啊", t2)
        # Case-insensitive Latin match with word boundaries
        t3 = [e.target for e in match_glossary_for_texts(g, ["this is ai generated"])]
        self.assertEqual(t3, ["人工智能"])
        t4 = [e.target for e in match_glossary_for_texts(g, ["please WAIT here"])]
        self.assertEqual(t4, [])

        # Unicode length-expanding chars (German ß, ligatures ﬁ/ﬂ, Turkish İ) must NEVER crash or misalign
        g_uni = Glossary(
            name="uni",
            enabled=True,
            entries=[
                GlossaryEntry(source="AI", target="人工智能"),
                GlossaryEntry(source="APEX", target="APEX英雄"),
                GlossaryEntry(source="Vチューバー", target="VTuber"),
            ],
        )
        r1 = [e.target for e in match_glossary_for_texts(g_uni, ["Straße, groß, Fuß AI"])]
        self.assertEqual(r1, ["人工智能"])
        r2 = [e.target for e in match_glossary_for_texts(g_uni, ["Große APEX ﬁlter İ"])]
        self.assertEqual(r2, ["APEX英雄"])
        r3 = [e.target for e in match_glossary_for_texts(g_uni, ["人気のvチューバー"])]
        self.assertEqual(r3, ["VTuber"])

    def test_09_non_sk_api_key_redacted_in_probe_errors(self) -> None:
        gemini_key = "AIzaSyD99887766554433221100abcdef"
        with mock.patch.object(
            translator,
            "_call_llm",
            side_effect=RuntimeError(f"Incorrect API key provided: {gemini_key}."),
        ):
            ok, msg = translator.test_provider({
                "kind": "openai_compat",
                "base_url": "https://example.invalid/v1",
                "api_key": gemini_key,
            })
        self.assertFalse(ok)
        self.assertNotIn(gemini_key, msg)
        self.assertIn("[REDACTED]", msg)

        with mock.patch.object(
            translator,
            "_request_with_retry",
            side_effect=RuntimeError(f"Incorrect API key provided: {gemini_key}."),
        ):
            ok2, _m, msg2 = translator.fetch_models("https://example.invalid/v1", api_key=gemini_key)
        self.assertFalse(ok2)
        self.assertNotIn(gemini_key, msg2)
        self.assertIn("[REDACTED]", msg2)

    def test_07_context_echo_p2_refinements(self) -> None:
        # Window has both same-source and different-source sharing translation '谢谢'
        ctx = [("ありがとう", "谢谢"), ("どうも", "谢谢")]
        self.assertFalse(translator._matches_context_echo("谢谢", "ありがとう", ctx, include_context_zh=True))
        # When include_context_zh=False, ctx_zh is NOT injected so must NOT trigger echo match
        self.assertFalse(translator._matches_context_echo("你好", "やあ", [("こんにちは", "你好")], include_context_zh=False))
        self.assertTrue(translator._matches_context_echo("こんにちは", "やあ", [("こんにちは", "你好")], include_context_zh=False))

        # id_tagged tail batch of size 1 skips redundant extra context retry
        calls = 0

        def _count_echo(_p, _m, **_kw):
            nonlocal calls
            calls += 1
            return "早安"

        cues = [Cue(0, 1, "おはよう"), Cue(1, 2, "元気？"), Cue(2, 3, "じゃあね")]
        with mock.patch.object(translator, "_call_llm", side_effect=_count_echo):
            # Give batch 1 valid output, then echo on cue 3
            def _seq(_p, messages, **_kw):
                nonlocal calls
                calls += 1
                u = messages[-1]["content"]
                if "おはよう" in u and "元気？" in u and "じゃあね" not in u:
                    return "[#1] 早安\n[#2] 你好吗"
                return "你好吗"

            calls = 0
            with mock.patch.object(translator, "_call_llm", side_effect=_seq):
                res = translator.translate_cues_detailed(
                    cues, {"name": "OpenAI", "kind": "openai_compat", "model": "gpt-4o-mini"},
                    batch_size=2, protocol="id_tagged", context_window=2,
                )
        self.assertEqual(res.failed_ids, [3])
        # 1 call for batch 1 + 2 attempts with ctx + 1 attempt without ctx = 4 total (not 5)
        self.assertEqual(calls, 4)

    def test_08_recent_task_badge_shows_review_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = ConfigStore(root / "config.json")
            tdir = root / "output" / "demo_task"
            tdir.mkdir(parents=True)
            st = TranslationState(
                task_id="abcd1234",
                task_type="srt_translate",
                cues=[
                    CueTranslationRecord(1, 0, 1, "a", "甲", STATUS_OK),
                    CueTranslationRecord(2, 1, 2, "b", "乙", STATUS_REVIEW),
                ],
            )
            save_translation_state(tdir / "translation_state.json", st)
            cfg.add_recent_task({
                "task_id": "abcd1234",
                "task_type": "srt_translate",
                "title": "review-demo",
                "output_dir": str(tdir),
                "srt_path": str(tdir / "bilingual.srt"),
                "cue_count": 2,
                "failed_cue_ids": [],
                "translation_status": "partial",
            })
            page = TranscribePage(cfg)
            try:
                labels = [lb.text() for lb in page.recent_section.findChildren(QLabel)]
                self.assertTrue(any("待复核1句" in t for t in labels), f"missing review badge in {labels}")
            finally:
                page.close()
                page.deleteLater()

    def test_10_unregistered_hex_like_download_dir_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            cfg = ConfigStore(root / "settings" / "config.json")
            cfg.set("output_dir", str(root / "out"))
            cfg.set("cache_dir", str(root / "cache"))
            cache = cfg.cache_dir().resolve()
            note = cache / "downloads" / "20261227" / "notes.txt"
            note.parent.mkdir(parents=True)
            note.write_text("not an app download", encoding="utf-8")
            cfg.clear_media_cache()
            self.assertTrue(note.exists(), "仅凭日期目录名就删除了未登记的文件")

    def test_11_active_worker_reusing_older_cached_media_blocks_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            cfg = ConfigStore(root / "settings" / "config.json")
            cfg.set("output_dir", str(root / "out"))
            cfg.set("cache_dir", str(root / "cache"))
            cache = cfg.cache_dir().resolve()
            url = "https://example.invalid/source"
            media = cache / "downloads" / "aabbccdd" / "clip.mp4"
            media.parent.mkdir(parents=True)
            media.write_bytes(b"old cached video")
            cfg.remember_video(url, media)
            observed: list[tuple[bool, bool, int, bool, bool]] = []

            def _at_extract(path, **_kw):
                active = get_active_task_ids()
                removed = cfg.clear_media_cache()
                observed.append((
                    path == media,
                    bool(active),
                    removed,
                    media.exists(),
                    cfg.get_cached_video(url) == media,
                ))
                raise InterruptedError("end of fixture")

            worker = pipeline.TranscribeWorker(url, cfg, None, "ja", "small", "raw-only", reuse_video=True)
            with (
                mock.patch.object(pipeline, "generate_task_id", return_value="11223344"),
                mock.patch.object(pipeline, "probe_media_info", return_value={"has_audio": True, "has_video": True}),
                mock.patch.object(pipeline, "download_video", side_effect=AssertionError("no network")),
                mock.patch.object(pipeline, "extract_audio_wav", side_effect=_at_extract),
            ):
                worker.run()
            self.assertEqual(observed, [(True, True, 0, True, True)])

    def test_12_idle_tracked_cache_and_empty_parent_are_cleared(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            cfg = ConfigStore(root / "settings" / "config.json")
            cfg.set("output_dir", str(root / "out"))
            cfg.set("cache_dir", str(root / "cache"))
            cache = cfg.cache_dir().resolve()

            idle = cache / "idle.mp4"
            idle.write_bytes(b"cached video")
            cfg.remember_video("https://example.invalid/idle", idle)

            empty_dl = cache / "downloads" / "deadbeef"
            empty_dl.mkdir(parents=True)
            tracked1 = empty_dl / "tracked.mp4"
            tracked1.write_bytes(b"tracked")
            cfg.remember_video("https://example.invalid/t1", tracked1)

            mixed_dl = cache / "downloads" / "feedface"
            mixed_dl.mkdir(parents=True)
            tracked2 = mixed_dl / "tracked2.mp4"
            tracked2.write_bytes(b"tracked2")
            untracked = mixed_dl / "keep.txt"
            untracked.write_text("user note", encoding="utf-8")
            cfg.remember_video("https://example.invalid/t2", tracked2)

            removed = cfg.clear_media_cache()
            self.assertEqual(removed, 3)
            self.assertFalse(idle.exists())
            self.assertFalse(tracked1.exists())
            self.assertFalse(empty_dl.exists())
            self.assertFalse(tracked2.exists())
            self.assertTrue(mixed_dl.is_dir())
            self.assertTrue(untracked.is_file())
            self.assertIsNone(cfg.get_cached_video("https://example.invalid/idle"))
            self.assertIsNone(cfg.get_cached_video("https://example.invalid/t1"))
            self.assertIsNone(cfg.get_cached_video("https://example.invalid/t2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
