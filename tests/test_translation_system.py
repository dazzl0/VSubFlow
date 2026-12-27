"""Offline regression & acceptance tests for VSubFlow translation system enhancements."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from vsubflow.core import file_ops, pipeline, translator
from vsubflow.core.config import ConfigStore
from vsubflow.core.glossary import (
    Glossary,
    GlossaryEntry,
    GlossaryStore,
    match_glossary_for_texts,
)
from vsubflow.core.srt import Cue, parse_srt, write_srt
from vsubflow.core.task_store import resolve_task_raw_srt
from vsubflow.core.translation_state import (
    STATUS_FAILED,
    STATUS_MANUAL,
    STATUS_OK,
    STATUS_REVIEW,
    load_translation_state,
    save_translation_state,
    state_path_for_srt,
)
from vsubflow.ui.main_window import MainWindow
from vsubflow.ui.pages.player_page import PlayerPage
from vsubflow.ui.pages.transcribe_page import TranscribePage


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_cfg(tmp_root: Path, *, provider: dict | None = None) -> ConfigStore:
    cfg_path = tmp_root / "config.json"
    out_dir = tmp_root / "output"
    cache_dir = tmp_root / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prov = provider or {
        "id": "openai_test",
        "name": "Test OpenAI",
        "kind": "openai_compat",
        "base_url": "https://api.example.invalid/v1",
        "api_key": "sk-TESTONLY000000000000",
        "model": "gpt-4o-mini",
    }
    data = {
        "output_dir": str(out_dir),
        "cache_dir": str(cache_dir),
        "active_provider_id": prov["id"],
        "providers": [prov],
        "recent_tasks": [],
    }
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return ConfigStore(cfg_path)


def _sample_cues() -> list[Cue]:
    return [
        Cue(start=1.25, end=3.50, text="こんにちは、リンネアです"),
        Cue(start=4.00, end=6.75, text="今日は3.14メートル歩いた"),
        Cue(start=7.10, end=9.80, text="またね、ほっちゃん！"),
    ]


class TestTranslationSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _ensure_qapp()

    def _run_worker(self, worker) -> dict:
        out: dict = {"done": None, "failed": None, "cancelled": False, "logs": []}
        worker.finishedOk.connect(lambda r: out.__setitem__("done", r))
        worker.failed.connect(lambda m: out.__setitem__("failed", m))
        worker.cancelled.connect(lambda: out.__setitem__("cancelled", True))
        worker.logMessage.connect(lambda m: out["logs"].append(m))
        worker.run()
        return out

    # 1. Direct SRT translation without source media
    def test_01_direct_srt_translate_without_source_media(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            ext_srt = root / "external.srt"
            write_srt(ext_srt, _sample_cues())

            def fake_llm(_prov, messages, **_kw):
                user = messages[-1]["content"]
                if "[#1]" in user:
                    return "[#1] 你好，我是凛涅娅\n[#2] 今天走了3.14米\n[#3] 再见，星酱！"
                return "你好，我是凛涅娅\n今天走了3.14米\n再见，星酱！"

            with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="srt_translate",
                    media_path="",
                )
                out = self._run_worker(w)

            self.assertIsNone(out["failed"], f"unexpected failure: {out['failed']}")
            self.assertFalse(out["cancelled"])
            res = out["done"]
            self.assertIsNotNone(res)
            self.assertEqual(res.video_path, "")
            self.assertEqual(res.task_type, "srt_translate")
            self.assertTrue(Path(res.raw_srt).is_file())
            self.assertTrue(Path(res.zh_srt).is_file())
            self.assertTrue(Path(res.bilingual_srt).is_file())
            self.assertTrue(Path(res.state_path).is_file())
            meta = json.loads((Path(res.output_dir) / "task.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["task_type"], "srt_translate")
            self.assertEqual(meta["translation_status"], "completed")
            self.assertEqual(meta["failed_cue_ids"], [])

    # 2. 0 calls to download, ffmpeg extract, and ASR
    def test_02_direct_srt_zero_download_ffmpeg_asr_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            ext_srt = root / "only_sub.srt"
            write_srt(ext_srt, _sample_cues())

            with (
                mock.patch.object(pipeline, "download_video", side_effect=AssertionError("must not download video")),
                mock.patch.object(pipeline, "download_audio_only", side_effect=AssertionError("must not download audio")),
                mock.patch.object(pipeline, "extract_audio_wav", side_effect=AssertionError("must not extract audio")),
                mock.patch.object(pipeline, "transcribe_audio", side_effect=AssertionError("must not run ASR")),
                mock.patch.object(
                    translator,
                    "_call_llm",
                    return_value="[#1] 你好\n[#2] 走了3.14米\n[#3] 再见",
                ),
            ):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="zh-only",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)
            self.assertIsNotNone(out["done"])
            self.assertEqual(out["done"].zh_srt, out["done"].primary_srt)
            self.assertEqual(out["done"].bilingual_srt, "")

    # 3. Preserve timestamps and original text
    def test_03_preserves_timestamps_and_original_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            orig = _sample_cues()
            ext_srt = root / "ts.srt"
            write_srt(ext_srt, orig)

            with mock.patch.object(
                translator,
                "_call_llm",
                return_value="[#1] 译文一\n[#2] 译文二 3.14 米\n[#3] 译文三",
            ):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)

            res = out["done"]
            raw_out = parse_srt(res.raw_srt)
            zh_out = parse_srt(res.zh_srt)
            bi_out = parse_srt(res.bilingual_srt)
            for i, src in enumerate(orig):
                self.assertAlmostEqual(raw_out[i].start, src.start, places=3)
                self.assertAlmostEqual(raw_out[i].end, src.end, places=3)
                self.assertEqual(raw_out[i].text, src.text)
                self.assertAlmostEqual(zh_out[i].start, src.start, places=3)
                self.assertAlmostEqual(bi_out[i].start, src.start, places=3)
                self.assertEqual(bi_out[i].text.split("\n")[1], src.text)

    # 4. Retranslation creates isolated dir and never overwrites old files / manual edits
    def test_04_retranslate_isolates_dir_and_preserves_manual_edits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            old_dir = cfg.output_dir() / "clip_20260101_000000_aaaa1111"
            old_dir.mkdir(parents=True)
            old_raw = write_srt(old_dir / "clip-raw.srt", _sample_cues())
            old_zh = write_srt(
                old_dir / "clip-zh.srt",
                [Cue(c.start, c.end, f"人工修改-{i}") for i, c in enumerate(_sample_cues(), 1)],
            )
            old_zh_bytes = old_zh.read_bytes()
            old_raw_bytes = old_raw.read_bytes()
            (old_dir / "task.json").write_text(
                json.dumps({"task_id": "aaaa1111", "outputs": {"raw_srt": old_raw.name}}, ensure_ascii=False),
                encoding="utf-8",
            )
            resolved = resolve_task_raw_srt({"output_dir": str(old_dir), "task_id": "aaaa1111"})
            self.assertEqual(resolved, old_raw)

            with mock.patch.object(
                translator,
                "_call_llm",
                return_value="[#1] 新译文1\n[#2] 新译文2\n[#3] 新译文3",
            ):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(resolved),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="retranslate",
                    parent_task_id="aaaa1111",
                )
                out = self._run_worker(w)

            res = out["done"]
            self.assertIsNotNone(res)
            self.assertNotEqual(Path(res.output_dir).resolve(), old_dir.resolve())
            self.assertEqual(res.parent_task_id, "aaaa1111")
            self.assertEqual(old_zh.read_bytes(), old_zh_bytes)
            self.assertEqual(old_raw.read_bytes(), old_raw_bytes)

    # 5. Missing raw SRT in history task errors explicitly without guessing sibling files
    def test_05_missing_raw_srt_errors_without_guessing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            legacy_dir = cfg.output_dir()
            # Sibling file exists, but history entry omits raw_srt & task.json
            write_srt(legacy_dir / "clip-raw.srt", _sample_cues())
            entry = {
                "title": "clip",
                "output_dir": str(legacy_dir),
                "srt_path": str(legacy_dir / "clip-zh.srt"),
                "output_mode": "bilingual",
            }
            self.assertIsNone(resolve_task_raw_srt(entry))

            w = pipeline.RetranslateWorker(
                raw_srt_path="",
                cfg_store=cfg,
                llama_service=None,
                task_type="retranslate",
            )
            out = self._run_worker(w)
            self.assertIsNone(out["done"])
            self.assertIn("未找到原文字幕", out["failed"] or "")

    # 6. Shuffled IDs reordered accurately by ID
    def test_06_id_tagged_shuffled_order_reordered(self) -> None:
        cues = _sample_cues()
        prov = {"name": "Mock", "kind": "openai_compat", "model": "gpt-4o-mini"}
        with mock.patch.object(
            translator,
            "_call_llm",
            return_value="[#3] 第三句译文\n[#1] 第一句译文\n[#2] 第二句译文",
        ):
            res = translator.translate_cues_detailed(cues, prov, protocol="id_tagged", context_window=0)
        self.assertEqual(res.protocol, "id_tagged")
        self.assertEqual(res.failed_count, 0)
        self.assertEqual(res.failed_ids, [])
        self.assertEqual([c.text for c in res.cues], ["第一句译文", "第二句译文", "第三句译文"])

    # 7. Missing, duplicate, unknown, empty IDs handling
    def test_07_id_tagged_missing_duplicate_unknown_empty(self) -> None:
        parsed = translator.parse_id_tagged_output(
            "[#99] 幻觉上下文\n[#1] 第一句\n[#1] 重复第一句\n[#2]   \n",
            expected_ids=[1, 2, 3],
        )
        self.assertEqual(parsed.unknown_ids, [99])
        self.assertEqual(parsed.duplicate_ids, [1])
        self.assertEqual(parsed.empty_ids, [2])
        self.assertEqual(parsed.missing_ids, [3])
        # Duplicate IDs are strictly rejected rather than silently picking one
        self.assertEqual(parsed.translations, {})

        cues = _sample_cues()
        prov = {"name": "Mock", "kind": "openai_compat", "model": "gpt-4o-mini"}
        calls: list[str] = []

        def fake_llm(_p, messages, **_kw):
            u = messages[-1]["content"]
            calls.append(u)
            if len(calls) == 1:
                return "[#99] 误返回上文\n[#1] 第一句\n[#1] 重复\n[#2] \n"
            # Retry asks only for bad IDs (1, 2, 3); recover 1 and 2, keep 3 failing
            if len(calls) == 2:
                return "[#1] 第一句修复\n[#2] 第二句修复"
            raise RuntimeError("HTTP 500 still bad")

        with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
            res = translator.translate_cues_detailed(cues, prov, protocol="id_tagged", context_window=0)

        self.assertEqual(res.cues[0].text, "第一句修复")
        self.assertEqual(res.cues[1].text, "第二句修复")
        self.assertEqual(res.cues[2].text, cues[2].text)  # fallback to original
        self.assertEqual(res.failed_ids, [3])
        self.assertEqual(res.cue_statuses[1], STATUS_OK)
        self.assertEqual(res.cue_statuses[2], STATUS_OK)
        self.assertEqual(res.cue_statuses[3], STATUS_FAILED)
        self.assertGreaterEqual(len(calls), 2)
        self.assertIn("[#1]", calls[1])
        self.assertIn("[#2]", calls[1])
        self.assertIn("[#3]", calls[1])

    # 8. Failed cue status saved & reloaded in PlayerPage
    def test_08_failed_cue_status_persisted_and_reloaded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            ext_srt = root / "part_fail.srt"
            write_srt(ext_srt, _sample_cues())

            def fake_llm(_p, messages, **_kw):
                u = messages[-1]["content"]
                if "[#1]" in u and "[#3]" in u:
                    return "[#1] 译文一\n[#3] 译文三"
                raise RuntimeError("HTTP 500 boom")

            with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)

            res = out["done"]
            self.assertEqual(res.failed_cue_ids, [2])
            self.assertEqual(res.translation_status, "partial")
            meta = json.loads((Path(res.output_dir) / "task.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["failed_cue_ids"], [2])
            self.assertEqual(meta["translation_status"], "partial")

            player = PlayerPage(cfg)
            try:
                cnt = player.load_srt(res.primary_srt)
                self.assertEqual(cnt, 3)
                self.assertEqual(player._failed_cue_ids(), [2])
                self.assertTrue(player.btn_retranslate_failed.isEnabled())
                player.btn_filter_failed.setChecked(True)
                self.assertTrue(player.cue_list.item(0).isHidden())
                self.assertFalse(player.cue_list.item(1).isHidden())
                self.assertTrue(player.cue_list.item(2).isHidden())
            finally:
                player.close()
                player.deleteLater()

    # 9. Partial retranslation preserves untouched cues, protects manual edits, syncs overlay
    def test_09_partial_retranslate_protects_manual_and_syncs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            ext_srt = root / "partial.srt"
            cues = _sample_cues()
            write_srt(ext_srt, cues)

            def first_llm(_p, messages, **_kw):
                u = messages[-1]["content"]
                if "[#1]" in u and "[#2]" in u:
                    return "[#1] 译文一\n[#3] 译文三"
                raise RuntimeError("HTTP 503 temp")

            with mock.patch.object(translator, "_call_llm", side_effect=first_llm):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)

            res = out["done"]
            player = PlayerPage(cfg)
            edited_hits: list[int] = []
            partial_reqs: list[dict] = []
            player.cuesEdited.connect(lambda: edited_hits.append(1))
            player.partialRetranslateRequested.connect(partial_reqs.append)
            try:
                player.load_srt(res.primary_srt)
                # Simulate user manually editing cue #1 and explicitly saving it
                player.cue_list.item(0).setText(f"[00:01]  人工定稿\n{cues[0].text}")
                self.assertEqual(player._cue_statuses[1], STATUS_MANUAL)
                player._save_srt()

                # Bulk retranslate failed -> only cue #2, never touches manual #1
                player._request_retranslate_failed()
                self.assertEqual(len(partial_reqs), 1)
                self.assertEqual(partial_reqs[0]["target_ids"], [2])

                # Apply partial retranslation result for cue #2
                before_edit_hits = len(edited_hits)
                player.apply_partial_retranslation({
                    "updated_zh": {2: "今天走了3.14米（重译）"},
                    "statuses": {2: STATUS_OK},
                    "failed_ids": [],
                    "translation_model": "Mock",
                    "translation_protocol": "id_tagged",
                })
                self.assertGreater(len(edited_hits), before_edit_hits)
                self.assertTrue(player.index.cues[0].text.startswith("人工定稿"))
                self.assertTrue(player.index.cues[1].text.startswith("今天走了3.14米（重译）"))
                self.assertTrue(player.index.cues[2].text.startswith("译文三"))
                self.assertAlmostEqual(player.index.cues[1].start, cues[1].start, places=3)
                self.assertEqual(player._failed_cue_ids(), [])

                # Reload state from disk to verify persistence
                reloaded = load_translation_state(res.primary_srt)
                self.assertIsNotNone(reloaded)
                self.assertEqual(reloaded.cues[0].status, STATUS_MANUAL)
                self.assertEqual(reloaded.cues[1].status, STATUS_OK)
                self.assertEqual(reloaded.failed_cue_ids, [])

                # Single cue retranslate on manual cue #1 asks confirmation (No -> abort)
                player.cue_list.setCurrentRow(0)
                with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No) as qmock:
                    player._request_retranslate_current()
                qmock.assert_called_once()
                self.assertEqual(len(partial_reqs), 1)

                # Confirm Yes -> emits request for [1]
                with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    player._request_retranslate_current()
                self.assertEqual(len(partial_reqs), 2)
                self.assertEqual(partial_reqs[1]["target_ids"], [1])
            finally:
                player.close()
                player.deleteLater()

    # 10. GalTransl / Sakura auto-selects legacy line-by-line protocol
    def test_10_galtransl_sakura_legacy_protocol_compat(self) -> None:
        self.assertEqual(
            translator.select_translation_protocol({"kind": "local", "model": "galtransl"}, "auto"),
            "line_legacy",
        )
        self.assertEqual(
            translator.select_translation_protocol({"kind": "openai_compat", "model": "Sakura-14B-Qwen2"}, "auto"),
            "line_legacy",
        )
        self.assertEqual(
            translator.select_translation_protocol({"kind": "openai_compat", "model": "gpt-4o-mini"}, "auto"),
            "id_tagged",
        )
        self.assertEqual(
            translator.select_translation_protocol({"kind": "local", "model": "galtransl"}, "id_tagged"),
            "id_tagged",
        )

        cues = _sample_cues()
        prov = {"name": "GalTransl", "kind": "local", "model": "galtransl-7b"}
        with mock.patch.object(
            translator,
            "_call_llm",
            return_value="你好，凛涅娅\n3.14 米\n再见啦",
        ):
            res = translator.translate_cues_detailed(cues, prov, protocol="auto", context_window=0)
        self.assertEqual(res.protocol, "line_legacy")
        self.assertEqual(res.failed_count, 0)
        self.assertEqual(res.cues[1].text, "3.14 米")

    # 11. Glossary longest-first masking, boundaries, kana folding, alias matching
    def test_11_glossary_matching_and_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = GlossaryStore(root / "glossaries.json")
            g = Glossary(
                name="测试主播表",
                streamer="星川",
                entries=[
                    GlossaryEntry(source="リン", target="凛", category="nickname"),
                    GlossaryEntry(source="リンネア", target="凛涅娅", category="streamer", aliases=["りんなえ", "ほっちゃん"]),
                    GlossaryEntry(source="AI", target="人工智能", category="term"),
                    GlossaryEntry(source="ホロライブ", target="Hololive", category="term", aliases=["ほろらいぶ"]),
                ],
            )
            store.upsert(g, autosave=True)
            exp = root / "export.json"
            store.export_glossary_json(g.id, exp)
            imported = store.import_glossary_json(exp, autosave=True)
            self.assertNotEqual(imported.id, g.id)
            self.assertEqual(len(imported.entries), 4)

            # Longest-first: リンネア suppresses リン
            matched = match_glossary_for_texts(g, ["こんにちは、リンネアです"])
            self.assertEqual([e.target for e in matched], ["凛涅娅"])

            # Short katakana boundary: リン must not match inside トリンケット
            self.assertEqual(match_glossary_for_texts(g, ["トリンケットを拾った"]), [])

            # Latin word boundary: AI must not match inside WAIT
            self.assertEqual(match_glossary_for_texts(g, ["Please WAIT here"]), [])

            # Half-width katakana + alias + hiragana folding
            m_half = match_glossary_for_texts(g, ["ﾘﾝﾈｱさん大好き"])
            self.assertEqual([e.target for e in m_half], ["凛涅娅"])
            m_alias = match_glossary_for_texts(g, ["またね、ほっちゃん！"])
            self.assertEqual([e.target for e in m_alias], ["凛涅娅"])
            m_fold = match_glossary_for_texts(g, ["ほろらいぶの配信"])
            self.assertEqual([e.target for e in m_fold], ["Hololive"])

    # 12. Unmatched glossary terms NOT injected into prompt
    def test_12_unmatched_glossary_terms_not_injected(self) -> None:
        g = Glossary(
            name="G1",
            entries=[
                GlossaryEntry(source="リンネア", target="凛涅娅"),
                GlossaryEntry(source="秘密ボス", target="绝对不能出现的词"),
            ],
        )
        prompts: list[str] = []

        def fake_llm(_p, messages, **_kw):
            prompts.append("\n".join(m["content"] for m in messages))
            return "[#1] 凛涅娅来了"

        with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
            translator.translate_cues_detailed(
                [Cue(0.0, 2.0, "リンネアが来た")],
                {"name": "OpenAI", "kind": "openai_compat", "model": "gpt-4o-mini"},
                glossary=g,
                protocol="id_tagged",
                context_window=0,
            )
        self.assertEqual(len(prompts), 1)
        self.assertIn("凛涅娅", prompts[0])
        self.assertNotIn("绝对不能出现的词", prompts[0])

    # 13. Sliding context delimited, no duplicate cues on retry, window=0 preserved
    def test_13_sliding_context_and_window_zero(self) -> None:
        cues = [
            Cue(0.0, 1.0, "一"),
            Cue(1.0, 2.0, "二"),
            Cue(2.0, 3.0, "三"),
            Cue(3.0, 4.0, "四"),
        ]
        seen_users: list[str] = []

        def fake_llm(_p, messages, **_kw):
            u = messages[-1]["content"]
            seen_users.append(u)
            if "[#1]" in u and "[#2]" in u:
                return "[#1] 译一\n[#2] 译二"
            if len(seen_users) == 2:
                # Echo context erroneously on first attempt of batch 2
                return "[#1] 误回一\n[#3] 译三"
            return "[#4] 译四"

        with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
            res = translator.translate_cues_detailed(
                cues,
                {"name": "OpenAI", "kind": "openai_compat", "model": "gpt-4o-mini"},
                batch_size=2,
                protocol="id_tagged",
                context_window=2,
                context_include_zh=True,
            )
        self.assertEqual(len(res.cues), 4)
        self.assertEqual(res.cues[0].text, "译一")
        self.assertEqual(res.cues[1].text, "译二")
        self.assertEqual(res.cues[2].text, "译三")
        self.assertEqual(res.cues[3].text, "译四")
        # Context block is clearly separated and unnumbered
        self.assertIn("只读参考上文", seen_users[1])
        self.assertIn("请勿翻译", seen_users[1])
        self.assertNotIn("【[#1]", seen_users[1])

        # window=0 omits context block
        seen_zero: list[str] = []

        def fake_zero(_p, messages, **_kw):
            seen_zero.append(messages[-1]["content"])
            return "[#1] 一" if "[#1]" in messages[-1]["content"] else "[#2] 二"

        with mock.patch.object(translator, "_call_llm", side_effect=fake_zero):
            translator.translate_cues_detailed(
                cues[:2],
                {"name": "OpenAI", "kind": "openai_compat", "model": "gpt-4o-mini"},
                batch_size=1,
                protocol="id_tagged",
                context_window=0,
            )
        self.assertNotIn("只读参考上文", seen_zero[1])

    # 14. Cancellation, exception, and os.replace failure preserve files
    def test_14_cancel_exception_and_replace_failure_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = _make_cfg(root)
            ext_srt = root / "cancel.srt"
            write_srt(ext_srt, _sample_cues())

            # (a) cancel during translation
            def cancel_llm(_p, _m, **_kw):
                w.cancel()
                return "[#1] 一\n[#2] 二\n[#3] 三"

            with mock.patch.object(translator, "_call_llm", side_effect=cancel_llm):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="bilingual",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)
            self.assertTrue(out["cancelled"])
            self.assertIsNone(out["done"])

            # (b) os.replace failure preserves old translation_state.json and leaves no tmp file
            state_p = state_path_for_srt(root / "dummy.srt")
            state_p.write_text('{"marker":"old"}', encoding="utf-8")
            with mock.patch.object(file_ops.os, "replace", side_effect=PermissionError("locked")):
                with self.assertRaises(RuntimeError):
                    save_translation_state(state_p, load_translation_state(state_p) or __import__("vsubflow.core.translation_state", fromlist=["TranslationState"]).TranslationState())
            self.assertEqual(state_p.read_text(encoding="utf-8"), '{"marker":"old"}')
            self.assertEqual(list(root.glob("*.tmp")), [])

            # (c) exception in worker produces controlled failure message
            with mock.patch.object(translator, "_call_llm", side_effect=RuntimeError("boom")):
                w2 = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="zh-only",
                    task_type="srt_translate",
                )
                # Force failure in _prepare_provider
                with mock.patch.object(pipeline, "_prepare_provider", side_effect=RuntimeError("HTTP 401 secret")):
                    out2 = self._run_worker(w2)
            self.assertIsNone(out2["done"])
            self.assertIn("401", out2["failed"] or "")
            self.assertNotIn("secret", out2["failed"] or "")

    # 15. Log redaction and metadata privacy
    def test_15_log_redaction_and_metadata_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            secret_key = "sk-TOPSECRETVALUE987654321"
            signed_url = "https://example.invalid/media?token=SUPERSECRETTOKEN&sig=abc"
            cfg = _make_cfg(
                root,
                provider={
                    "id": "priv_p",
                    "name": "Priv",
                    "kind": "openai_compat",
                    "base_url": "https://api.example.invalid/v1",
                    "api_key": secret_key,
                    "model": "gpt-4o-mini",
                },
            )
            ext_srt = root / "priv.srt"
            write_srt(ext_srt, _sample_cues())

            with mock.patch.object(
                translator,
                "_call_llm",
                side_effect=RuntimeError(f"upstream failed for {signed_url} with {secret_key}"),
            ):
                w = pipeline.RetranslateWorker(
                    raw_srt_path=str(ext_srt),
                    cfg_store=cfg,
                    llama_service=None,
                    output_mode="zh-only",
                    task_type="srt_translate",
                )
                out = self._run_worker(w)

            res = out["done"]
            self.assertIsNotNone(res)
            self.assertEqual(res.translation_status, "failed")
            self.assertEqual(res.failed_cue_ids, [1, 2, 3])
            joined_logs = "\n".join(out["logs"])
            meta_txt = (Path(res.output_dir) / "task.json").read_text(encoding="utf-8")
            state_txt = Path(res.state_path).read_text(encoding="utf-8")
            for blob in (joined_logs, meta_txt, state_txt):
                self.assertNotIn(secret_key, blob)
                self.assertNotIn("SUPERSECRETTOKEN", blob)
                self.assertNotIn("api_key", blob.lower())

    # 16. Legacy config and recent_tasks compatibility
    def test_16_legacy_config_and_recent_tasks_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legacy_cfg_p = root / "config.json"
            legacy_cfg_p.write_text(
                json.dumps(
                    {
                        "output_dir": str(root / "output"),
                        "cache_dir": str(root / "cache"),
                        "recent_tasks": [
                            {
                                "title": "旧版录播",
                                "media_path": "",
                                "srt_path": str(root / "old.srt"),
                                "cue_count": 12,
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            cfg = ConfigStore(legacy_cfg_p)
            self.assertEqual(cfg.get("active_glossary_id"), "")
            self.assertEqual(cfg.get("translation_context_window"), 4)
            self.assertEqual(cfg.get("translation_context_include_zh"), True)
            self.assertEqual(cfg.get("translation_protocol"), "auto")

            page = TranscribePage(cfg)
            try:
                self.assertFalse(page.recent_section.isHidden())
                self.assertEqual(page.ctx_window_combo.currentData(), 4)
                self.assertTrue(page.trans_adv_panel.isHidden())
                # Verify 0 value persists cleanly
                page._select_combo_int(page.ctx_window_combo, 0)
                page._save_trans_adv()
                cfg2 = ConfigStore(legacy_cfg_p)
                self.assertEqual(cfg2.get("translation_context_window"), 0)
            finally:
                page.close()
                page.deleteLater()

            # Corrupt translation_state.json tolerated gracefully by PlayerPage.load_srt
            old_srt = root / "old.srt"
            write_srt(old_srt, _sample_cues())
            state_path_for_srt(old_srt).write_text("{not valid json", encoding="utf-8")
            player = PlayerPage(cfg)
            try:
                self.assertEqual(player.load_srt(str(old_srt)), 3)
                self.assertEqual(player._failed_cue_ids(), [])
            finally:
                player.close()
                player.deleteLater()


class TestPartialRetranslateSafety(unittest.TestCase):
    """Real async/MainWindow/disk-transaction regression tests from independent review."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _ensure_qapp()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cfg = _make_cfg(self.root)
        self.cfg.set("translation_protocol", "id_tagged")
        provider = {"kind": "openai_compat", "model": "test", "base_url": "https://example.invalid/v1"}
        p = mock.patch.object(self.cfg, "get_provider", return_value=provider)
        p.start()
        self.addCleanup(p.stop)
        self.win = MainWindow(cfg_store=self.cfg)
        self.addCleanup(self.win.close)
        self.page = self.win.player_page
        self.a = self._translate("A")
        self._open(self.a.primary_srt)

    def _translate(self, name: str, *, empty: bool = False, extra_cues: list[Cue] | None = None):
        cues = extra_cues if extra_cues is not None else [Cue(1.0, 2.0, f"{name}-original")]
        src = write_srt(self.root / f"{name}.srt", cues)
        w = pipeline.RetranslateWorker(str(src), self.cfg, None, task_type="srt_translate")
        results, errors = [], []
        w.finishedOk.connect(results.append)
        w.failed.connect(errors.append)
        reply = "" if empty else "\n".join(f"[#{i}] {name}-translated-{i}" for i in range(1, len(cues) + 1))
        with mock.patch.object(translator, "_call_llm", return_value=reply):
            w.run()
        self.assertEqual(len(results), 1, errors)
        return results[0]

    def _open(self, path: str | Path) -> None:
        cnt = self.page.load_srt(str(path))
        self.assertGreater(cnt, 0)
        self.page.cue_list.setCurrentRow(0)

    def _run_delayed(self, during, *, fail: bool = False, reply_text: str = "[#1] A-retranslated", target_row: int = 0):
        entered, release = threading.Event(), threading.Event()
        self.page.cue_list.setCurrentRow(target_row)

        def response(*_args, **_kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test wait timeout")
            if fail:
                raise TimeoutError("mock timeout")
            return reply_text

        terminals: list[str] = []
        with (
            mock.patch.object(translator, "_call_llm", side_effect=response),
            mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
        ):
            self.page._request_retranslate_current()
            worker = self.win._partial_worker
            self.assertIsNotNone(worker)
            worker.finishedOk.connect(lambda _r: terminals.append("ok"))
            worker.failed.connect(lambda _m: terminals.append("failed"))
            worker.cancelled.connect(lambda: terminals.append("cancelled"))
            try:
                self.assertTrue(entered.wait(4), "partial worker did not start")
                during(worker)
            finally:
                release.set()
                if worker is not None:
                    self.assertTrue(worker.wait(8000))
                self._app.processEvents()
                QTest.qWait(40)
        return terminals

    def test_01_switch_A_to_B_does_not_overwrite_B(self) -> None:
        b = self._translate("B")
        dest_b = Path(b.primary_srt)
        before_b = dest_b.read_bytes()
        self._run_delayed(lambda _w: self._open(dest_b))
        self.assertEqual(dest_b.read_bytes(), before_b)

    def test_02_switch_A_B_A_reopen_discards_stale_result(self) -> None:
        b = self._translate("B")
        dest_a = Path(self.a.primary_srt)
        before_a = dest_a.read_bytes()

        def reopen(_w):
            self._open(b.primary_srt)
            self._open(dest_a)

        self._run_delayed(reopen)
        self.assertEqual(dest_a.read_bytes(), before_a)

    def test_03_inflight_edit_on_target_cue_wins(self) -> None:
        def edit(_w):
            self.page.cue_list.item(0).setText("manual-during-request")
            self.assertEqual(self.page.index.cues[0].text, "manual-during-request")

        self._run_delayed(edit)
        self.assertEqual(self.page.index.cues[0].text, "manual-during-request")
        self.assertEqual(self.page._cue_statuses[1], STATUS_MANUAL)

    def test_04_unselected_dirty_edit_not_autosaved_but_kept_in_memory(self) -> None:
        two = self._translate("Two", extra_cues=[Cue(1.0, 2.0, "src-1"), Cue(3.0, 4.0, "src-2")])
        self._open(two.primary_srt)
        # Edit cue #2 without saving
        self.page.cue_list.item(1).setText("unsaved-edit-2\nsrc-2")
        self.assertIn(2, self.page._dirty_cue_ids)
        # Retranslate cue #1
        self._run_delayed(lambda _w: None, reply_text="[#1] repaired-1", target_row=0)
        on_disk = parse_srt(two.primary_srt)
        self.assertEqual(on_disk[0].text, "repaired-1\nsrc-1")
        self.assertEqual(on_disk[1].text, "Two-translated-2\nsrc-2")
        self.assertEqual(self.page.index.cues[1].text, "unsaved-edit-2\nsrc-2")
        self.assertIn(2, self.page._dirty_cue_ids)

    def test_05_failed_retry_keeps_manual_translation_and_status(self) -> None:
        dest = Path(self.a.primary_srt)
        self.page.cue_list.item(0).setText("approved-manual\nA-original")
        self.page._save_srt()
        before = dest.read_bytes()
        self.assertEqual(load_translation_state(dest).cues[0].status, STATUS_MANUAL)
        self._run_delayed(lambda _w: None, fail=True)
        self.assertEqual(dest.read_bytes(), before)
        self.assertEqual(load_translation_state(dest).cues[0].status, STATUS_MANUAL)

    def test_06_cancel_during_final_request_emits_single_cancelled_and_no_write(self) -> None:
        dest = Path(self.a.primary_srt)
        before = dest.read_bytes()
        terminals = self._run_delayed(lambda w: w.cancel())
        self.assertEqual(dest.read_bytes(), before)
        self.assertEqual(terminals, ["cancelled"])

    def test_07_raw_copy_protected_from_partial_retranslate(self) -> None:
        dest = Path(self.a.raw_srt)
        before = dest.read_bytes()
        self._open(dest)
        self.assertFalse(self.page.btn_retranslate_one.isEnabled())
        self.assertFalse(self.page.btn_retranslate_failed.isEnabled())
        # Direct call must also refuse
        emitted: list[dict] = []
        self.page.partialRetranslateRequested.connect(emitted.append)
        self.page._request_retranslate_current()
        self.assertEqual(emitted, [])
        self.assertEqual(dest.read_bytes(), before)

    def test_08_unrelated_srt_and_role_isolation(self) -> None:
        # Unrelated same-length SRT in same task dir
        other = write_srt(Path(self.a.output_dir) / "other.srt", [Cue(25.0, 27.0, "other")])
        self._open(other)
        self.assertNotEqual(self.page._orig_texts.get(1), "A-original")
        self.assertFalse(self.page.btn_retranslate_one.isEnabled())

        # Legacy state without target_file or task.json manifest must degrade to unmanaged
        orphan_dir = self.root / "orphan"
        orphan_dir.mkdir()
        orphan_srt = write_srt(orphan_dir / "orphan.srt", [Cue(1.0, 2.0, "hello")])
        (orphan_dir / "translation_state.json").write_text(
            json.dumps({
                "schema_version": 1,
                "task_id": "deadbeef",
                "output_mode": "bilingual",
                "cues": [{"id": 1, "start": 1.0, "end": 2.0, "orig_text": "secret-orig", "zh_text": "hello", "status": "ok"}],
            }),
            encoding="utf-8",
        )
        self._open(orphan_srt)
        self.assertNotEqual(self.page._orig_texts.get(1), "secret-orig")
        self.assertFalse(self.page.btn_retranslate_one.isEnabled())

        # Secondary zh.srt inside a bilingual task stays zh-only and uses isolated per-file state
        self._open(self.a.zh_srt)
        self.assertEqual(self.page._doc_role, "zh")
        self.assertEqual(self.page._translation_state.output_mode, "zh-only")
        self._run_delayed(lambda _w: None, reply_text="[#1] A-zh-only-updated")
        self.assertEqual(parse_srt(self.a.zh_srt)[0].text, "A-zh-only-updated")
        self.assertEqual(parse_srt(self.a.primary_srt)[0].text, "A-translated-1\nA-original")

    def test_09_state_write_failure_rolls_back_srt_for_partial_and_manual_save(self) -> None:
        dest = Path(self.a.primary_srt)
        before = dest.read_bytes()
        old_state = Path(self.a.state_path).read_bytes()
        real_replace = os.replace

        def fail_state_replace(src, dst, *args, **kwargs):
            if Path(dst) == Path(self.a.state_path):
                raise PermissionError("locked state file")
            return real_replace(src, dst, *args, **kwargs)

        # (a) partial retranslation rollback
        with mock.patch.object(os, "replace", side_effect=fail_state_replace):
            changed = self.page.apply_partial_retranslation({"updated_zh": {1: "new"}, "statuses": {1: STATUS_OK}})
        self.assertEqual(changed, 0)
        self.assertEqual(Path(self.a.state_path).read_bytes(), old_state)
        self.assertEqual(dest.read_bytes(), before)
        self.assertEqual(self.page.index.cues[0].text, parse_srt(dest)[0].text)

        # (b) manual _save_srt rollback keeps unsaved edit in memory
        self.page.cue_list.item(0).setText("manual-unsaved\nA-original")
        with mock.patch.object(os, "replace", side_effect=fail_state_replace):
            self.page._save_srt()
        self.assertEqual(Path(self.a.state_path).read_bytes(), old_state)
        self.assertEqual(dest.read_bytes(), before)
        self.assertEqual(self.page.index.cues[0].text, "manual-unsaved\nA-original")

    def test_10_repaired_cue_syncs_state_task_recent_and_ui(self) -> None:
        r = self._translate("failed", empty=True)
        self._open(r.primary_srt)
        self.assertEqual(self.page._failed_cue_ids(), [1])
        self._run_delayed(lambda _w: None, reply_text="[#1] fixed-now")
        state = load_translation_state(r.primary_srt)
        meta = json.loads((Path(r.output_dir) / "task.json").read_text(encoding="utf-8"))
        recent = next(t for t in self.cfg.recent_tasks() if t["task_id"] == r.task_id)
        self.assertEqual([state.failed_cue_ids, meta["failed_cue_ids"], recent["failed_cue_ids"]], [[], [], []])
        self.assertEqual(meta["translation_status"], "completed")
        self.assertEqual(recent["translation_status"], "completed")

    def test_11_legacy_context_echo_rejected_and_review_preserved(self) -> None:
        # (a) First attempt echoes previous-line + answer; retry without context succeeds
        with mock.patch.object(translator, "_call_llm", side_effect=["previous-line\nactual-answer", "actual-answer"]):
            res_ok = translator.retranslate_selected_cues(
                [Cue(1, 2, "previous"), Cue(2, 3, "now")],
                ["previous-line", "kept"],
                [2],
                {"kind": "local"},
                protocol="line_legacy",
                context_window=3,
            )
        self.assertEqual((res_ok.cue_statuses[2], res_ok.cues[1].text), (STATUS_OK, "actual-answer"))

        # (b) Retry still ambiguous multi-line -> mark STATUS_REVIEW and keep existing translation
        with mock.patch.object(translator, "_call_llm", side_effect=["previous-line\nactual-answer", "line-a\nline-b"]):
            res_rev = translator.retranslate_selected_cues(
                [Cue(1, 2, "previous"), Cue(2, 3, "now")],
                ["previous-line", "kept"],
                [2],
                {"kind": "local"},
                protocol="line_legacy",
                context_window=3,
            )
        self.assertEqual(res_rev.cue_statuses[2], STATUS_REVIEW)
        self.assertEqual(res_rev.review_ids, [2])
        self.assertEqual(res_rev.cues[1].text, "kept")

    def test_12_control_normal_partial_saves_and_syncs_overlay(self) -> None:
        hits: list[int] = []
        self.page.cuesEdited.connect(lambda: hits.append(1))
        self._run_delayed(lambda _w: None, reply_text="[#1] A-retranslated")
        self.assertEqual(parse_srt(self.a.primary_srt)[0].text, "A-retranslated\nA-original")
        self.assertGreaterEqual(len(hits), 1)

    def test_13_legacy_tail_batch_size_1_rejects_context_echo(self) -> None:
        cues = [Cue(0, 1, "おはよう"), Cue(1, 2, "元気？"), Cue(2, 3, "じゃあね")]
        prov = {"name": "GalTransl", "kind": "local", "model": "galtransl-7b"}

        def fake_llm(_p, messages, **_kw):
            user = messages[-1]["content"]
            if "じゃあね" in user and "おはよう" in user and "元気？" in user:
                return "你好吗？"
            if "じゃあね" in user:
                return "再见啦"
            return "早安\n你好吗？"

        with mock.patch.object(translator, "_call_llm", side_effect=fake_llm):
            res = translator.translate_cues_detailed(
                cues, prov, batch_size=2, protocol="line_legacy", context_window=2
            )

        self.assertNotEqual((res.cue_statuses[3], res.cues[2].text), (STATUS_OK, "你好吗？"))
        self.assertEqual((res.cue_statuses[3], res.cues[2].text), (STATUS_OK, "再见啦"))

    def test_14_id_tagged_single_cue_untagged_echo_rejected(self) -> None:
        cues = [Cue(0, 1, "おはよう"), Cue(1, 2, "じゃあね")]
        prov = {"name": "OpenAI", "kind": "openai_compat", "model": "gpt-4o-mini"}

        # (a) First attempt echoes context translation untagged -> rejected, retry without context succeeds
        with mock.patch.object(translator, "_call_llm", side_effect=["早安", "再见啦"]):
            res_ok = translator.retranslate_selected_cues(
                cues, ["早安", "旧译文"], [2], prov, protocol="id_tagged", context_window=2
            )
        self.assertEqual((res_ok.cue_statuses[2], res_ok.cues[1].text), (STATUS_OK, "再见啦"))

        # (b) First attempt AND retry still echo context untagged -> reject and keep old translation
        with mock.patch.object(translator, "_call_llm", return_value="早安"):
            res_fail = translator.retranslate_selected_cues(
                cues, ["早安", "旧译文"], [2], prov, protocol="id_tagged", context_window=2
            )
        self.assertNotEqual((res_fail.cue_statuses[2], res_fail.cues[1].text), (STATUS_OK, "早安"))
        self.assertEqual(res_fail.cue_statuses[2], STATUS_FAILED)
        self.assertEqual(res_fail.cues[1].text, "旧译文")


if __name__ == "__main__":
    unittest.main()
