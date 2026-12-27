"""Stage 3 tests: streaming chunked WAV ASR, silence splits, overlap dedup, and checkpoints."""
from __future__ import annotations

import math
import struct
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from vsubflow.core import asr
from vsubflow.core.asr_checkpoint import ASRCheckpointStore, compute_asr_fingerprint
from vsubflow.core.srt import Cue


def _write_synthetic_wav(
    path: Path,
    *,
    duration_sec: float = 12.0,
    sample_rate: int = 16000,
    silence_ranges: tuple[tuple[float, float], ...] = (),
) -> Path:
    total = int(duration_sec * sample_rate)
    samples = bytearray()
    for i in range(total):
        t = i / float(sample_rate)
        in_silence = any(lo <= t <= hi for lo, hi in silence_ranges)
        if in_silence:
            val = 0
        else:
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * t))
        samples.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return path


class _FakeModel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[int] = []

    def transcribe(self, audio_data, **_kwargs):
        self.calls.append(len(audio_data))
        segs = self._handler(len(self.calls), audio_data)
        info = SimpleNamespace(language="ja", language_probability=0.99, duration=len(audio_data) / 16000.0)
        return segs, info


class TestLongASRChunking(unittest.TestCase):
    def test_01_silence_split_and_streaming_segment_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_p = _write_synthetic_wav(
                Path(td) / "long.wav",
                duration_sec=12.0,
                silence_ranges=((5.6, 6.4),),
            )
            plan = asr.plan_audio_chunks(wav_p, chunk_sec=5.0, overlap_sec=1.0, search_window_sec=2.0)
            self.assertEqual(len(plan), 2)
            _s0, e0, sr = plan[0]
            s1, e1, _sr1 = plan[1]
            self.assertEqual(sr, 16000)
            boundary_sec = ((e0 + s1) / 2.0) / sr
            # Quietest valley is [5.6, 6.4] -> boundary lands cleanly inside it
            self.assertGreaterEqual(boundary_sec, 5.5)
            self.assertLessEqual(boundary_sec, 6.5)
            self.assertEqual(e1, 12 * sr)

            # Streaming read returns exact slice length
            seg = asr.read_wav_segment_float32(wav_p, 16000, 8000)
            self.assertEqual(len(seg), 8000)
            self.assertEqual(len(asr.read_wav_segment_float32(wav_p, 0, 0)), 0)

    def test_02_merge_chunk_cues_deduplicates_overlap_without_losing_lines(self) -> None:
        acc = [
            Cue(1.0, 3.0, "第一句"),
            Cue(4.8, 6.2, "边界句です"),
        ]
        nxt = [
            Cue(4.9, 6.1, "边界句です。"),
            Cue(6.5, 8.5, "第三句"),
        ]
        merged = asr.merge_chunk_cues(acc, nxt, boundary_sec=6.0, overlap_sec=1.0)
        self.assertEqual([c.text for c in merged], ["第一句", "边界句です", "第三句"])

    def test_03_chunked_transcribe_resume_skips_completed_and_clears_after_done(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_p = _write_synthetic_wav(root / "archive.wav", duration_sec=12.0, silence_ranges=((5.6, 6.4),))
            ckpt_dir = root / "cache" / "asr_checkpoints"

            # First run: chunk 0 succeeds, chunk 1 fails mid-way
            attempt = {"n": 0}

            def _fail_second(_idx, audio):
                attempt["n"] += 1
                if attempt["n"] == 1:
                    return [SimpleNamespace(start=0.5, end=2.0, text="前半句")]
                raise RuntimeError("simulated crash on chunk 2")

            m1 = _FakeModel(_fail_second)
            with (
                mock.patch.object(asr, "load_wav_float32", side_effect=AssertionError("must not load full wav")),
                mock.patch.object(asr, "_load_model", return_value=(m1, "cpu/int8")),
                mock.patch.object(asr, "find_whisper_snapshot", return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    asr.transcribe_audio(
                        wav_p,
                        tier="small",
                        language="ja",
                        chunk_sec=5.0,
                        overlap_sec=1.0,
                        search_window_sec=2.0,
                        checkpoint_dir=ckpt_dir,
                        media_identity_path=wav_p,
                    )

            # Checkpoint file exists after partial failure
            ckpt_files = list(ckpt_dir.glob("*.json"))
            self.assertEqual(len(ckpt_files), 1)

            # Second run: chunk 0 loaded from checkpoint (skipped!), only chunk 1 runs
            def _succeed_second(_idx, audio):
                return [SimpleNamespace(start=1.5, end=3.0, text="后半句")]

            m2 = _FakeModel(_succeed_second)
            chunk_events: list[int] = []
            with (
                mock.patch.object(asr, "load_wav_float32", side_effect=AssertionError("must not load full wav")),
                mock.patch.object(asr, "_load_model", return_value=(m2, "cpu/int8")),
                mock.patch.object(asr, "find_whisper_snapshot", return_value=None),
            ):
                cues = asr.transcribe_audio(
                    wav_p,
                    tier="small",
                    language="ja",
                    chunk_sec=5.0,
                    overlap_sec=1.0,
                    search_window_sec=2.0,
                    checkpoint_dir=ckpt_dir,
                    media_identity_path=wav_p,
                    on_chunk_done=lambda i, _tot, _c: chunk_events.append(i),
                )

            self.assertEqual(len(m2.calls), 1, "expected chunk 0 to be skipped from checkpoint")
            self.assertEqual(chunk_events, [0, 1])
            self.assertEqual([c.text for c in cues], ["前半句", "后半句"])
            # Second cue timestamp is shifted to absolute time (> 5.0s)
            self.assertGreater(cues[1].start, 5.0)
            # Temporary checkpoint cleaned up after full completion
            self.assertEqual(list(ckpt_dir.glob("*.json")), [])

    def test_04_checkpoint_invalidates_on_model_language_or_media_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "a.bin"
            f2 = root / "b.bin"
            f1.write_bytes(b"1" * 1024)
            f2.write_bytes(b"2" * 1024)
            fp_base = compute_asr_fingerprint(f1, tier="small", language="ja", chunk_sec=900, overlap_sec=8)
            fp_model = compute_asr_fingerprint(f1, tier="medium", language="ja", chunk_sec=900, overlap_sec=8)
            fp_lang = compute_asr_fingerprint(f1, tier="small", language="en", chunk_sec=900, overlap_sec=8)
            fp_file = compute_asr_fingerprint(f2, tier="small", language="ja", chunk_sec=900, overlap_sec=8)
            self.assertEqual(len({fp_base, fp_model, fp_lang, fp_file}), 4)

            store = ASRCheckpointStore(root / "ckpt", fp_base)
            plan_a = [(0, 80000, 16000), (64000, 160000, 16000)]
            plan_b = [(0, 96000, 16000), (80000, 160000, 16000)]
            store.save_chunk(0, [Cue(0.0, 1.0, "ok")], 160000, 16000, plan_a)
            self.assertEqual(len(store.load_matching(160000, 16000, plan_a)), 1)
            self.assertEqual(store.load_matching(160000, 16000, plan_b), {})
            self.assertEqual(store.load_matching(160001, 16000, plan_a), {})

    def test_05_cancel_mid_chunk_keeps_completed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_p = _write_synthetic_wav(root / "cancel.wav", duration_sec=12.0, silence_ranges=((5.6, 6.4),))
            ckpt_dir = root / "ckpt"
            cancel = threading.Event()
            seen = {"n": 0}

            def _cancel_on_second(_idx, _audio):
                seen["n"] += 1
                if seen["n"] == 1:
                    return [SimpleNamespace(start=0.5, end=2.0, text="块一")]
                cancel.set()
                return [SimpleNamespace(start=0.5, end=2.0, text="块二")]

            m = _FakeModel(_cancel_on_second)
            with (
                mock.patch.object(asr, "_load_model", return_value=(m, "cpu/int8")),
                mock.patch.object(asr, "find_whisper_snapshot", return_value=None),
            ):
                with self.assertRaises(InterruptedError):
                    asr.transcribe_audio(
                        wav_p,
                        tier="small",
                        language="ja",
                        cancel_event=cancel,
                        chunk_sec=5.0,
                        overlap_sec=1.0,
                        search_window_sec=2.0,
                        checkpoint_dir=ckpt_dir,
                        media_identity_path=wav_p,
                    )
            self.assertEqual(len(list(ckpt_dir.glob("*.json"))), 1)

    def test_06_merge_replaces_truncated_tail_and_keeps_repeated_short_cues(self) -> None:
        # (a) Truncated previous tail (>50% IoU) replaced by more complete cue
        m1 = asr.merge_chunk_cues(
            [Cue(906.0, 908.0, "今日は本当に")],
            [Cue(906.0, 908.8, "今日は本当にありがとうございました")],
            boundary_sec=900.0,
            overlap_sec=8.0,
        )
        self.assertEqual([c.text for c in m1], ["今日は本当にありがとうございました"])

        # (b) Truncated previous tail (<50% IoU) also replaced cleanly without duplicate ghost
        m2 = asr.merge_chunk_cues(
            [Cue(907.3, 908.0, "今日は")],
            [Cue(907.3, 910.0, "今日は本当にありがとうございました")],
            boundary_sec=900.0,
            overlap_sec=8.0,
        )
        self.assertEqual([c.text for c in m2], ["今日は本当にありがとうございました"])

        # (c) Two distinct consecutive 'はい' inside the same chunk are BOTH kept
        m3 = asr.merge_chunk_cues(
            [Cue(890.0, 891.0, "前句")],
            [Cue(901.0, 901.3, "はい"), Cue(901.75, 902.05, "はい")],
            boundary_sec=900.0,
            overlap_sec=8.0,
        )
        self.assertEqual([c.text for c in m3], ["前句", "はい", "はい"])

        # (d) Unrelated cues separated in time do not cross-match and drop short cue 'そう'
        m4 = asr.merge_chunk_cues(
            [Cue(898.0, 898.6, "全然違う発言"), Cue(906.0, 907.5, "そうですね")],
            [Cue(898.3, 898.9, "そう")],
            boundary_sec=900.0,
            overlap_sec=8.0,
        )
        self.assertIn("そう", [c.text for c in m4])

    def test_07_corrupt_checkpoint_types_and_entries_rejected_cleanly(self) -> None:
        import json as _json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "a.bin"
            f1.write_bytes(b"x" * 256)
            fp = compute_asr_fingerprint(f1, tier="small", language="ja", chunk_sec=900, overlap_sec=8)
            fp_prompt = compute_asr_fingerprint(
                f1, tier="small", language="ja", chunk_sec=900, overlap_sec=8, extra_info="主播名"
            )
            self.assertNotEqual(fp, fp_prompt)

            plan = [(0, 80000, 16000), (64000, 160000, 16000)]
            store = ASRCheckpointStore(root / "ckpt", fp)
            store.path.parent.mkdir(parents=True, exist_ok=True)

            # Corrupt header types must return {} instead of raising TypeError/ValueError
            for bad_val in (None, "bad", [], True):
                store.path.write_text(
                    _json.dumps({
                        "schema_version": 2,
                        "fingerprint": fp,
                        "total_frames": bad_val,
                        "sample_rate": 16000,
                        "chunks": [[0, 80000], [64000, 160000]],
                        "completed_chunks": {},
                    }),
                    encoding="utf-8",
                )
                self.assertEqual(store.load_matching(160000, 16000, plan), {})

            # Legacy schema_version=1 checkpoint without full PCM digest must be rejected
            store.path.write_text(
                _json.dumps({
                    "schema_version": 1,
                    "fingerprint": fp,
                    "total_frames": 160000,
                    "sample_rate": 16000,
                    "chunks": [[0, 80000], [64000, 160000]],
                    "completed_chunks": {
                        "0": [{"start": 1.0, "end": 2.0, "text": "legacy"}],
                    },
                }),
                encoding="utf-8",
            )
            self.assertEqual(store.load_matching(160000, 16000, plan), {})

            # Corrupt cue entry must drop that chunk instead of turning it into empty []
            store.path.write_text(
                _json.dumps({
                    "schema_version": 2,
                    "fingerprint": fp,
                    "total_frames": 160000,
                    "sample_rate": 16000,
                    "chunks": [[0, 80000], [64000, 160000]],
                    "completed_chunks": {
                        "0": ["corrupt", {"bad_key": 1}],
                        "1": [{"start": 5.0, "end": 6.0, "text": "good"}],
                    },
                }),
                encoding="utf-8",
            )
            loaded = store.load_matching(160000, 16000, plan)
            self.assertNotIn(0, loaded)
            self.assertEqual(len(loaded.get(1, [])), 1)

            # NaN/inverted interval rejected
            store.path.write_text(
                _json.dumps({
                    "schema_version": 2,
                    "fingerprint": fp,
                    "total_frames": 160000,
                    "sample_rate": 16000,
                    "chunks": [[0, 80000], [64000, 160000]],
                    "completed_chunks": {
                        "0": [{"start": 5.0, "end": 2.0, "text": "inverted"}],
                    },
                }),
                encoding="utf-8",
            )
            self.assertNotIn(0, store.load_matching(160000, 16000, plan))

    def test_08_same_size_same_edges_different_middle_never_share_checkpoint(self) -> None:
        def _make_same_edges_wav(path: Path, amp: int) -> Path:
            with wave.open(str(path), "wb") as wf:
                wf.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wf.writeframes(bytes(3 * 32000) + amp.to_bytes(2, "little") * (6 * 16000) + bytes(3 * 32000))
            return path

        class _AmpModel:
            def __init__(self) -> None:
                self.calls = 0

            def transcribe(self, audio, **_kw):
                self.calls += 1
                lbl = "rec-A" if float(audio.max()) < 0.03 else "rec-B"
                return [SimpleNamespace(start=1.0, end=1.5, text=lbl)], SimpleNamespace(language="ja")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = _make_same_edges_wav(root / "a.wav", 500)
            b = _make_same_edges_wav(root / "b.wav", 2000)
            ckpt_dir = root / "ckpt"
            mdl = _AmpModel()
            opts = dict(chunk_sec=6, overlap_sec=0.5, search_window_sec=0)
            with (
                mock.patch.object(asr, "find_whisper_snapshot", return_value=None),
                mock.patch.object(asr, "_load_model", return_value=(mdl, "cpu/int8")),
            ):
                # Cancel after chunk 0 of recording A
                stop = threading.Event()
                with self.assertRaises(InterruptedError):
                    asr.transcribe_audio(
                        a, checkpoint_dir=ckpt_dir, cancel_event=stop,
                        on_chunk_done=lambda *_: stop.set(), **opts,
                    )
                self.assertEqual(mdl.calls, 1)

                # Different recording B (same length & silence edges) must NOT reuse A's chunk 0
                cues_b = asr.transcribe_audio(b, checkpoint_dir=ckpt_dir, **opts)
                self.assertEqual([c.text for c in cues_b], ["rec-B", "rec-B"])
                self.assertEqual(mdl.calls, 3)

                # Same-path overwrite with recording B content must also invalidate A's checkpoint
                shared = root / "shared.wav"
                _make_same_edges_wav(shared, 500)
                stop2 = threading.Event()
                with self.assertRaises(InterruptedError):
                    asr.transcribe_audio(
                        shared, checkpoint_dir=ckpt_dir, cancel_event=stop2,
                        on_chunk_done=lambda *_: stop2.set(), **opts,
                    )
                _make_same_edges_wav(shared, 2000)
                before_calls = mdl.calls
                cues_shared = asr.transcribe_audio(shared, checkpoint_dir=ckpt_dir, **opts)
                self.assertEqual([c.text for c in cues_shared], ["rec-B", "rec-B"])
                self.assertEqual(mdl.calls - before_calls, 2)

    def test_09_checkpoint_deferred_until_raw_srt_and_task_json_saved(self) -> None:
        from vsubflow.core import pipeline
        from vsubflow.core.config import ConfigStore

        class _CountModel:
            def __init__(self) -> None:
                self.calls = 0

            def transcribe(self, _audio, **_kw):
                self.calls += 1
                return [SimpleNamespace(start=0.5, end=1.2, text="seg")], SimpleNamespace(language="ja")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = ConfigStore(root / "config.json")
            cfg.set("cache_dir", str(root / "work"))
            cfg.set("output_dir", str(root / "output"))
            src = _write_synthetic_wav(root / "src.wav", duration_sec=12.0, silence_ranges=((5.6, 6.4),))
            mdl = _CountModel()

            def _extract(*_a, **_kw):
                ext = root / "extracted.wav"
                ext.write_bytes(src.read_bytes())
                return ext, 12.0

            def _small(*a, **kw):
                return asr.transcribe_audio(*a, **kw, chunk_sec=6, overlap_sec=0.5, search_window_sec=0)

            def _run_once():
                w = pipeline.TranscribeWorker(str(src), cfg, None, "ja", "small", "raw-only")
                errs, done = [], []
                w.failed.connect(errs.append)
                w.finishedOk.connect(done.append)
                w.run()
                return errs, done

            with (
                mock.patch.object(asr, "find_whisper_snapshot", return_value=None),
                mock.patch.object(asr, "_load_model", return_value=(mdl, "cpu/int8")),
                mock.patch.object(pipeline, "extract_audio_wav", side_effect=_extract),
                mock.patch.object(pipeline, "transcribe_audio", side_effect=_small),
            ):
                # (a) mkdir failure preserves checkpoint
                with mock.patch.object(pipeline, "create_task_output_dir", side_effect=PermissionError("no mkdir")):
                    errs, done = _run_once()
                self.assertTrue(errs and not done)
                self.assertEqual(mdl.calls, 2)
                self.assertEqual(len(list((root / "work" / "asr_checkpoints").glob("*.json"))), 1)

                # (b) write_srt failure reuses finished chunks (0 extra model calls) and keeps checkpoint
                with mock.patch.object(pipeline, "write_srt", side_effect=PermissionError("locked")):
                    errs, done = _run_once()
                self.assertTrue(errs and not done)
                self.assertEqual(mdl.calls, 2)
                self.assertEqual(len(list((root / "work" / "asr_checkpoints").glob("*.json"))), 1)

                # (c) write_task_metadata failure also preserves checkpoint
                with mock.patch.object(pipeline, "write_task_metadata", side_effect=PermissionError("meta locked")):
                    errs, done = _run_once()
                self.assertTrue(errs and not done)
                self.assertEqual(mdl.calls, 2)
                self.assertEqual(len(list((root / "work" / "asr_checkpoints").glob("*.json"))), 1)

                # (d) final success reuses both chunks (0 model calls) and deletes temporary checkpoint
                errs, done = _run_once()
                self.assertFalse(errs)
                self.assertEqual(len(done), 1)
                self.assertEqual(mdl.calls, 2)
                self.assertEqual(list((root / "work" / "asr_checkpoints").glob("*.json")), [])

    def test_10_tiny_overlap_independent_short_reply_kept(self) -> None:
        res = asr.merge_chunk_cues(
            [Cue(899.0, 899.51, "はい")],
            [Cue(899.5, 901.2, "はい、次の質問です")],
            boundary_sec=900.0,
            overlap_sec=8.0,
        )
        self.assertEqual([c.text for c in res], ["はい", "はい、次の質問です"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
