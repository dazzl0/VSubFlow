"""Safe atomic file writes and path identity helpers (pure stdlib)."""
from __future__ import annotations

import os
import secrets
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence


def paths_refer_to_same_file(a: str | Path, b: str | Path) -> bool:
    """Return True if two paths refer to the same file (normalized path or samefile)."""
    if not str(a or "").strip() or not str(b or "").strip():
        return False
    pa = Path(a)
    pb = Path(b)
    norm_a = os.path.normcase(os.path.abspath(str(pa)))
    norm_b = os.path.normcase(os.path.abspath(str(pb)))
    if norm_a == norm_b:
        return True
    try:
        if pa.exists() and pb.exists():
            return os.path.samefile(pa, pb)
    except OSError:
        pass
    try:
        res_a = os.path.normcase(str(pa.resolve(strict=False)))
        res_b = os.path.normcase(str(pb.resolve(strict=False)))
        if res_a == res_b:
            return True
    except OSError:
        pass
    return False


def _make_temp_path(target: Path) -> Path:
    """Create a unique temp path in target's directory preserving the final suffix."""
    stem = target.stem or "output"
    suffix = target.suffix
    token = secrets.token_hex(4)
    return target.parent / f".{stem}.{os.getpid()}.{token}{suffix}"


def _cleanup_temp(temp_path: Path) -> None:
    """Best-effort temp file removal without masking original exceptions."""
    try:
        if temp_path.exists() or temp_path.is_symlink():
            temp_path.unlink()
    except OSError:
        pass


@contextmanager
def atomic_output(
    target: str | Path,
    *,
    allow_empty: bool = False,
    cancel_event: threading.Event | None = None,
) -> Iterator[Path]:
    """Yield a same-directory temp path preserving extension, then atomically replace target.

    On exception, cancellation, empty output (when allow_empty=False), or replace failure:
    the original target file is left untouched and the temp file is cleaned up.
    """
    final_path = Path(target)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("操作已取消")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = _make_temp_path(final_path)
    while temp_path.exists():
        temp_path = _make_temp_path(final_path)

    try:
        yield temp_path
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("操作已取消")
        if not temp_path.is_file():
            raise RuntimeError(f"导出未生成临时输出文件：{final_path.name}")
        if not allow_empty and temp_path.stat().st_size == 0:
            raise RuntimeError(f"导出的临时文件为空：{final_path.name}")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("操作已取消")
        try:
            os.replace(temp_path, final_path)
        except OSError as exc:
            raise RuntimeError(
                f"无法替换目标文件（可能正被其他程序占用）：{final_path.name} ({exc})"
            ) from exc
    finally:
        _cleanup_temp(temp_path)


def atomic_write_text(
    target: str | Path,
    content: str,
    encoding: str = "utf-8",
    *,
    allow_empty: bool = True,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Write text atomically to target via a same-directory temp file."""
    final_path = Path(target)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("操作已取消")
    if not allow_empty and not (content or "").strip():
        raise RuntimeError(f"导出内容为空：{final_path.name}")
    with atomic_output(final_path, allow_empty=allow_empty, cancel_event=cancel_event) as temp_path:
        with temp_path.open("w", encoding=encoding) as fp:
            fp.write(content)
            fp.flush()
    return final_path


def atomic_commit_text_files(
    writes: Sequence[tuple[Path | str, str, bool]],
    *,
    encoding: str = "utf-8",
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    """Commit multiple text files together with snapshot-based rollback on failure or cancel.

    Each entry in `writes` is `(target_path, content, allow_empty)`.
    1. Validate cancel state and non-empty constraints before touching disk.
    2. Snapshot existing bytes for every target file.
    3. Stage every file into a same-directory temporary file and flush.
    4. Replace targets sequentially; on any error or cancellation, roll back all
       already-committed targets in reverse order and remove leftover temp files.
    """
    if not writes:
        return []
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("操作已取消")

    plan: list[tuple[Path, str, bool]] = []
    for raw_target, content, allow_empty in writes:
        final_path = Path(raw_target)
        text = str(content)
        if not allow_empty and not text.strip():
            raise RuntimeError(f"导出内容为空：{final_path.name}")
        plan.append((final_path, text, bool(allow_empty)))

    # Snapshot existing file bytes for rollback
    snapshots: list[tuple[Path, bool, bytes]] = []
    for final_path, _text, _allow_empty in plan:
        final_path.parent.mkdir(parents=True, exist_ok=True)
        if final_path.is_file():
            snapshots.append((final_path, True, final_path.read_bytes()))
        else:
            snapshots.append((final_path, False, b""))

    staged: list[tuple[Path, Path]] = []
    committed: list[tuple[Path, bool, bytes]] = []
    try:
        # Stage all temp files first
        for final_path, text, allow_empty in plan:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("操作已取消")
            temp_path = _make_temp_path(final_path)
            while temp_path.exists():
                temp_path = _make_temp_path(final_path)
            with temp_path.open("w", encoding=encoding) as fp:
                fp.write(text)
                fp.flush()
            if not allow_empty and temp_path.stat().st_size == 0:
                _cleanup_temp(temp_path)
                raise RuntimeError(f"导出的临时文件为空：{final_path.name}")
            staged.append((temp_path, final_path))

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("操作已取消")

        # Replace targets sequentially and record commits for rollback
        for idx, (temp_path, final_path) in enumerate(staged):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("操作已取消")
            try:
                os.replace(temp_path, final_path)
            except OSError as exc:
                raise RuntimeError(
                    f"无法替换目标文件（可能正被其他程序占用）：{final_path.name} ({exc})"
                ) from exc
            committed.append(snapshots[idx])

        return [p for p, _t, _a in plan]
    except BaseException as exc:
        rollback_errors: list[str] = []
        for final_path, existed, orig_bytes in reversed(committed):
            try:
                if existed:
                    restore_tmp = _make_temp_path(final_path)
                    while restore_tmp.exists():
                        restore_tmp = _make_temp_path(final_path)
                    try:
                        restore_tmp.write_bytes(orig_bytes)
                        os.replace(restore_tmp, final_path)
                    finally:
                        _cleanup_temp(restore_tmp)
                else:
                    if final_path.exists():
                        final_path.unlink()
            except OSError as rb_exc:
                rollback_errors.append(f"{final_path.name}: {rb_exc}")
        if isinstance(exc, InterruptedError):
            raise
        if rollback_errors:
            raise RuntimeError(
                f"无法保存全部文件，且部分回滚失败（请检查文件占用）：{exc}；回滚异常：{'; '.join(rollback_errors)}"
            ) from exc
        raise RuntimeError(f"无法保存全部文件，已回滚原有内容：{exc}") from exc
    finally:
        for temp_path, _final_path in staged:
            _cleanup_temp(temp_path)
