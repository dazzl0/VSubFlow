"""Safe atomic file writes and path identity helpers (pure stdlib)."""
from __future__ import annotations

import os
import secrets
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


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
