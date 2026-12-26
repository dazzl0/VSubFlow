"""VSubFlow main entry point."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_TMP = ROOT / "data" / "_tmp"
DATA_TMP.mkdir(parents=True, exist_ok=True)

# Must set writable TMP/TEMP before Qt / libraries initialize on Windows
os.environ["TMP"] = str(DATA_TMP)
os.environ["TEMP"] = str(DATA_TMP)
os.environ["TMPDIR"] = str(DATA_TMP)
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.pop("ELECTRON_RUN_AS_NODE", None)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from vsubflow.core.config import ConfigStore
from vsubflow.ui.main_window import MainWindow
from vsubflow.ui.theme import apply_theme, load_app_icon


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("VSubFlow")
    app.setOrganizationName("VSubFlow")

    cfg_store = ConfigStore()
    apply_theme(str(cfg_store.get("theme", "dark")))

    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    win = MainWindow(cfg_store=cfg_store)
    win.show()
    return app.exec()


def _report_fatal(exc: BaseException) -> None:
    import ctypes
    import traceback
    detail = traceback.format_exc()
    log_path = ROOT / "data" / "startup.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(detail, encoding="utf-8")
    except Exception:
        pass
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(
                None,
                f"VSubFlow 启动失败：\n\n{exc}\n\n详情已写入：\n{log_path}",
                "VSubFlow 启动错误",
                0x10,
            )
        except Exception:
            pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as _exc:
        _report_fatal(_exc)
        sys.exit(1)
