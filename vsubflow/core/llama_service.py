"""Managed lifecycle for local llama-server.exe (GalTransl GGUF)."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import safe_env
from .downloader import decode_process_line
from .tools import find_galtransl_model, find_llama_server

_MAX_LOG = 4000
_NO_WIN = 0x08000000 if os.name == "nt" else 0


class LlamaService:
    """Starts, monitors, probes, and cleanly stops a local llama-server instance."""

    def __init__(self, port: int = 8124) -> None:
        self.port = int(port)
        self._proc: subprocess.Popen | None = None
        self._starting = False
        self._lock = threading.Lock()
        self._log_tail = ""
        self._last_error = ""
        self._model_id: str | None = None
        self._active_model_path = ""

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _push_log(self, text: str) -> None:
        line = (text or "").strip()
        if not line:
            return
        with self._lock:
            self._log_tail = (self._log_tail + line + "\n")[-_MAX_LOG:]

    def log_text(self) -> str:
        with self._lock:
            return self._log_tail

    def probe(self, timeout: float = 1.2) -> bool:
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                r = client.get(f"{self.endpoint}/models")
                return r.status_code == 200
        except Exception:
            return False

    def fetch_model_id(self, timeout: float = 2.0) -> str | None:
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                r = client.get(f"{self.endpoint}/models")
                if r.status_code != 200:
                    return None
                data = r.json()
                items = data.get("data") if isinstance(data, dict) else None
                if items and isinstance(items, list) and isinstance(items[0], dict):
                    mid = str(items[0].get("id") or "").strip()
                    return mid or None
        except Exception:
            return None
        return None

    def status(self, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        alive = self.probe(timeout=0.8)
        bin_path = find_llama_server(cfg)
        model_path = find_galtransl_model(cfg)
        if alive and not self._model_id:
            self._model_id = self.fetch_model_id(timeout=1.5)
        return {
            "ready": alive,
            "running": alive or (self._proc is not None and self._proc.poll() is None),
            "starting": self._starting,
            "managed": self._proc is not None and self._proc.poll() is None,
            "endpoint": self.endpoint,
            "model_id": self._model_id or "galtransl",
            "bin_path": bin_path,
            "model_path": model_path,
            "error": self._last_error,
            "log": self.log_text()[-1600:],
        }

    def start(
        self,
        cfg: dict[str, Any] | None = None,
        timeout_sec: int = 120,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Start llama-server (idempotent). Blocking — call from a worker thread."""
        if cancel_event is not None and cancel_event.is_set():
            return False, "已取消启动本地翻译服务"
        if cfg and cfg.get("llama_port"):
            self.port = int(cfg["llama_port"])

        if self.probe(timeout=1.0):
            self._model_id = self.fetch_model_id() or "galtransl"
            return True, f"本地翻译服务已在运行（{self._model_id}）"

        with self._lock:
            if self._starting:
                return True, "正在启动中…"
            self._starting = True
            self._last_error = ""
            self._log_tail = ""

        try:
            bin_path = find_llama_server(cfg)
            if not bin_path:
                self._last_error = "未找到 llama-server.exe，请在「设置」页指定路径"
                return False, self._last_error

            model_path = find_galtransl_model(cfg)
            if not model_path:
                self._last_error = "未找到本地 GalTransl .gguf 模型文件，请在「模型」页选择"
                return False, self._last_error

            ngl_raw = (cfg or {}).get("llama_gpu_layers")
            ctx_raw = (cfg or {}).get("llama_ctx_size")
            ngl = str(99 if ngl_raw is None else int(ngl_raw))
            ctx = str(8192 if ctx_raw is None else int(ctx_raw))
            args = [
                bin_path,
                "-m", model_path,
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "-ngl", ngl,
                "-c", ctx,
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "-b", "512",
                "-ub", "256",
                "--threads", "8",
                "--no-warmup",
            ]
            self._push_log(f"启动：{bin_path}")
            self._push_log(f"模型：{model_path}")
            self._active_model_path = model_path

            proc = subprocess.Popen(
                args,
                cwd=str(Path(bin_path).parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=safe_env(),
                creationflags=_NO_WIN,
            )
            self._proc = proc

            def _drain() -> None:
                pipe = proc.stdout
                if pipe is None:
                    return
                try:
                    for raw in pipe:
                        self._push_log(decode_process_line(raw))
                except Exception:
                    pass
                finally:
                    try:
                        pipe.close()
                    except Exception:
                        pass

            threading.Thread(target=_drain, daemon=True).start()

            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    self.stop()
                    self._last_error = "已取消启动本地翻译服务"
                    return False, self._last_error
                if proc.poll() is not None:
                    self._proc = None
                    self._last_error = f"llama-server 启动后退出（code={proc.returncode}），请查看日志"
                    return False, self._last_error
                if self.probe(timeout=1.0):
                    self._model_id = self.fetch_model_id() or "galtransl"
                    self._push_log(f"服务已就绪：{self._model_id}")
                    return True, f"本地翻译服务已就绪（{self._model_id}）"
                if cancel_event is not None:
                    if cancel_event.wait(1.0):
                        self.stop()
                        self._last_error = "已取消启动本地翻译服务"
                        return False, self._last_error
                else:
                    time.sleep(1.0)

            self._last_error = f"启动超时（{timeout_sec}s），请查看日志"
            return False, self._last_error
        except Exception as exc:
            self._last_error = f"启动失败：{exc}"
            self._push_log(self._last_error)
            return False, self._last_error
        finally:
            with self._lock:
                self._starting = False

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        self._model_id = None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            for pipe in (proc.stdout, proc.stderr, proc.stdin):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        self._push_log("已停止本地翻译服务")

    def shutdown(self) -> None:
        self.stop()
