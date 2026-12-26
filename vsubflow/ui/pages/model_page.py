"""Model center page: flat hairline-separated sections (zero nested CardWidgets)."""
from __future__ import annotations

import uuid
import warnings
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    EditableComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PasswordLineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    SwitchButton,
    TitleLabel,
)

from ...core.asr import download_asr_model, list_asr_models
from ...core.config import DEFAULT_LOCAL_PROVIDER_ID, ConfigStore
from ...core.llama_service import LlamaService
from ...core.translator import PRESETS, fetch_models, test_provider
from ..theme import StatusDot, build_window_qss, make_divider, make_info_tip, tokens


class _FnWorker(QThread):
    done = Signal(object)
    progress = Signal(float, str)

    def __init__(self, fn, parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn(self.progress.emit)
            self.done.emit((True, res))
        except Exception as exc:
            self.done.emit((False, str(exc)))


_DETACHED_MODEL_WORKERS: set[QThread] = set()


def _detach_qthread(worker: QThread | None) -> None:
    """Safely detach a running QThread so closing its dialog/window never triggers a QThread crash."""
    if worker is None:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for sig_name in ("done", "progress"):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect()
                except Exception:
                    pass
    if worker.isRunning():
        worker.setParent(None)
        _DETACHED_MODEL_WORKERS.add(worker)
        worker.finished.connect(lambda _w=worker: (_DETACHED_MODEL_WORKERS.discard(_w), _w.deleteLater()))
    else:
        worker.deleteLater()


class ProviderDialog(QDialog):
    """Modal dialog to add/edit an OpenAI-compatible or Anthropic translation provider."""

    def __init__(self, existing: dict[str, Any] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("编辑翻译供应商" if existing else "添加云端 / 本地 API 供应商")
        self.setMinimumWidth(520)
        self.setStyleSheet(build_window_qss())
        self._worker: _FnWorker | None = None
        self._pid = (existing or {}).get("id") or f"prov-{uuid.uuid4().hex[:8]}"

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.cmb_preset = ComboBox()
        self.cmb_preset.addItem("（自定义）", userData="")
        for name in PRESETS:
            self.cmb_preset.addItem(name, userData=name)
        self.cmb_preset.currentIndexChanged.connect(self._apply_preset)
        form.addRow("快速预设", self.cmb_preset)

        self.ed_name = LineEdit()
        self.ed_name.setPlaceholderText("例如：DeepSeek 主力")
        form.addRow("显示名称", self.ed_name)

        self.cmb_kind = ComboBox()
        self.cmb_kind.addItem("OpenAI 兼容 (/v1/chat/completions)", userData="openai_compat")
        self.cmb_kind.addItem("Anthropic (/v1/messages)", userData="anthropic")
        form.addRow("协议类型", self.cmb_kind)

        self.ed_url = LineEdit()
        self.ed_url.setPlaceholderText("https://api.deepseek.com/v1")
        form.addRow("Base URL", self.ed_url)

        self.ed_key = PasswordLineEdit()
        self.ed_key.setPlaceholderText("本地服务（Ollama/LM Studio）可留空")
        form.addRow("API Key", self.ed_key)

        model_row = QHBoxLayout()
        self.ed_model = EditableComboBox()
        self.ed_model.setPlaceholderText("deepseek-chat")
        self.btn_fetch = PushButton("拉取列表")
        self.btn_fetch.clicked.connect(self._fetch_models)
        model_row.addWidget(self.ed_model, 1)
        model_row.addWidget(self.btn_fetch)
        form.addRow("模型 ID", model_row)

        root.addLayout(form)

        self.status_lbl = CaptionLabel("")
        self.status_lbl.setWordWrap(True)
        root.addWidget(self.status_lbl)

        btn_row = QHBoxLayout()
        self.btn_test = PushButton("测试连通")
        self.btn_test.clicked.connect(self._test)
        btn_row.addWidget(self.btn_test)
        btn_row.addStretch(1)
        btn_cancel = PushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_save = PrimaryPushButton("保存")
        btn_save.clicked.connect(self._save)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)

        if existing:
            self.ed_name.setText(str(existing.get("name") or ""))
            self.ed_url.setText(str(existing.get("base_url") or ""))
            self.ed_key.setText(str(existing.get("api_key") or ""))
            self.ed_model.setText(str(existing.get("model") or ""))
            kind = str(existing.get("kind") or "openai_compat")
            self.cmb_kind.setCurrentIndex(1 if kind == "anthropic" else 0)

    def _apply_preset(self) -> None:
        key = self.cmb_preset.currentData()
        if not key or key not in PRESETS:
            return
        p = PRESETS[key]
        self.ed_name.setText(key)
        self.ed_url.setText(p["base_url"])
        self.ed_model.setText(p["model"])
        self.cmb_kind.setCurrentIndex(1 if p["kind"] == "anthropic" else 0)
        self.status_lbl.setText(p.get("hint", ""))
        self.status_lbl.setStyleSheet(f"color: {tokens()['text_sec']};")

    def _draft(self) -> dict[str, Any]:
        return {
            "id": self._pid,
            "name": self.ed_name.text().strip() or self.ed_model.text().strip() or "自定义供应商",
            "kind": self.cmb_kind.currentData() or "openai_compat",
            "base_url": self.ed_url.text().strip(),
            "api_key": self.ed_key.text().strip(),
            "model": self.ed_model.text().strip(),
        }

    def _set_busy(self, busy: bool) -> None:
        self.btn_test.setEnabled(not busy)
        self.btn_fetch.setEnabled(not busy)

    def _test(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        draft = self._draft()
        self._set_busy(True)
        self.status_lbl.setText("正在测试连通性…")
        self._worker = _FnWorker(lambda _p: test_provider(draft), self)
        self._worker.done.connect(self._on_test_done)
        self._worker.start()

    def _on_test_done(self, payload: tuple[bool, Any]) -> None:
        self._set_busy(False)
        ok, res = payload
        if ok:
            good, msg = res
            t = tokens()
            self.status_lbl.setText(msg)
            self.status_lbl.setStyleSheet(f"color: {t['ok'] if good else t['err']};")
        else:
            self.status_lbl.setText(str(res))
            self.status_lbl.setStyleSheet(f"color: {tokens()['err']};")

    def _fetch_models(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        url = self.ed_url.text().strip()
        key = self.ed_key.text().strip()
        kind = self.cmb_kind.currentData() or "openai_compat"
        self._set_busy(True)
        self.status_lbl.setText("正在拉取模型列表…")
        self._worker = _FnWorker(lambda _p: fetch_models(url, key, kind), self)
        self._worker.done.connect(self._on_fetch_done)
        self._worker.start()

    def _on_fetch_done(self, payload: tuple[bool, Any]) -> None:
        self._set_busy(False)
        t = tokens()
        ok, res = payload
        if not ok:
            self.status_lbl.setText(str(res))
            self.status_lbl.setStyleSheet(f"color: {t['err']};")
            return
        good, models, msg = res
        self.status_lbl.setText(msg)
        self.status_lbl.setStyleSheet(f"color: {t['ok'] if good else t['err']};")
        if good and models:
            cur_text = self.ed_model.text().strip()
            self.ed_model.clear()
            self.ed_model.addItems(list(models))
            chosen = cur_text if cur_text in models else models[0]
            self.ed_model.setText(chosen)

    def _save(self) -> None:
        if not self.ed_url.text().strip() or not self.ed_model.text().strip():
            self.status_lbl.setText("请填写 Base URL 和模型 ID")
            self.status_lbl.setStyleSheet(f"color: {tokens()['err']};")
            return
        self.accept()

    def done(self, result: int) -> None:
        _detach_qthread(self._worker)
        self._worker = None
        super().done(result)

    def result_provider(self) -> dict[str, Any]:
        return self._draft()


class ModelPage(ScrollArea):
    """Flat model center managing local GalTransl, cloud API providers, and Whisper ASR tiers."""

    def __init__(self, cfg_store: ConfigStore, llama_service: LlamaService, parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self.llama_service = llama_service
        self._workers: list[_FnWorker] = []
        self._testing_provider = False
        self._downloading_asr: set[str] = set()
        self._asr_btns: dict[str, PushButton] = {}

        self.setObjectName("ModelPage")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.enableTransparentBackground()

        container = QWidget()
        container.setObjectName("VSubFlatPage")
        self.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(32, 24, 32, 28)
        root.setSpacing(20)

        thdr = QHBoxLayout()
        thdr.setSpacing(8)
        thdr.addWidget(TitleLabel("模型中心"))
        thdr.addWidget(
            make_info_tip("管理本地 GalTransl 离线翻译服务、云端 API 供应商与 faster-whisper 语音识别模型"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        thdr.addStretch(1)
        root.addLayout(thdr)

        # 1. Active translation model selector
        sec1 = QVBoxLayout()
        sec1.setSpacing(10)
        arow = QHBoxLayout()
        s1 = QLabel("当前翻译模型")
        s1.setProperty("role", "section")
        arow.addWidget(s1)
        arow.addStretch(1)
        self.active_dot = StatusDot("本地免费", "ok")
        arow.addWidget(self.active_dot)
        sec1.addLayout(arow)

        self.cmb_active = ComboBox()
        self.cmb_active.setMinimumHeight(38)
        self.cmb_active.currentIndexChanged.connect(self._on_active_changed)
        sec1.addWidget(self.cmb_active)
        root.addLayout(sec1)

        root.addWidget(make_divider())

        # 2. Local GalTransl Service Section
        sec2 = QVBoxLayout()
        sec2.setSpacing(12)
        lhdr = QHBoxLayout()
        s2 = QLabel("本地翻译服务（GalTransl / llama-server）")
        s2.setProperty("role", "section")
        lhdr.addWidget(s2)
        lhdr.addStretch(1)
        self.llama_dot = StatusDot("检测中…", "neutral")
        lhdr.addWidget(self.llama_dot)
        sec2.addLayout(lhdr)

        self.llama_path_lbl = QLabel("")
        self.llama_path_lbl.setProperty("role", "mono")
        self.llama_path_lbl.setWordWrap(True)
        sec2.addWidget(self.llama_path_lbl)

        # Inline quick-action hint when local GalTransl is not running
        self.llama_hint_bar = QFrame()
        self.llama_hint_bar.setObjectName("VSubHintBar")
        self.llama_hint_bar.setVisible(False)
        hbl = QHBoxLayout(self.llama_hint_bar)
        hbl.setContentsMargins(14, 10, 14, 10)
        hbl.setSpacing(8)
        self.llama_hint_lbl = QLabel("本地 GalTransl 服务尚未运行")
        self.llama_hint_lbl.setProperty("role", "muted")
        hbl.addWidget(self.llama_hint_lbl)
        self.llama_hint_tip = make_info_tip(
            "点击右侧「立即启动」可提前预热离线翻译（免费无额度限制），或在转写开始时自动按需拉起"
        )
        hbl.addWidget(self.llama_hint_tip)
        hbl.addStretch(1)
        self.btn_hint_action = PushButton("立即启动")
        self.btn_hint_action.clicked.connect(self._on_hint_action)
        hbl.addWidget(self.btn_hint_action)
        sec2.addWidget(self.llama_hint_bar)

        lbtn_row = QHBoxLayout()
        lbtn_row.setSpacing(8)
        self.btn_llama_start = PrimaryPushButton(FluentIcon.PLAY_SOLID, "启动服务")
        self.btn_llama_start.clicked.connect(self._start_llama)
        self.btn_llama_stop = PushButton(FluentIcon.CLOSE, "停止")
        self.btn_llama_stop.clicked.connect(self._stop_llama)
        self.btn_llama_pick = PushButton(FluentIcon.FOLDER, "选择 GGUF 模型…")
        self.btn_llama_pick.clicked.connect(self._pick_gguf)
        self.btn_llama_refresh = PushButton(FluentIcon.SYNC, "刷新状态")
        self.btn_llama_refresh.clicked.connect(self.refresh_llama_status)
        self.btn_llama_log = PushButton("查看日志")
        self.btn_llama_log.setProperty("role", "link")
        self.btn_llama_log.clicked.connect(self._toggle_llama_log)
        lbtn_row.addWidget(self.btn_llama_start)
        lbtn_row.addWidget(self.btn_llama_stop)
        lbtn_row.addWidget(self.btn_llama_pick)
        lbtn_row.addWidget(self.btn_llama_refresh)
        lbtn_row.addWidget(self.btn_llama_log)
        lbtn_row.addStretch(1)
        sec2.addLayout(lbtn_row)

        auto_row = QHBoxLayout()
        auto_row.addWidget(BodyLabel("启动软件时自动运行本地翻译服务"), 1)
        self.sw_auto_llama = SwitchButton()
        self.sw_auto_llama.setOnText("开")
        self.sw_auto_llama.setOffText("关")
        self.sw_auto_llama.setChecked(bool(cfg_store.get("auto_start_llama", False)))
        self.sw_auto_llama.checkedChanged.connect(
            lambda c: self.cfg_store.set("auto_start_llama", bool(c), autosave=True)
        )
        auto_row.addWidget(self.sw_auto_llama)
        sec2.addLayout(auto_row)

        self.llama_log_edit = PlainTextEdit()
        self.llama_log_edit.setReadOnly(True)
        self.llama_log_edit.setMaximumHeight(140)
        self.llama_log_edit.setVisible(False)
        sec2.addWidget(self.llama_log_edit)
        root.addLayout(sec2)

        root.addWidget(make_divider())

        # 3. Cloud API Providers Section
        sec3 = QVBoxLayout()
        sec3.setSpacing(10)
        phdr = QHBoxLayout()
        phdr.setSpacing(8)
        s3 = QLabel("云端 API / 自定义供应商")
        s3.setProperty("role", "section")
        phdr.addWidget(s3)
        phdr.addWidget(
            make_info_tip("默认使用本地免费 GalTransl；也可添加 DeepSeek / 通义 / Gemini / OpenAI 等云端或本地兼容接口"),
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        phdr.addStretch(1)
        btn_add_p = PrimaryPushButton(FluentIcon.ADD, "添加供应商")
        btn_add_p.clicked.connect(self._add_provider)
        phdr.addWidget(btn_add_p)
        sec3.addLayout(phdr)

        self.prov_empty_lbl = QLabel("暂未添加云端 API 供应商")
        self.prov_empty_lbl.setProperty("role", "muted")
        sec3.addWidget(self.prov_empty_lbl)

        self.prov_list = QListWidget()
        self.prov_list.setMinimumHeight(80)
        self.prov_list.setMaximumHeight(200)
        sec3.addWidget(self.prov_list)

        self.prov_act_w = QWidget()
        pact = QHBoxLayout(self.prov_act_w)
        pact.setContentsMargins(0, 0, 0, 0)
        pact.setSpacing(8)
        self.btn_edit_p = PushButton("编辑")
        self.btn_edit_p.clicked.connect(self._edit_provider)
        self.btn_del_p = PushButton("删除")
        self.btn_del_p.clicked.connect(self._delete_provider)
        self.btn_test_p = PushButton("测试选中供应商")
        self.btn_test_p.clicked.connect(self._test_selected_provider)
        pact.addWidget(self.btn_edit_p)
        pact.addWidget(self.btn_del_p)
        pact.addWidget(self.btn_test_p)
        pact.addStretch(1)
        sec3.addWidget(self.prov_act_w)
        root.addLayout(sec3)

        root.addWidget(make_divider())

        # 4. Whisper ASR Models Section
        sec4 = QVBoxLayout()
        sec4.setSpacing(10)
        ahdr = QHBoxLayout()
        s4 = QLabel("语音识别模型（faster-whisper）")
        s4.setProperty("role", "section")
        ahdr.addWidget(s4)
        ahdr.addStretch(1)
        btn_asr_ref = PushButton(FluentIcon.SYNC, "刷新")
        btn_asr_ref.setProperty("role", "link")
        btn_asr_ref.clicked.connect(self.refresh_asr_models)
        ahdr.addWidget(btn_asr_ref)
        sec4.addLayout(ahdr)

        self.asr_prog = ProgressBar()
        self.asr_prog.setRange(0, 1000)
        self.asr_prog.setVisible(False)
        sec4.addWidget(self.asr_prog)

        self.asr_rows_box = QVBoxLayout()
        self.asr_rows_box.setSpacing(0)
        sec4.addLayout(self.asr_rows_box)
        root.addLayout(sec4)

        root.addStretch(1)

        self.refresh_providers()
        self.refresh_llama_status()
        self.refresh_asr_models()

    # ────────────────── Providers ──────────────────

    def refresh_providers(self) -> None:
        self.cmb_active.blockSignals(True)
        self.cmb_active.clear()
        self.cmb_active.addItem("本地 GalTransl (llama-server)", userData=DEFAULT_LOCAL_PROVIDER_ID)

        self.prov_list.clear()
        providers = [p for p in (self.cfg_store.get("providers") or []) if isinstance(p, dict)]
        for p in providers:
            pid = p.get("id", "")
            label = f"{p.get('name', '未命名')}  ({p.get('model', '')})"
            self.cmb_active.addItem(label, userData=pid)
            item = QListWidgetItem(f"{label}   —   {p.get('base_url', '')}")
            item.setData(Qt.ItemDataRole.UserRole, pid)
            self.prov_list.addItem(item)

        has_prov = len(providers) > 0
        self.prov_empty_lbl.setVisible(not has_prov)
        self.prov_list.setVisible(has_prov)
        self.prov_act_w.setVisible(has_prov)

        active_id = str(self.cfg_store.get("active_provider_id") or DEFAULT_LOCAL_PROVIDER_ID)
        found = 0
        for i in range(self.cmb_active.count()):
            if self.cmb_active.itemData(i) == active_id:
                found = i
                break
        self.cmb_active.setCurrentIndex(found)
        self.cmb_active.blockSignals(False)

        if has_prov:
            sel_row = 0
            for idx, p in enumerate(providers):
                if p.get("id") == active_id:
                    sel_row = idx
                    break
            self.prov_list.setCurrentRow(sel_row)
        self._update_active_badge()

    def _update_active_badge(self) -> None:
        pid = self.cmb_active.currentData() or DEFAULT_LOCAL_PROVIDER_ID
        if pid == DEFAULT_LOCAL_PROVIDER_ID:
            self.active_dot.set_status("本地免费", "ok")
        else:
            self.active_dot.set_status("自定义 API", "info")

    def _on_active_changed(self) -> None:
        pid = self.cmb_active.currentData() or DEFAULT_LOCAL_PROVIDER_ID
        self.cfg_store.set("active_provider_id", pid, autosave=True)
        self._update_active_badge()

    def _add_provider(self) -> None:
        dlg = ProviderDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            prov = dlg.result_provider()
            providers = list(self.cfg_store.get("providers") or [])
            providers.append(prov)
            self.cfg_store.set("providers", providers, autosave=False)
            self.cfg_store.set("active_provider_id", prov["id"], autosave=True)
            self.refresh_providers()

    def _selected_provider_idx(self) -> int:
        row = self.prov_list.currentRow()
        return row if row >= 0 else -1

    def _edit_provider(self) -> None:
        idx = self._selected_provider_idx()
        providers = list(self.cfg_store.get("providers") or [])
        if not (0 <= idx < len(providers)):
            InfoBar.warning("未选择供应商", "请先在列表中选中一个供应商", duration=2500, position=InfoBarPosition.TOP, parent=self)
            return
        dlg = ProviderDialog(existing=providers[idx], parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            providers[idx] = dlg.result_provider()
            self.cfg_store.set("providers", providers, autosave=True)
            self.refresh_providers()

    def _delete_provider(self) -> None:
        idx = self._selected_provider_idx()
        providers = list(self.cfg_store.get("providers") or [])
        if not (0 <= idx < len(providers)):
            InfoBar.warning("未选择供应商", "请先在列表中选中一个供应商", duration=2500, position=InfoBarPosition.TOP, parent=self)
            return
        removed = providers.pop(idx)
        self.cfg_store.set("providers", providers, autosave=False)
        if self.cfg_store.get("active_provider_id") == removed.get("id"):
            self.cfg_store.set("active_provider_id", DEFAULT_LOCAL_PROVIDER_ID, autosave=False)
        self.cfg_store.save()
        self.refresh_providers()

    def _test_selected_provider(self) -> None:
        if self._testing_provider:
            return
        idx = self._selected_provider_idx()
        providers = list(self.cfg_store.get("providers") or [])
        if not (0 <= idx < len(providers)):
            InfoBar.warning("未选择供应商", "请先在列表中选中一个供应商", duration=2500, position=InfoBarPosition.TOP, parent=self)
            return
        prov = providers[idx]
        self._testing_provider = True
        self.btn_test_p.setEnabled(False)
        self.btn_test_p.setText("测试中…")
        w = _FnWorker(lambda _p: test_provider(prov), self)
        self._workers.append(w)
        w.done.connect(lambda res, _w=w: self._on_prov_test(res, _w))
        w.start()

    def _on_prov_test(self, payload: tuple[bool, Any], worker: _FnWorker) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        self._testing_provider = False
        self.btn_test_p.setEnabled(True)
        self.btn_test_p.setText("测试选中供应商")
        ok, res = payload
        if ok and res[0]:
            InfoBar.success("连通正常", res[1], duration=3000, position=InfoBarPosition.TOP, parent=self)
        else:
            msg = res[1] if ok else str(res)
            InfoBar.error("连通失败", msg, duration=4000, position=InfoBarPosition.TOP, parent=self)

    # ────────────────── Local GalTransl ──────────────────

    def refresh_llama_status(self) -> None:
        st = self.llama_service.status(self.cfg_store.data)
        if st["ready"]:
            self.llama_dot.set_status(f"运行中 · {st['model_id']}", "ok")
            self.btn_llama_start.setEnabled(False)
            self.btn_llama_stop.setEnabled(bool(st["managed"]))
            self.llama_hint_bar.setVisible(False)
        elif st["starting"]:
            self.llama_dot.set_status("启动中…", "warn")
            self.btn_llama_start.setEnabled(False)
            self.btn_llama_stop.setEnabled(False)
            self.llama_hint_bar.setVisible(False)
        else:
            self.llama_dot.set_status("未启动", "neutral")
            self.btn_llama_start.setEnabled(True)
            self.btn_llama_stop.setEnabled(False)
            self._update_llama_hint(st)

        bin_txt = st["bin_path"] or "未找到 llama-server.exe"
        mod_txt = st["model_path"] or "未找到 .gguf 模型"
        self.llama_path_lbl.setText(f"引擎：{bin_txt}\n模型：{mod_txt}")
        if st["log"]:
            self.llama_log_edit.setPlainText(st["log"])

    def _update_llama_hint(self, st: dict[str, Any]) -> None:
        has_bin = bool(st.get("bin_path"))
        has_mod = bool(st.get("model_path"))
        if not has_mod:
            self.llama_hint_lbl.setText("未检测到本地 GGUF 模型")
            self.llama_hint_tip.setToolTip("点击右侧选择本地 .gguf 模型文件，或在下方添加云端 API 供应商")
            self.btn_hint_action.setText("选择 GGUF 模型")
            self.btn_hint_action.setProperty("hint_mode", "pick")
            self.btn_hint_action.setEnabled(True)
        elif not has_bin:
            self.llama_hint_lbl.setText("未检测到 llama-server.exe")
            self.llama_hint_tip.setToolTip("请在「设置 → 本地工具路径」指定引擎，或使用下方云端 API 供应商")
            self.btn_hint_action.setText("添加云端 API")
            self.btn_hint_action.setProperty("hint_mode", "add_provider")
            self.btn_hint_action.setEnabled(True)
        else:
            self.llama_hint_lbl.setText("本地 GalTransl 服务尚未运行")
            self.llama_hint_tip.setToolTip("点击右侧「立即启动」可提前预热离线翻译（免费无额度限制），或在转写开始时自动按需拉起")
            self.btn_hint_action.setText("立即启动")
            self.btn_hint_action.setProperty("hint_mode", "start")
            self.btn_hint_action.setEnabled(True)
        self.llama_hint_bar.setVisible(True)

    def _on_hint_action(self) -> None:
        mode = self.btn_hint_action.property("hint_mode") or "start"
        if mode == "pick":
            self._pick_gguf()
        elif mode == "add_provider":
            self._add_provider()
        else:
            self._start_llama()

    def refresh_theme(self) -> None:
        self.active_dot.refresh_theme()
        self.llama_dot.refresh_theme()

    def _start_llama(self) -> None:
        self.llama_dot.set_status("启动中…", "warn")
        self.btn_llama_start.setEnabled(False)
        w = _FnWorker(lambda _p: self.llama_service.start(self.cfg_store.data, timeout_sec=120), self)
        self._workers.append(w)
        w.done.connect(lambda res, _w=w: self._on_llama_started(res, _w))
        w.start()

    def _on_llama_started(self, payload: tuple[bool, Any], worker: _FnWorker) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        ok, res = payload
        self.refresh_llama_status()
        if ok and res[0]:
            InfoBar.success("已就绪", res[1], duration=3000, position=InfoBarPosition.TOP, parent=self)
        else:
            msg = res[1] if ok else str(res)
            InfoBar.error("启动失败", msg, duration=5000, position=InfoBarPosition.TOP, parent=self)

    def _stop_llama(self) -> None:
        self.llama_service.stop()
        self.refresh_llama_status()

    def _pick_gguf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 GalTransl GGUF 模型文件", "", "GGUF 模型 (*.gguf);;所有文件 (*.*)"
        )
        if path:
            self.cfg_store.set("translate_model_path", path, autosave=True)
            self.refresh_llama_status()

    def _toggle_llama_log(self) -> None:
        vis = not self.llama_log_edit.isVisible()
        self.llama_log_edit.setVisible(vis)
        self.btn_llama_log.setText("收起日志" if vis else "查看日志")
        if vis:
            self.refresh_llama_status()

    # ────────────────── Whisper ASR ──────────────────

    def refresh_asr_models(self) -> None:
        self._asr_btns.clear()
        while self.asr_rows_box.count():
            item = self.asr_rows_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        models = list_asr_models()
        for idx, m in enumerate(models):
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 10, 0, 10)
            rl.setSpacing(14)

            info_row = QHBoxLayout()
            info_row.setSpacing(8)
            info_row.addWidget(BodyLabel(f"{m['label']}   ·   约 {m['size_mb']} MB"))
            if m.get("note"):
                info_row.addWidget(make_info_tip(str(m["note"])), 0, Qt.AlignmentFlag.AlignVCenter)
            info_row.addStretch(1)
            rl.addLayout(info_row, 1)

            key = m["key"]
            downloading = key in self._downloading_asr
            dot = StatusDot(
                "下载中…" if downloading else ("已缓存" if m["installed"] else "未下载"),
                "info" if downloading else ("ok" if m["installed"] else "neutral"),
            )
            dot.setMinimumWidth(76)
            rl.addWidget(dot)

            btn = PushButton("下载中…" if downloading else ("已就绪" if m["installed"] else "下载"))
            btn.setEnabled((not m["installed"]) and (not downloading))
            btn.setMinimumWidth(76)
            btn.clicked.connect(lambda _c=False, k=key: self._download_asr(k))
            self._asr_btns[key] = btn
            rl.addWidget(btn)
            self.asr_rows_box.addWidget(row_w)
            if idx < len(models) - 1:
                self.asr_rows_box.addWidget(make_divider())

    def _download_asr(self, key: str) -> None:
        if key in self._downloading_asr:
            return
        self._downloading_asr.add(key)
        btn = self._asr_btns.get(key)
        if btn is not None:
            btn.setEnabled(False)
            btn.setText("下载中…")
        self.asr_prog.setVisible(True)
        self.asr_prog.setValue(30)
        w = _FnWorker(lambda emit_p: download_asr_model(key, on_progress=emit_p), self)
        w.progress.connect(lambda f, _t: self.asr_prog.setValue(int(f * 1000)))
        w.done.connect(lambda res, _w=w, k=key: self._on_asr_done(res, _w, k))
        self._workers.append(w)
        w.start()

    def _on_asr_done(self, payload: tuple[bool, Any], worker: _FnWorker, key: str = "") -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        if key:
            self._downloading_asr.discard(key)
        if not self._downloading_asr:
            self.asr_prog.setVisible(False)
        ok, res = payload
        self.refresh_asr_models()
        if ok:
            InfoBar.success("下载完成", "Whisper 识别模型已就绪", duration=3000, position=InfoBarPosition.TOP, parent=self)
        else:
            InfoBar.error("下载失败", str(res), duration=5000, position=InfoBarPosition.TOP, parent=self)

    def shutdown_workers(self) -> None:
        """Detach any running background workers safely before MainWindow closes."""
        for w in list(self._workers):
            _detach_qthread(w)
        self._workers.clear()
