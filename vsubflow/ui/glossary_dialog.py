"""Fluent-styled modal dialog for managing lightweight streamer glossaries."""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CheckBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
)

from ..core.config import ConfigStore
from ..core.glossary import (
    GLOSSARY_CATEGORIES,
    Glossary,
    GlossaryEntry,
    GlossaryStore,
)
from .theme import build_window_qss, make_divider, make_info_tip


def _split_aliases(raw: str) -> list[str]:
    return [p.strip() for p in re.split(r"[,，;/；]+", raw or "") if p.strip()]


class GlossaryManagerDialog(QDialog):
    """Manage multiple named streamer glossaries with JSON import/export."""

    def __init__(self, cfg_store: ConfigStore, initial_glossary_id: str = "", parent=None) -> None:
        super().__init__(parent)
        self.cfg_store = cfg_store
        self.store = GlossaryStore(cfg_store.glossaries_path())
        self._current_id: str = ""
        self._loading = False
        self.modified = False

        self.setWindowTitle("主播术语表管理")
        self.setMinimumSize(860, 560)
        self.setStyleSheet(build_window_qss())

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title = StrongBodyLabel("主播术语表")
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        hdr.addWidget(title)
        hdr.addWidget(
            make_info_tip(
                "翻译时仅将当前批次命中的词条注入提示词（长词优先、假名规范化、别名匹配），避免浪费 Token 或干扰无关句子",
                self,
            )
        )
        hdr.addStretch(1)
        root.addLayout(hdr)
        root.addWidget(make_divider())

        # Split body: Left list / Right editor
        body = QHBoxLayout()
        body.setSpacing(16)

        # ── Left Pane ──
        left = QWidget()
        left.setFixedWidth(238)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        lbl_list = QLabel("术语表列表")
        lbl_list.setProperty("role", "section")
        ll.addWidget(lbl_list)

        self.glossary_list = QListWidget()
        self.glossary_list.currentRowChanged.connect(self._on_list_row_changed)
        ll.addWidget(self.glossary_list, 1)

        l_btns1 = QHBoxLayout()
        l_btns1.setSpacing(6)
        self.btn_new = PushButton(FluentIcon.ADD, "新建")
        self.btn_new.clicked.connect(self._create_glossary)
        self.btn_del = PushButton(FluentIcon.DELETE, "删除")
        self.btn_del.clicked.connect(self._delete_glossary)
        l_btns1.addWidget(self.btn_new, 1)
        l_btns1.addWidget(self.btn_del, 1)
        ll.addLayout(l_btns1)

        l_btns2 = QHBoxLayout()
        l_btns2.setSpacing(6)
        self.btn_import = PushButton("导入 JSON")
        self.btn_import.clicked.connect(self._import_json)
        self.btn_export = PushButton("导出 JSON")
        self.btn_export.clicked.connect(self._export_json)
        l_btns2.addWidget(self.btn_import, 1)
        l_btns2.addWidget(self.btn_export, 1)
        ll.addLayout(l_btns2)

        body.addWidget(left)

        # ── Right Pane ──
        self.editor_pane = QWidget()
        rl = QVBoxLayout(self.editor_pane)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)

        meta_row1 = QHBoxLayout()
        meta_row1.setSpacing(10)
        name_lbl = QLabel("名称")
        name_lbl.setProperty("role", "muted")
        self.name_edit = LineEdit()
        self.name_edit.setPlaceholderText("例如：某某主播常用术语")
        meta_row1.addWidget(name_lbl)
        meta_row1.addWidget(self.name_edit, 2)

        st_lbl = QLabel("主播/对象")
        st_lbl.setProperty("role", "muted")
        self.streamer_edit = LineEdit()
        self.streamer_edit.setPlaceholderText("可选")
        meta_row1.addWidget(st_lbl)
        meta_row1.addWidget(self.streamer_edit, 1)

        self.chk_enabled = CheckBox("启用")
        self.chk_enabled.setChecked(True)
        meta_row1.addWidget(self.chk_enabled)
        rl.addLayout(meta_row1)

        meta_row2 = QHBoxLayout()
        meta_row2.setSpacing(10)
        note_lbl = QLabel("备注")
        note_lbl.setProperty("role", "muted")
        self.notes_edit = LineEdit()
        self.notes_edit.setPlaceholderText("可选说明（不会全部注入提示词，仅作备注管理）")
        meta_row2.addWidget(note_lbl)
        meta_row2.addWidget(self.notes_edit, 1)
        rl.addLayout(meta_row2)

        self.entry_table = QTableWidget(0, 5)
        self.entry_table.setHorizontalHeaderLabels(["分类", "原文", "别名（逗号分隔）", "指定译文", "备注"])
        self.entry_table.verticalHeader().setVisible(False)
        self.entry_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.entry_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hh = self.entry_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.entry_table.setColumnWidth(0, 104)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        rl.addWidget(self.entry_table, 1)

        e_btns = QHBoxLayout()
        e_btns.setSpacing(8)
        self.btn_add_row = PushButton(FluentIcon.ADD, "添加词条")
        self.btn_add_row.clicked.connect(lambda: self._append_entry_row(GlossaryEntry("", "")))
        self.btn_del_row = PushButton(FluentIcon.REMOVE, "删除词条")
        self.btn_del_row.clicked.connect(self._remove_selected_row)
        e_btns.addWidget(self.btn_add_row)
        e_btns.addWidget(self.btn_del_row)
        e_btns.addStretch(1)
        rl.addLayout(e_btns)

        body.addWidget(self.editor_pane, 1)
        root.addLayout(body, 1)

        root.addWidget(make_divider())

        # Footer
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.hint_lbl = QLabel("")
        self.hint_lbl.setProperty("role", "muted")
        foot.addWidget(self.hint_lbl, 1)
        btn_close = PushButton("关闭")
        btn_close.clicked.connect(self.accept)
        self.btn_save = PrimaryPushButton(FluentIcon.SAVE, "保存")
        self.btn_save.clicked.connect(self._save_all)
        foot.addWidget(btn_close)
        foot.addWidget(self.btn_save)
        root.addLayout(foot)

        self._refresh_list(select_id=initial_glossary_id)

    # ────────────────── Helpers ──────────────────

    @property
    def selected_glossary_id(self) -> str:
        return self._current_id

    def _set_editor_enabled(self, enabled: bool) -> None:
        self.editor_pane.setEnabled(enabled)
        self.btn_del.setEnabled(enabled)
        self.btn_export.setEnabled(enabled)
        self.btn_save.setEnabled(enabled or bool(self.store.list_glossaries()))

    def _refresh_list(self, select_id: str = "") -> None:
        self._loading = True
        self.glossary_list.clear()
        items = self.store.list_glossaries(enabled_only=False)
        target_row = -1
        for i, g in enumerate(items):
            prefix = "" if g.enabled else "[停用] "
            lwi = QListWidgetItem(f"{prefix}{g.name}（{len(g.entries)}）")
            lwi.setData(Qt.ItemDataRole.UserRole, g.id)
            self.glossary_list.addItem(lwi)
            if select_id and g.id == select_id:
                target_row = i
        if target_row < 0 and items:
            target_row = 0
        self._loading = False

        if target_row >= 0:
            self.glossary_list.setCurrentRow(target_row)
            self._load_glossary(items[target_row].id)
            self._set_editor_enabled(True)
        else:
            self._current_id = ""
            self.name_edit.clear()
            self.streamer_edit.clear()
            self.notes_edit.clear()
            self.chk_enabled.setChecked(True)
            self.entry_table.setRowCount(0)
            self._set_editor_enabled(False)
            self.hint_lbl.setText("暂无术语表，可点击「新建」或「导入 JSON」")

    def _append_entry_row(self, entry: GlossaryEntry) -> None:
        row = self.entry_table.rowCount()
        self.entry_table.insertRow(row)

        combo = QComboBox(self.entry_table)
        sel_idx = len(GLOSSARY_CATEGORIES) - 1
        for i, (code, label) in enumerate(GLOSSARY_CATEGORIES):
            combo.addItem(label, userData=code)
            if code == entry.category:
                sel_idx = i
        combo.setCurrentIndex(sel_idx)
        self.entry_table.setCellWidget(row, 0, combo)

        self.entry_table.setItem(row, 1, QTableWidgetItem(entry.source))
        self.entry_table.setItem(row, 2, QTableWidgetItem(", ".join(entry.aliases)))
        self.entry_table.setItem(row, 3, QTableWidgetItem(entry.target))
        self.entry_table.setItem(row, 4, QTableWidgetItem(entry.note))
        self.entry_table.setRowHeight(row, 32)

    def _load_glossary(self, glossary_id: str) -> None:
        g = self.store.get(glossary_id)
        if g is None:
            return
        self._loading = True
        self._current_id = g.id
        self.name_edit.setText(g.name)
        self.streamer_edit.setText(g.streamer)
        self.notes_edit.setText(g.notes)
        self.chk_enabled.setChecked(g.enabled)
        self.entry_table.setRowCount(0)
        for entry in g.entries:
            self._append_entry_row(entry)
        self._loading = False
        self.hint_lbl.setText(f"共 {len(g.entries)} 条有效词条")

    def _flush_current_to_model(self) -> Glossary | None:
        if not self._current_id:
            return None
        g = self.store.get(self._current_id)
        if g is None:
            return None
        g.name = self.name_edit.text().strip() or "未命名术语表"
        g.streamer = self.streamer_edit.text().strip()
        g.notes = self.notes_edit.text().strip()
        g.enabled = self.chk_enabled.isChecked()

        entries: list[GlossaryEntry] = []
        for r in range(self.entry_table.rowCount()):
            combo = self.entry_table.cellWidget(r, 0)
            cat = str(combo.currentData() or "term") if isinstance(combo, QComboBox) else "term"
            src = (self.entry_table.item(r, 1).text() if self.entry_table.item(r, 1) else "").strip()
            ali_raw = (self.entry_table.item(r, 2).text() if self.entry_table.item(r, 2) else "").strip()
            tgt = (self.entry_table.item(r, 3).text() if self.entry_table.item(r, 3) else "").strip()
            note = (self.entry_table.item(r, 4).text() if self.entry_table.item(r, 4) else "").strip()
            if src and tgt:
                entries.append(
                    GlossaryEntry(
                        source=src,
                        target=tgt,
                        category=cat,
                        aliases=_split_aliases(ali_raw),
                        note=note,
                    )
                )
        g.entries = entries
        self.store.upsert(g, autosave=False)
        return g

    # ────────────────── Slots ──────────────────

    def _on_list_row_changed(self, row: int) -> None:
        if self._loading or row < 0:
            return
        if self._current_id:
            prev = self._flush_current_to_model()
            if prev is not None:
                for i in range(self.glossary_list.count()):
                    it = self.glossary_list.item(i)
                    if it is not None and it.data(Qt.ItemDataRole.UserRole) == prev.id:
                        prefix = "" if prev.enabled else "[停用] "
                        it.setText(f"{prefix}{prev.name}（{len(prev.entries)}）")
                        break
        item = self.glossary_list.item(row)
        if item is None:
            return
        gid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if gid:
            self._load_glossary(gid)

    def _create_glossary(self) -> None:
        if self._current_id:
            self._flush_current_to_model()
        g = Glossary(name="新术语表", enabled=True, entries=[])
        self.store.upsert(g, autosave=True)
        self.modified = True
        self._refresh_list(select_id=g.id)
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def _delete_glossary(self) -> None:
        if not self._current_id:
            return
        g = self.store.get(self._current_id)
        if g is None:
            return
        ans = QMessageBox.question(
            self,
            "删除术语表",
            f"确定删除术语表「{g.name}」吗？此操作无法撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.store.delete(g.id, autosave=True)
        self.modified = True
        self._refresh_list()

    def _remove_selected_row(self) -> None:
        row = self.entry_table.currentRow()
        if row >= 0:
            self.entry_table.removeRow(row)

    def _save_all(self) -> None:
        g = self._flush_current_to_model()
        self.store.save()
        self.modified = True
        keep_id = g.id if g is not None else self._current_id
        self._refresh_list(select_id=keep_id)
        InfoBar.success("已保存", "术语表配置已写入本地", duration=2000, position=InfoBarPosition.TOP, parent=self)

    def _import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入术语表 JSON", "", "JSON 文件 (*.json);;所有文件 (*.*)"
        )
        if not path:
            return
        try:
            g = self.store.import_glossary_json(path, autosave=True)
            self.modified = True
            self._refresh_list(select_id=g.id)
            InfoBar.success("导入成功", f"{g.name}（{len(g.entries)} 条）", duration=2500, position=InfoBarPosition.TOP, parent=self)
        except Exception as exc:
            InfoBar.error("导入失败", str(exc)[:120], duration=4000, position=InfoBarPosition.TOP, parent=self)

    def _export_json(self) -> None:
        if not self._current_id:
            return
        g = self._flush_current_to_model()
        if g is None:
            return
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", g.name).strip() or "glossary"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出术语表 JSON", f"{safe_name}.json", "JSON 文件 (*.json)"
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        if Path(path).exists():
            ans = QMessageBox.question(
                self,
                "确认覆盖文件",
                f"文件已存在：\n{path}\n\n是否覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        try:
            self.store.save()
            self.store.export_glossary_json(g.id, path)
            InfoBar.success("导出成功", Path(path).name, duration=2500, position=InfoBarPosition.TOP, parent=self)
        except Exception as exc:
            InfoBar.error("导出失败", str(exc)[:120], duration=4000, position=InfoBarPosition.TOP, parent=self)
