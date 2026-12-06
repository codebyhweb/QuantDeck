"""QuantDeck Phase 6 - Reusable UI Component Library.

Provides styled widgets matching the institutional dark navy and green theme:
- MetricCard: High-level KPI summary card with title, large value, and subtitle
- StatusBadge: Pill badge for system and signal states (OK, WARN, FAIL, BUY, SELL, WAIT)
- StyledTable: Dark-themed Treeview with scrollbars, zebra striping, and selection callbacks
- ConsoleLogWidget: Monospace scrolling log pane with colored levels and autoscroll
- SectionHeader: Standard view section header with subtitle
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Sequence

from app.ui.theme import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_GREEN_BRIGHT,
    ACCENT_RED,
    BG_CARD,
    BG_CARD_INNER,
    BG_INPUT,
    BG_ROOT,
    BORDER_SUBTLE,
    FONT_BODY,
    FONT_BODY_BOLD,
    FONT_HEADING,
    FONT_MONO_SMALL,
    FONT_SMALL,
    FONT_SUBTITLE,
    FONT_TITLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


class SectionHeader(ttk.Frame):
    """Header banner for view sections with title, subtitle, and action area."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        subtitle: str = "",
        action_button_text: str | None = None,
        action_callback: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent, **kwargs)
        self.columnconfigure(0, weight=1)

        header_frame = ttk.Frame(self)
        header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header_frame.columnconfigure(0, weight=1)

        title_lbl = tk.Label(
            header_frame,
            text=title,
            font=FONT_TITLE,
            fg=TEXT_PRIMARY,
            bg=BG_ROOT,
            anchor="w",
        )
        title_lbl.grid(row=0, column=0, sticky="w")

        if subtitle:
            sub_lbl = tk.Label(
                header_frame,
                text=subtitle,
                font=FONT_BODY,
                fg=TEXT_SECONDARY,
                bg=BG_ROOT,
                anchor="w",
            )
            sub_lbl.grid(row=1, column=0, sticky="w", pady=(2, 0))

        if action_button_text and action_callback:
            btn = ttk.Button(
                header_frame,
                text=action_button_text,
                style="Secondary.TButton",
                command=action_callback,
            )
            btn.grid(row=0, column=1, rowspan=2, sticky="e", padx=(10, 0))


class MetricCard(tk.Frame):
    """Card widget displaying a single KPI metric."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        value: str = "-",
        subtitle: str = "",
        value_color: str = ACCENT_GREEN_BRIGHT,
        width: int = 180,
        height: int = 100,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_SUBTLE,
            highlightthickness=1,
            width=width,
            height=height,
            **kwargs,
        )
        self.pack_propagate(False)

        self._title_lbl = tk.Label(
            self,
            text=title.upper(),
            font=FONT_SMALL,
            fg=TEXT_SECONDARY,
            bg=BG_CARD,
            anchor="w",
        )
        self._title_lbl.pack(fill="x", padx=12, pady=(10, 0))

        self._val_lbl = tk.Label(
            self,
            text=value,
            font=("Segoe UI", 18, "bold"),
            fg=value_color,
            bg=BG_CARD,
            anchor="w",
        )
        self._val_lbl.pack(fill="x", padx=12, pady=(2, 0))

        self._sub_lbl = tk.Label(
            self,
            text=subtitle,
            font=FONT_SMALL,
            fg=TEXT_MUTED,
            bg=BG_CARD,
            anchor="w",
        )
        self._sub_lbl.pack(fill="x", padx=12, pady=(0, 8))

    def set_value(self, value: str, color: str | None = None) -> None:
        """Updates the metric value display."""
        self._val_lbl.config(text=str(value))
        if color:
            self._val_lbl.config(fg=color)

    def set_subtitle(self, subtitle: str) -> None:
        """Updates the metric subtitle."""
        self._sub_lbl.config(text=subtitle)


class StatusBadge(tk.Label):
    """Pill badge showing categorized status (OK, WARN, FAIL, BUY, SELL, WAIT)."""

    COLORS: dict[str, tuple[str, str]] = {
        "OK": (ACCENT_GREEN, "#052e16"),
        "PASS": (ACCENT_GREEN, "#052e16"),
        "ONLINE": (ACCENT_GREEN, "#052e16"),
        "CONNECTED": (ACCENT_GREEN, "#052e16"),
        "MONITORING": (ACCENT_GREEN, "#052e16"),
        "ACTIVE": (ACCENT_GREEN, "#052e16"),
        "BUY": (ACCENT_GREEN_BRIGHT, "#052e16"),
        "WARN": (ACCENT_AMBER, "#451a03"),
        "WARNING": (ACCENT_AMBER, "#451a03"),
        "WAIT": (ACCENT_AMBER, "#451a03"),
        "STANDBY": (ACCENT_AMBER, "#451a03"),
        "STALE": (ACCENT_AMBER, "#451a03"),
        "FAIL": (ACCENT_RED, "#450a0a"),
        "ERROR": (ACCENT_RED, "#450a0a"),
        "OFFLINE": (ACCENT_RED, "#450a0a"),
        "DISCONNECTED": (ACCENT_RED, "#450a0a"),
        "STOPPED": (TEXT_MUTED, BG_CARD_INNER),
        "SELL": (ACCENT_RED, "#450a0a"),
        "BLOCKED": (ACCENT_RED, "#450a0a"),
        "INFO": (ACCENT_BLUE, "#082f49"),
        "NOT CONFIGURED": (TEXT_MUTED, BG_CARD_INNER),
    }

    def __init__(self, parent: tk.Widget, status: str = "INFO", **kwargs: Any) -> None:
        fg_col, bg_col = self._resolve_colors(status)
        super().__init__(
            parent,
            text=f" {status.upper()} ",
            font=FONT_SMALL,
            fg=fg_col,
            bg=bg_col,
            padx=6,
            pady=2,
            relief="flat",
            **kwargs,
        )

    def set_status(self, status: str) -> None:
        """Updates status text and color."""
        fg_col, bg_col = self._resolve_colors(status)
        self.config(text=f" {status.upper()} ", fg=fg_col, bg=bg_col)

    @classmethod
    def _resolve_colors(cls, status: str) -> tuple[str, str]:
        key = status.strip().upper()
        return cls.COLORS.get(key, (TEXT_SECONDARY, BG_CARD_INNER))


class StyledTable(ttk.Frame):
    """Dark navy styled table with auto-scrollbars and row selection."""

    def __init__(
        self,
        parent: tk.Widget,
        columns: Sequence[str],
        column_widths: dict[str, int] | None = None,
        height: int = 12,
        on_select: Callable[[dict[str, Any]], None] | None = None,
        on_double_click: Callable[[dict[str, Any]], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent, **kwargs)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._columns = list(columns)
        self._on_select = on_select
        self._on_double_click = on_double_click

        self.tree = ttk.Treeview(
            self,
            columns=self._columns,
            show="headings",
            height=height,
            selectmode="browse",
        )
        self.tree.grid(row=0, column=0, sticky="nsew")

        # Scrollbars
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        hsb.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        widths = column_widths or {}
        for col in self._columns:
            self.tree.heading(col, text=col, anchor="w")
            w = widths.get(col, 110)
            self.tree.column(col, width=w, minwidth=60, anchor="w")

        # Striped row tags
        self.tree.tag_configure("even", background=BG_CARD)
        self.tree.tag_configure("odd", background=BG_CARD_INNER)
        self.tree.tag_configure("buy", foreground=ACCENT_GREEN_BRIGHT)
        self.tree.tag_configure("sell", foreground=ACCENT_RED)
        self.tree.tag_configure("wait", foreground=ACCENT_AMBER)

        if on_select:
            self.tree.bind("<<TreeviewSelect>>", self._handle_selection)

        if on_double_click:
            self.tree.bind("<Double-Button-1>", self._handle_double_click)
            self.tree.bind("<Return>", self._handle_double_click)

        self._row_data: dict[str, dict[str, Any]] = {}

    def populate(
        self,
        rows: list[dict[str, Any]],
        row_id_key: str | None = None,
        direction_key: str | None = "direction",
    ) -> None:
        """Clears and loads new rows into the table."""
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._row_data.clear()

        for i, row in enumerate(rows):
            values = [row.get(col, "") for col in self._columns]
            tags = ["even" if i % 2 == 0 else "odd"]

            if direction_key and direction_key in row:
                dir_val = str(row[direction_key]).upper()
                if "BUY" in dir_val:
                    tags.append("buy")
                elif "SELL" in dir_val:
                    tags.append("sell")
                elif "WAIT" in dir_val:
                    tags.append("wait")

            item_id = self.tree.insert("", "end", values=values, tags=tuple(tags))
            if row_id_key and row_id_key in row:
                self._row_data[item_id] = row
            else:
                self._row_data[item_id] = row

        # Auto-select first row if available so a selection is always active
        children = self.tree.get_children()
        if children:
            self.tree.selection_set(children[0])
            self.tree.focus(children[0])

    def get_selected_item(self) -> dict[str, Any] | None:
        """Returns the dictionary for the currently selected row, falling back to the first row."""
        selected = self.tree.selection()
        if selected and selected[0] in self._row_data:
            return self._row_data[selected[0]]
        children = self.tree.get_children()
        if children and children[0] in self._row_data:
            self.tree.selection_set(children[0])
            return self._row_data[children[0]]
        return None

    def _handle_selection(self, event: Any) -> None:
        if self._on_select:
            item = self.get_selected_item()
            if item is not None:
                self._on_select(item)

    def _handle_double_click(self, event: Any) -> None:
        if self._on_double_click:
            item = self.get_selected_item()
            if item is not None:
                self._on_double_click(item)


class ConsoleLogWidget(tk.Frame):
    """Monospace console log viewer with autoscroll and level coloring."""

    def __init__(
        self,
        parent: tk.Widget,
        height: int = 10,
        max_lines: int = 1000,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            parent,
            bg=BG_CARD_INNER,
            highlightbackground=BORDER_SUBTLE,
            highlightthickness=1,
            **kwargs,
        )
        self.max_lines = max_lines
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.text = tk.Text(
            self,
            bg=BG_CARD_INNER,
            fg=TEXT_SECONDARY,
            font=FONT_MONO_SMALL,
            height=height,
            wrap="none",
            borderwidth=0,
            padx=8,
            pady=8,
        )
        self.text.grid(row=0, column=0, sticky="nsew")

        vsb = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=vsb.set)

        # Level tag configurations
        self.text.tag_config("INFO", foreground=TEXT_SECONDARY)
        self.text.tag_config("SUCCESS", foreground=ACCENT_GREEN_BRIGHT)
        self.text.tag_config("WARNING", foreground=ACCENT_AMBER)
        self.text.tag_config("ERROR", foreground=ACCENT_RED)
        self.text.tag_config("TIME", foreground=TEXT_MUTED)

        self.text.configure(state="disabled")

    def append_line(self, line: str, level: str = "INFO") -> None:
        """Appends a single line with level-based syntax highlighting."""
        self.text.configure(state="normal")
        tag = level.upper() if level.upper() in ("INFO", "SUCCESS", "WARNING", "ERROR") else "INFO"
        self.text.insert("end", f"{line}\n", tag)
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self) -> None:
        """Clears all text in the console widget."""
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
