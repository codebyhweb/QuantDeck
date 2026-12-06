"""QuantDeck Phase 6 - Modern Dark Navy & Clean Green Design System.

Provides consistent color tokens, typography, and styling for the QuantDeck
desktop and dashboard interface.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

# ===========================================================================
# Institutional Dark Navy & Clean Green Palette
# ===========================================================================
BG_ROOT = "#070D1E"        # Deepest dark navy root background
BG_SIDEBAR = "#0A1128"     # Sidebar dark navy
BG_CARD = "#111C38"        # Primary card surface
BG_CARD_HOVER = "#17254A"  # Interactive hover surface
BG_CARD_INNER = "#0E172F"  # Embedded sub-card surface
BG_INPUT = "#131F3F"       # Input field background

BORDER_SUBTLE = "#1E2C52"  # Card / separator border
BORDER_FOCUS = "#10B981"   # Active accent border

ACCENT_GREEN = "#10B981"   # Emerald green accent
ACCENT_GREEN_BRIGHT = "#00E676"  # Highlight neon green
ACCENT_BLUE = "#3B82F6"    # Diagnostic information blue
ACCENT_AMBER = "#F59E0B"   # Warning / WAIT amber
ACCENT_RED = "#EF4444"     # Danger / SELL red

TEXT_PRIMARY = "#F8FAFC"   # Pure crisp white for primary headers/values
TEXT_SECONDARY = "#94A3B8" # Slate gray for labels and secondary text
TEXT_MUTED = "#64748B"     # Low-emphasis metadata text
TEXT_GREEN = "#34D399"     # High-contrast readable green text
TEXT_RED = "#F87171"       # High-contrast readable red text

# ===========================================================================
# Fonts
# ===========================================================================
FONT_TITLE = ("Segoe UI", 16, "bold")
FONT_SUBTITLE = ("Segoe UI", 12, "bold")
FONT_HEADING = ("Segoe UI", 11, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_BODY_BOLD = ("Segoe UI", 10, "bold")
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 10)
FONT_MONO_BOLD = ("Consolas", 10, "bold")
FONT_MONO_SMALL = ("Consolas", 9)


def configure_ttk_styles() -> ttk.Style:
    """Configures ttk styles to match the institutional dark navy theme."""
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    # Global frames and labels
    style.configure("TFrame", background=BG_ROOT)
    style.configure("Card.TFrame", background=BG_CARD)
    style.configure("Sidebar.TFrame", background=BG_SIDEBAR)
    style.configure("Inner.TFrame", background=BG_CARD_INNER)

    style.configure(
        "TLabel",
        background=BG_ROOT,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
    )
    style.configure(
        "Card.TLabel",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
    )
    style.configure(
        "CardSub.TLabel",
        background=BG_CARD,
        foreground=TEXT_SECONDARY,
        font=FONT_SMALL,
    )
    style.configure(
        "CardTitle.TLabel",
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        font=FONT_HEADING,
    )
    style.configure(
        "CardMetric.TLabel",
        background=BG_CARD,
        foreground=ACCENT_GREEN_BRIGHT,
        font=("Segoe UI", 18, "bold"),
    )
    style.configure(
        "SidebarHeader.TLabel",
        background=BG_SIDEBAR,
        foreground=ACCENT_GREEN,
        font=FONT_TITLE,
    )
    style.configure(
        "SidebarSub.TLabel",
        background=BG_SIDEBAR,
        foreground=TEXT_MUTED,
        font=FONT_SMALL,
    )

    # Navigation buttons
    style.configure(
        "Nav.TButton",
        background=BG_SIDEBAR,
        foreground=TEXT_SECONDARY,
        font=FONT_BODY_BOLD,
        borderwidth=0,
        focuscolor=BG_SIDEBAR,
        padding=(14, 8),
    )
    style.map(
        "Nav.TButton",
        background=[("active", BG_CARD_HOVER), ("pressed", BG_CARD)],
        foreground=[("active", ACCENT_GREEN), ("pressed", TEXT_PRIMARY)],
    )

    style.configure(
        "NavActive.TButton",
        background=BG_CARD,
        foreground=ACCENT_GREEN_BRIGHT,
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=(14, 8),
    )

    # Primary Action Buttons
    style.configure(
        "Primary.TButton",
        background=ACCENT_GREEN,
        foreground="#000000",
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=(14, 7),
    )
    style.map(
        "Primary.TButton",
        background=[("active", ACCENT_GREEN_BRIGHT), ("pressed", "#059669")],
        foreground=[("active", "#000000"), ("pressed", "#FFFFFF")],
    )

    # Secondary Action Buttons
    style.configure(
        "Secondary.TButton",
        background=BG_CARD_HOVER,
        foreground=TEXT_PRIMARY,
        font=FONT_BODY,
        borderwidth=1,
        bordercolor=BORDER_SUBTLE,
        padding=(12, 6),
    )
    style.map(
        "Secondary.TButton",
        background=[("active", BORDER_SUBTLE), ("pressed", BG_INPUT)],
        foreground=[("active", ACCENT_GREEN)],
    )

    # Danger Stop Buttons
    style.configure(
        "Danger.TButton",
        background=ACCENT_RED,
        foreground="#FFFFFF",
        font=FONT_BODY_BOLD,
        borderwidth=0,
        padding=(14, 7),
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#DC2626"), ("pressed", "#B91C1C")],
        foreground=[("active", "#FFFFFF")],
    )

    # Entry fields
    style.configure(
        "TEntry",
        fieldbackground=BG_INPUT,
        foreground=TEXT_PRIMARY,
        bordercolor=BORDER_SUBTLE,
        lightcolor=BORDER_FOCUS,
        darkcolor=BORDER_SUBTLE,
        padding=5,
    )

    # Combobox
    style.configure(
        "TCombobox",
        fieldbackground=BG_INPUT,
        background=BG_CARD,
        foreground=TEXT_PRIMARY,
        arrowcolor=ACCENT_GREEN,
        bordercolor=BORDER_SUBTLE,
        padding=4,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", BG_INPUT)],
        selectbackground=[("readonly", BG_CARD_HOVER)],
        selectforeground=[("readonly", TEXT_PRIMARY)],
    )

    # Treeview (Data tables)
    style.configure(
        "Treeview",
        background=BG_CARD_INNER,
        foreground=TEXT_PRIMARY,
        fieldbackground=BG_CARD_INNER,
        bordercolor=BORDER_SUBTLE,
        rowheight=26,
        font=FONT_SMALL,
    )
    style.map(
        "Treeview",
        background=[("selected", BG_CARD_HOVER)],
        foreground=[("selected", ACCENT_GREEN_BRIGHT)],
    )
    style.configure(
        "Treeview.Heading",
        background=BG_CARD,
        foreground=TEXT_SECONDARY,
        font=FONT_BODY_BOLD,
        bordercolor=BORDER_SUBTLE,
        padding=4,
    )
    style.map(
        "Treeview.Heading",
        background=[("active", BG_CARD_HOVER)],
        foreground=[("active", TEXT_PRIMARY)],
    )

    # Separators
    style.configure("TSeparator", background=BORDER_SUBTLE)

    return style
