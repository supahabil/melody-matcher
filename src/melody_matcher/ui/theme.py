"""Dark studio color palette and Qt Style Sheet (QSS) for the Melody Matcher desktop app."""

from __future__ import annotations

PALETTE = {
    "bg_base": "#0F1219",
    "bg_surface": "#171C26",
    "bg_elevated": "#1F2635",
    "border": "#2C3548",
    "text_primary": "#EEF2FF",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent_query": "#38BDF8",  # Electric cyan for query melody notes
    "accent_query_glow": "#0EA5E9",
    "accent_match": "#F59E0B",  # Warm amber for matched song target notes
    "accent_match_alt": "#FB7185",
    "accent_snap": "#34D399",  # Emerald green when notes lock onto target
    "accent_primary": "#6366F1",  # Indigo CTA
    "accent_primary_hover": "#818CF8",
    "danger": "#EF4444",
}

DARK_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE["bg_base"]};
    color: {PALETTE["text_primary"]};
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QFrame#Card {{
    background-color: {PALETTE["bg_surface"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 10px;
}}

QLabel {{
    background-color: transparent;
}}

QLabel#SectionTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {PALETTE["text_primary"]};
    letter-spacing: 0.3px;
}}

QLabel#MutedLabel {{
    color: {PALETTE["text_secondary"]};
    font-size: 12px;
}}

QCheckBox {{
    background-color: transparent;
}}

QLineEdit, QDoubleSpinBox, QComboBox {{
    background-color: {PALETTE["bg_elevated"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    padding: 5px 9px;
    min-height: 20px;
}}

QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {PALETTE["accent_query"]};
}}

QPushButton {{
    background-color: {PALETTE["bg_elevated"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: #283145;
    border-color: #42506B;
}}

QPushButton:disabled {{
    color: {PALETTE["text_muted"]};
    background-color: #141923;
    border-color: #202736;
}}

QPushButton#PrimaryButton {{
    background-color: {PALETTE["accent_primary"]};
    border: 1px solid {PALETTE["accent_primary_hover"]};
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 16px;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {PALETTE["accent_primary_hover"]};
}}

QPushButton#RecordButton {{
    background-color: #2A1922;
    border: 1px solid #7F1D1D;
    color: #FCA5A5;
    font-weight: 600;
}}

QPushButton#RecordButton[recording="true"] {{
    background-color: {PALETTE["danger"]};
    border: 1px solid #FCA5A5;
    color: #FFFFFF;
}}

QCheckBox {{
    spacing: 6px;
    color: {PALETTE["text_primary"]};
}}

QTableWidget {{
    background-color: {PALETTE["bg_surface"]};
    alternate-background-color: #141923;
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    gridline-color: #222A3A;
    selection-background-color: #253352;
    selection-color: {PALETTE["text_primary"]};
}}

QHeaderView::section {{
    background-color: {PALETTE["bg_elevated"]};
    color: {PALETTE["text_secondary"]};
    border: none;
    border-bottom: 1px solid {PALETTE["border"]};
    padding: 6px 8px;
    font-weight: 600;
    font-size: 12px;
}}

QTabWidget::pane {{
    border: 1px solid {PALETTE["border"]};
    border-radius: 8px;
    background-color: {PALETTE["bg_surface"]};
}}

QTabBar::tab {{
    background-color: {PALETTE["bg_base"]};
    color: {PALETTE["text_secondary"]};
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 4px;
}}

QTabBar::tab:selected {{
    background-color: {PALETTE["bg_surface"]};
    color: {PALETTE["text_primary"]};
    border: 1px solid {PALETTE["border"]};
    border-bottom: none;
    font-weight: 600;
}}

QProgressBar {{
    background-color: {PALETTE["bg_elevated"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 4px;
    text-align: center;
    height: 14px;
    font-size: 11px;
}}

QProgressBar::chunk {{
    background-color: {PALETTE["accent_query"]};
    border-radius: 3px;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {PALETTE["bg_elevated"]};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {PALETTE["accent_query"]};
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}

QStatusBar {{
    background-color: {PALETTE["bg_surface"]};
    color: {PALETTE["text_secondary"]};
    border-top: 1px solid {PALETTE["border"]};
}}
"""
