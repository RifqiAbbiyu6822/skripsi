"""
Patch kecil buat light mode. Jalankan sekali dari folder project:
    python light_theme_patch.py
Script ini cuma ganti konstanta warna di App/constants.py dan App/signal_plot.py.
"""
import re
from pathlib import Path

def sub(path, pairs):
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in s:
            print(f"[skip] {path}: tidak nemu -> {old[:50]}")
            continue
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")
    print(f"[ok] {path}")

# 1) warna kelas: versi lebih gelap (shade 600) supaya kontras di atas krem
sub("App/constants.py", [
    ("{'NORM': '#7FCB9A', 'MI': '#EE7B73', 'STTC': '#B59BF0', 'CD': '#E3B25A', 'HYP': '#6FA9EE'}",
     "{'NORM': '#288154', 'MI': '#C34A40', 'STTC': '#7D61C3', 'CD': '#9E6605', 'HYP': '#4B7699'}"),
])

# 2) plot EKG: kertas krem + garis tinta gelap, template plotly terang
sub("App/signal_plot.py", [
    ("ECG_PAPER_BG = '#141518'", "ECG_PAPER_BG = '#FBF9F4'"),
    ("ECG_MINOR_GRID = 'rgba(233,231,226,0.05)'", "ECG_MINOR_GRID = 'rgba(42,40,34,0.06)'"),
    ("ECG_MAJOR_GRID = 'rgba(233,231,226,0.13)'", "ECG_MAJOR_GRID = 'rgba(42,40,34,0.14)'"),
    ("ECG_TRACE_COLOR = '#E9E7E2'", "ECG_TRACE_COLOR = '#2A2822'"),
    ("ECG_TEXT_COLOR = '#9A9892'", "ECG_TEXT_COLOR = '#625E55'"),
    ("template='plotly_dark'", "template='plotly_white'"),
    ("hoverlabel=dict(bgcolor='#1B1C21', bordercolor=CLASS_COLORS[cls], font=dict(color='#E9E7E2', size=12))",
     "hoverlabel=dict(bgcolor='#FBF9F4', bordercolor=CLASS_COLORS[cls], font=dict(color='#2A2822', size=12))"),
    ("border: 1px solid rgba(233,231,226,0.1)", "border: 1px solid rgba(42,40,34,0.12)"),
    ("background: rgba(233,231,226,0.2); border-radius: 6px;", "background: rgba(42,40,34,0.22); border-radius: 6px;"),
    ("background: rgba(233,231,226,0.4);", "background: rgba(42,40,34,0.40);"),
])

# 3) fallback warna di tab Alur Model (kalau constants nggak dioper)
sub("App/model_flow_tab.py", [
    ("{'NORM': '#22C55E', 'MI': '#EF4444', 'STTC': '#A855F7', 'CD': '#F59E0B', 'HYP': '#3B82F6'}",
     "{'NORM': '#288154', 'MI': '#C34A40', 'STTC': '#7D61C3', 'CD': '#9E6605', 'HYP': '#4B7699'}"),
])