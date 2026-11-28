import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from constants import CLASS_COLORS, LEAD_NAMES
from html_table import render_table
from ecg_findings import CORNELL_FEMALE_MV, CORNELL_MALE_MV, FINDING_NOTES, SOKOLOW_LYON_MV, analyze_findings, hyp_decision

BOX_CLASSES = ('MI', 'STTC', 'CD')
BOX_TITLES = {'MI': 'Infark miokard', 'STTC': 'Perubahan ST/T', 'CD': 'Gangguan konduksi'}

# --- Kertas EKG (light): dasar merah muda lembut + grid merah ---------------
# Standar kertas klinis: 25 mm/detik dan 10 mm/mV.
#   kotak kecil = 1 mm = 0,04 detik x 0,1 mV
#   kotak besar = 5 mm = 0,20 detik x 0,5 mV
ECG_PAPER_BG = '#FFF6F3'                      # krem-pink, tidak menyilaukan
ECG_MINOR_GRID = 'rgba(224,110,110,0.26)'     # garis kotak kecil (merah muda)
ECG_MAJOR_GRID = 'rgba(200,60,60,0.52)'       # garis kotak besar (merah)
ECG_TRACE_COLOR = '#1E1A17'                   # tinta hampir hitam supaya jelas
ECG_TEXT_COLOR = '#4A433C'                    # judul lead & label sumbu
ECG_BORDER = 'rgba(200,60,60,0.35)'

X_MAJOR_S, X_MINOR_S = 0.2, 0.04
Y_MAJOR_MV, Y_MINOR_MV = 0.5, 0.1


def _hex_rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f'rgba({r},{g},{b},{alpha})'


def _lead_rows(plot_leads):
    key = {str(n).upper().replace(' ', ''): i + 1 for i, n in enumerate(plot_leads)}
    return {l: key[l.upper()] for l in LEAD_NAMES if l.upper() in key}


def _add_boxes(fig, plot_signal, plot_fs, plot_leads, boxes, lead_y_ranges):
    rows = _lead_rows(plot_leads)
    n = plot_signal.shape[0]
    shapes = []
    labeled = set()
    for cls_idx, cls in enumerate(BOX_CLASSES):
        color = CLASS_COLORS[cls]
        for bx in boxes.get(cls, []):
            row = rows.get(bx['lead'])
            if row is None:
                continue
            i0 = max(0, int(bx['t0'] * plot_fs) - 1)
            i1 = min(n, int(bx['t1'] * plot_fs) + 2)
            if i1 - i0 < 2:
                continue
            seg = plot_signal[i0:i1, row - 1]
            y_lo, y_hi = (float(seg.min()), float(seg.max()))
            axis_lo, axis_hi = lead_y_ranges[row - 1]
            pad = max((y_hi - y_lo) * 0.18, (axis_hi - axis_lo) * 0.07)
            y_lo, y_hi = (max(axis_lo, y_lo - pad), min(axis_hi, y_hi + pad))
            ax = '' if row == 1 else str(row)
            shapes.append(dict(type='rect', xref=f'x{ax}', yref=f'y{ax}', x0=bx['t0'], x1=bx['t1'], y0=y_lo, y1=y_hi,
                               line=dict(color=color, width=1.8, dash='solid' if bx['meets'] else 'dot'),
                               fillcolor=_hex_rgba(color, 0.16 if bx['meets'] else 0.08), layer='above'))
            tag = (cls, bx['lead'], bx['kind'])
            if tag not in labeled:
                labeled.add(tag)
                fig.add_annotation(x=bx['t0'], y=y_hi, xref=f'x{ax}', yref=f'y{ax}', text=f"{cls}·{bx['kind']}",
                                   showarrow=False, xanchor='left', yanchor='bottom', yshift=cls_idx * 11,
                                   font=dict(size=10, color=color, family='Instrument Sans, sans-serif'))
    if shapes:
        fig.update_layout(shapes=list(fig.layout.shapes) + shapes)
        by_row = {}
        for cls in BOX_CLASSES:
            for bx in boxes.get(cls, []):
                row = rows.get(bx['lead'])
                if row is None:
                    continue
                by_row.setdefault((row, cls), ([], [], []))
                xs, ys, ts = by_row[row, cls]
                xs.append((bx['t0'] + bx['t1']) / 2)
                i0 = max(0, int(bx['t0'] * plot_fs) - 1)
                i1 = min(n, int(bx['t1'] * plot_fs) + 2)
                ys.append(float(plot_signal[i0:max(i0 + 1, i1), row - 1].max()))
                ts.append(f"<b>{cls}</b> · {bx['kind']}<br>{bx['text']}")
        for (row, cls), (xs, ys, ts) in by_row.items():
            fig.add_trace(go.Scatter(x=xs, y=ys, mode='markers', marker=dict(size=14, color='rgba(0,0,0,0)'),
                                     hoverinfo='text', hovertext=ts, showlegend=False,
                                     hoverlabel=dict(bgcolor='#FFFFFF', bordercolor=CLASS_COLORS[cls],
                                                     font=dict(color='#1E1A17', size=12))), row=row, col=1)
    return len(shapes)


def _build_figure(plot_signal, plot_leads, plot_fs, zoom_factor, boxes=None):
    t_axis = np.arange(plot_signal.shape[0]) / float(plot_fs)
    t_min, t_max = (float(t_axis[0]), float(t_axis[-1]))
    n_leads_plot = plot_signal.shape[1]
    fig = make_subplots(rows=n_leads_plot, cols=1, shared_xaxes=True,
                        subplot_titles=[str(l) for l in plot_leads], vertical_spacing=0.012)
    lead_y_ranges = []
    for lead_idx in range(n_leads_plot):
        lead_signal = plot_signal[:, lead_idx]
        lead_min = float(lead_signal.min())
        lead_max = float(lead_signal.max())
        pad = (lead_max - lead_min) * 0.08 or 1.0
        lead_y_ranges.append((lead_min - pad, lead_max + pad))
    for i in range(n_leads_plot):
        fig.add_trace(go.Scatter(x=t_axis, y=plot_signal[:, i], mode='lines',
                                 line=dict(width=1.5, color=ECG_TRACE_COLOR), showlegend=False), row=i + 1, col=1)
    fig.update_layout(height=88 * n_leads_plot, width=int(1380 * zoom_factor),
                      margin=dict(l=44, r=24, t=30, b=40), template='plotly_white',
                      plot_bgcolor=ECG_PAPER_BG, paper_bgcolor=ECG_PAPER_BG,
                      font=dict(family='Instrument Sans, sans-serif', color=ECG_TEXT_COLOR, size=12))
    for ann in fig.layout.annotations:
        ann.font = dict(family='Instrument Sans, sans-serif', color=ECG_TEXT_COLOR, size=12)
    # sumbu waktu: 0,2 s = kotak besar, 0,04 s = kotak kecil
    fig.update_xaxes(showgrid=True, gridcolor=ECG_MAJOR_GRID, gridwidth=1, griddash='solid',
                     tick0=0, dtick=X_MAJOR_S, range=[t_min, t_max],
                     minor=dict(showgrid=True, gridcolor=ECG_MINOR_GRID, gridwidth=0.6, tick0=0, dtick=X_MINOR_S),
                     zeroline=False, linecolor=ECG_BORDER, tickfont=dict(color=ECG_TEXT_COLOR, size=10),
                     tickformat='.1f')
    fig.update_xaxes(title_text='detik', title_font=dict(color=ECG_TEXT_COLOR, size=12), row=n_leads_plot, col=1)
    for lead_idx in range(n_leads_plot):
        y0, y1 = lead_y_ranges[lead_idx]
        span = y1 - y0 or 1.0
        if span <= 12:
            # sinyal wajar (mV): 0,5 mV = kotak besar, 0,1 mV = kotak kecil
            y_major, y_minor = Y_MAJOR_MV, Y_MINOR_MV
        else:
            # amplitudo di luar normal: grid proporsional supaya tidak terlalu rapat
            y_major = span / 6.0
            y_minor = y_major / 5.0
        fig.update_yaxes(showgrid=True, gridcolor=ECG_MAJOR_GRID, gridwidth=1, griddash='solid',
                         tick0=0, dtick=y_major,
                         minor=dict(showgrid=True, gridcolor=ECG_MINOR_GRID, gridwidth=0.6, tick0=0, dtick=y_minor),
                         zeroline=False, linecolor=ECG_BORDER, showticklabels=False,
                         range=[y0, y1], row=lead_idx + 1, col=1)
    if boxes:
        _add_boxes(fig, plot_signal, plot_fs, plot_leads, boxes, lead_y_ranges)
    return fig


def _fmt(v, nd=2):
    return '—' if v is None else f'{v:.{nd}f}'


def _criterion_card(title, formula, value, threshold_txt, met):
    color = CLASS_COLORS['HYP']
    badge = ('memenuhi kriteria', 'var(--bad)') if met else ('di bawah ambang', 'var(--good)')
    return (f'<div style="flex:1 1 280px;background:var(--surface);border:1px solid var(--line);border-top:3px solid {color};'
            f'border-radius:var(--r-md);padding:var(--s-4);box-shadow:var(--shadow-1);">'
            f'<div style="font-size:var(--text-meta);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);font-weight:500;">{title}</div>'
            f'<div style="font-size:var(--text-secondary);color:var(--muted);margin:var(--s-2) 0;">{formula}</div>'
            f'<div style="font-size:1.75rem;font-weight:600;color:var(--text);line-height:1.2;">{value} '
            f'<span style="font-size:var(--text-secondary);color:var(--muted);font-weight:400;">mV</span></div>'
            f'<div style="font-size:var(--text-secondary);color:var(--muted);margin-top:var(--s-2);">ambang {threshold_txt} · '
            f'<span style="color:{badge[1]};font-weight:600;">{badge[0]}</span></div></div>')


def _cornell_both_card(r_avl, s_v3, value, c_male, c_female):
    color = CLASS_COLORS['HYP']

    def row(label, thr, met):
        tag, col = ('memenuhi', 'var(--bad)') if met else ('di bawah ambang', 'var(--good)')
        return (f'<div style="display:flex;justify-content:space-between;gap:12px;font-size:var(--text-secondary);color:var(--muted);margin-top:var(--s-1);">'
                f'<span>{label} &gt; {thr:g} mV</span><span style="color:{col};font-weight:600;">{tag}</span></div>')
    return (f'<div style="flex:1 1 280px;background:var(--surface);border:1px solid var(--line);border-top:3px solid {color};'
            f'border-radius:var(--r-md);padding:var(--s-4);box-shadow:var(--shadow-1);">'
            f'<div style="font-size:var(--text-meta);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);font-weight:500;">Cornell voltage</div>'
            f'<div style="font-size:var(--text-secondary);color:var(--muted);margin:var(--s-2) 0;">R aVL ({_fmt(r_avl)}) + S V3 ({_fmt(s_v3)}) · jenis kelamin tidak ada di .hea</div>'
            f'<div style="font-size:1.75rem;font-weight:600;color:var(--text);line-height:1.2;">{value} '
            f'<span style="font-size:var(--text-secondary);color:var(--muted);font-weight:400;">mV</span></div>'
            f"{row('Laki-laki', CORNELL_MALE_MV, c_male)}{row('Perempuan', CORNELL_FEMALE_MV, c_female)}</div>")


def _render_hyp_panel(findings, hea_units, sex=None):
    st.markdown('<p class="section-title" style="margin-top:var(--s-5);">HYP — kriteria voltase klinis</p>', unsafe_allow_html=True)
    st.caption(FINDING_NOTES['HYP'] + ' Amplitudo diambil dari sinyal dalam mV (setelah gain, baseline, dan satuan di berkas .hea diterapkan), bukan dari input model yang sudah dinormalisasi.')
    if hea_units:
        with st.expander('Penyesuaian satuan dari berkas .hea', expanded=False):
            rows = []
            for u in hea_units:
                f = u['factor']
                rows.append({'Kanal': u['name'], 'Satuan .hea': u['unit'] + ('' if u['unit_given'] else ' (default)'),
                             'Gain (adu/satuan)': u['gain'] if u['gain_given'] else f"{u['gain']:g} (default)",
                             'Baseline (adu)': u['baseline'], 'Faktor → mV': 'tidak dikenali' if f is None else f'{f:g}'})
            render_table(rows)
            st.caption('mV = (nilai ADC − baseline) ÷ gain × faktor satuan.')
    if not findings.get('ok'):
        st.info(findings.get('reason', 'Analisis kriteria tidak dapat dihitung.'))
        return
    hyp = findings['hyp']
    if not hyp.get('available'):
        st.info('Lead yang dibutuhkan tidak tersedia: ' + ', '.join(hyp['missing']) + '.')
        return
    dec = hyp_decision(hyp, sex)
    cards = []
    if 'SL' in hyp and dec and dec['sl_met']:
        cards.append(_criterion_card('Sokolow-Lyon', f"S V1 ({_fmt(hyp['S_V1'])}) + R V5/V6 maks ({_fmt(hyp['R_V56'])})",
                                     _fmt(hyp['SL']), f'&gt; {SOKOLOW_LYON_MV:g} mV', True))
    if 'Cornell' in hyp and dec:
        if sex in ('male', 'female'):
            thr = CORNELL_MALE_MV if sex == 'male' else CORNELL_FEMALE_MV
            label = 'laki-laki' if sex == 'male' else 'perempuan'
            cards.append(_criterion_card('Cornell voltage', f"R aVL ({_fmt(hyp['R_aVL'])}) + S V3 ({_fmt(hyp['S_V3'])})",
                                         _fmt(hyp['Cornell']), f'&gt; {thr:g} mV ({label}, dari .hea)', dec['cornell_met']))
        else:
            cards.append(_cornell_both_card(hyp['R_aVL'], hyp['S_V3'], _fmt(hyp['Cornell']), dec['c_male'], dec['c_female']))
    if cards:
        st.markdown(f"""<div style="display:flex;flex-wrap:wrap;gap:var(--s-4);margin:var(--s-3) 0;">{''.join(cards)}</div>""", unsafe_allow_html=True)
    else:
        st.info('Tidak ada kriteria voltase (Sokolow-Lyon maupun Cornell) yang bisa ditampilkan untuk rekaman ini.')
    if hyp['missing']:
        st.caption('Lead tidak ada di rekaman: ' + ', '.join(hyp['missing']) + ' — kriteria terkait tidak dihitung.')


def render_signal_tab(raw_signal, fs, sig_names, resampled, sr, preds=None, leads_12=None, found_leads=None, hea_units=None, sex=None):
    preds = preds or {}
    st.write('')
    c_show, c_zoom = st.columns(2)
    with c_show:
        show_raw = st.toggle('Sinyal mentah (panjang asli)', value=True)
    with c_zoom:
        plot_zoom = st.select_slider('Lebar grafik', options=['1x', '1.5x', '2x', '2.5x', '3x'], value='2x')
    zoom_factor = float(plot_zoom.replace('x', ''))
    st.caption('Amplitudo dikonversi ke mV berdasarkan gain, baseline, dan satuan di berkas .hea. Grid mengikuti kertas EKG standar: kotak kecil 0,04 detik × 0,1 mV, kotak besar 0,2 detik × 0,5 mV.')
    plot_signal = raw_signal if show_raw else resampled
    plot_leads = sig_names if show_raw else LEAD_NAMES
    plot_fs = fs if show_raw else sr
    n_leads_plot = plot_signal.shape[1]
    std_found = [l for l in found_leads or [] if l in LEAD_NAMES] or None
    analysis_in = leads_12 if show_raw and leads_12 is not None else resampled
    analysis_fs = fs if show_raw and leads_12 is not None else sr
    try:
        findings = analyze_findings(analysis_in, analysis_fs, std_found)
    except Exception as e:
        findings = {'ok': False, 'reason': f'Analisis morfologi gagal: {e}'}
    hyp_findings = findings
    if not show_raw and leads_12 is not None:
        try:
            hyp_findings = analyze_findings(leads_12, fs, std_found)
        except Exception as e:
            hyp_findings = {'ok': False, 'reason': f'Analisis morfologi gagal: {e}'}
    active_box_classes = [c for c in BOX_CLASSES if preds.get(c)]
    boxes = None
    if findings.get('ok') and active_box_classes:
        boxes = {c: findings['boxes'][c] for c in active_box_classes}
    fig = _build_figure(plot_signal, plot_leads, plot_fs, zoom_factor, boxes=boxes)
    st.markdown('<p class="section-title">Temuan pada sinyal</p>', unsafe_allow_html=True)
    if active_box_classes:
        chips = ''.join((f'<span style="display:inline-flex;align-items:center;gap:6px;margin:0 var(--s-3) var(--s-2) 0;font-size:var(--text-secondary);color:var(--text);">'
                         f'<span style="width:12px;height:12px;border:1.8px solid {CLASS_COLORS[c]};background:{_hex_rgba(CLASS_COLORS[c], 0.18)};border-radius:2px;display:inline-block;"></span>'
                         f'<b style="font-weight:600;">{c}</b> {BOX_TITLES[c]}</span>' for c in active_box_classes))
        st.markdown(f'<div>{chips}</div>', unsafe_allow_html=True)
        if findings.get('ok'):
            for c in active_box_classes:
                s = findings['sel'][c]
                lead_txt = ', '.join(s['leads']) or '—'
                tail = '' if s['meets'] else ' · tidak ada lead yang melewati kriteria klasik (kotak putus-putus: lead dengan penyimpangan terbesar)'
                st.caption(f'**{c}** — {FINDING_NOTES[c]} Lead: {lead_txt}{tail}')
            st.caption(f"{findings['n_beats']} denyut terdeteksi · HR ≈ {findings['hr']:.0f} bpm · lebar QRS median ≈ {findings['qrs_ms']:.0f} ms. Kotak menandai gelombang yang diukur (Q, segmen ST–T, atau kompleks QRS) pada setiap denyut; arahkan kursor ke kotak untuk nilai ukur.")
            st.caption('Kotak dibuat dari pengukuran morfologi pada lead yang relevan dengan kelas yang diprediksi model — model tidak mengeluarkan lokasi, sehingga ini bukan peta atensi dan bukan diagnosis.')
        else:
            st.info(findings.get('reason', 'Kotak tidak dapat dibuat untuk rekaman ini.'))
    else:
        st.caption('Model tidak memprediksi MI, STTC, maupun CD pada rekaman ini, sehingga tidak ada kotak yang digambar.')
    st.markdown(f'<p class="wide-plot-hint">Ditampilkan pada lebar {plot_zoom}. Geser ke samping di dalam panel untuk melihat semua {n_leads_plot} lead.</p>', unsafe_allow_html=True)
    plot_html = fig.to_html(include_plotlyjs='cdn', full_html=False, config={'displaylogo': False})
    stage_html = f"""
    <style>
      html, body {{ margin: 0; background: transparent; }}
      .stage {{ overflow-x: auto; overscroll-behavior-x: contain; max-width: 100%;
          border-radius: 12px; border: 1px solid {ECG_BORDER};
          background: {ECG_PAPER_BG}; padding: 6px 6px 2px 6px; }}
      .stage::-webkit-scrollbar {{ height: 8px; }}
      .stage::-webkit-scrollbar-track {{ background: transparent; }}
      .stage::-webkit-scrollbar-thumb {{ background: rgba(200,60,60,0.30); border-radius: 6px; }}
      @media (hover: hover) {{
        .stage::-webkit-scrollbar-thumb:hover {{ background: rgba(200,60,60,0.5); }}
      }}
    </style>
    <div class="stage">
        <div style="width:{int(1380 * zoom_factor)}px;">{plot_html}</div>
    </div>
    """
    components.html(stage_html, height=88 * n_leads_plot + 56, scrolling=False)
    if preds.get('HYP'):
        _render_hyp_panel(hyp_findings, hea_units, sex)
    else:
        st.caption('HYP tidak diprediksi oleh model; kriteria Sokolow-Lyon dan Cornell hanya ditampilkan saat HYP terdeteksi.')