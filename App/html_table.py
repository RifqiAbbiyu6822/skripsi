import html
import streamlit as st


def _records(data):
    if hasattr(data, "to_dict"):
        return data.astype(str).to_dict(orient="records")
    return list(data)


def render_table(data):
    """Tabel HTML ringan: mengikuti token CSS light (tidak bergantung tema Streamlit)."""
    rows = _records(data)
    if not rows:
        return
    cols = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = []
    for r in rows:
        tds = []
        for c in cols:
            v = str(r.get(c, ""))
            if v == "AKTIF":
                cell = '<span class="pill on">AKTIF</span>'
            elif v == "tidak aktif":
                cell = '<span class="pill off">tidak aktif</span>'
            else:
                cell = html.escape(v)
            tds.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(
        f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>',
        unsafe_allow_html=True,
    )