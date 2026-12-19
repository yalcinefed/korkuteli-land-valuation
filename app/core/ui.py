"""Page styling, the page header and input widgets used on several pages."""

import html

import streamlit as st

from core import config as cfg

COLORS = {
    "light": {"ink": "#1A2233", "muted": "#5A6578", "line": "#D9DEE7", "card": "#FFFFFF", "accent": "#1D4E89",
              "gold": "#E9B949", "shadow": "rgba(20,33,61,.10)", "chip": "#E7EDF7"},
    "dark": {"ink": "#E4E8F0", "muted": "#9AA5B8", "line": "#2A3446", "card": "#151C2A", "accent": "#7FAEEA",
             "gold": "#E9B949", "shadow": "rgba(0,0,0,.45)", "chip": "#1E2A40"},
}


def mode() -> str:
    theme = getattr(st.context, "theme", None)
    return "dark" if theme is not None and theme.type == "dark" else "light"


def colors() -> dict[str, str]:
    return COLORS[mode()]


def style() -> None:
    c = colors()
    st.html(f"""
<style>
:root {{
  --kv-ink: {c['ink']}; --kv-muted: {c['muted']}; --kv-line: {c['line']}; --kv-card: {c['card']};
  --kv-accent: {c['accent']}; --kv-gold: {c['gold']}; --kv-shadow: {c['shadow']}; --kv-chip: {c['chip']};
}}
.block-container {{ padding-top: 4.2rem; max-width: 1500px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.015em; }}

.kv-head h1 {{ font-size: 1.75rem; line-height: 1.2; margin: 0 0 .35rem; padding: 0; color: var(--kv-ink); }}
.kv-head .kv-meta {{ color: var(--kv-muted); font-size: .88rem; line-height: 1.6; }}
.kv-head .kv-meta b {{ color: var(--kv-ink); font-weight: 600; }}
.kv-head .kv-meta a {{ color: var(--kv-ink); text-underline-offset: 3px; }}
.kv-chip {{
  display: inline-block; padding: 1px 9px; border-radius: 6px; font-size: .78rem; font-weight: 600;
  background: var(--kv-chip); color: var(--kv-accent); border: 1px solid var(--kv-line);
}}
.kv-stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }}
.kv-stat {{
  background: var(--kv-card); border: 1px solid var(--kv-line); border-radius: 12px; padding: 10px 14px;
  transition: transform .18s ease, box-shadow .18s ease;
}}
.kv-stat:hover {{ transform: translateY(-2px); box-shadow: 0 8px 20px var(--kv-shadow); }}
.kv-stat b {{ display: block; font-family: 'Space Grotesk', sans-serif; font-size: 1.35rem; font-weight: 600; color: var(--kv-ink); }}
.kv-stat span {{ font-size: .78rem; color: var(--kv-muted); }}

.kv-page {{ margin: 1.6rem 0 .5rem; border-top: 1px solid var(--kv-line); padding-top: 1.1rem; }}
.kv-page h2 {{ font-size: 1.6rem; margin: 0; padding: 0; color: var(--kv-ink); }}
.kv-page p {{ color: var(--kv-muted); margin: .35rem 0 0; max-width: 72ch; }}

.kv-legend {{
  background: var(--kv-card); border: 1px solid var(--kv-line); border-radius: 12px; padding: 12px 14px; color: var(--kv-ink);
}}
.kv-legend .kv-row {{ display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: .84rem; }}
.kv-legend .kv-sw {{ width: 22px; height: 12px; border-radius: 3px; flex: none; box-shadow: inset 0 0 0 1px rgba(0,0,0,.2); }}
.kv-legend .kv-title {{ font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: .9rem; margin-bottom: 6px; }}

.kv-verdict {{ border-radius: 12px; padding: 16px 18px; animation: kv-pop .35s ease-out both; }}
.kv-verdict .kv-big {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; line-height: 1.1; }}
.kv-verdict .kv-sub {{ opacity: .95; margin-top: 4px; }}

.kv-file {{
  background: var(--kv-card); border: 1px solid var(--kv-line); border-radius: 12px; padding: 14px 16px 6px;
  transition: transform .18s ease, box-shadow .18s ease;
}}
.kv-file:hover {{ transform: translateY(-2px); box-shadow: 0 8px 22px var(--kv-shadow); }}
.kv-file .kv-ext {{
  display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: .72rem; font-weight: 500;
  padding: 1px 7px; border-radius: 5px; background: var(--kv-chip); color: var(--kv-accent);
}}
.kv-file h4 {{ margin: .5rem 0 .2rem; font-size: 1.02rem; padding: 0; color: var(--kv-ink); }}
.kv-file p {{ color: var(--kv-muted); font-size: .84rem; margin: 0 0 .4rem; }}

[data-testid="stMetric"] {{
  background: var(--kv-card); border: 1px solid var(--kv-line); border-radius: 12px; padding: 12px 16px;
  transition: transform .18s ease, box-shadow .18s ease;
}}
[data-testid="stMetric"]:hover {{ transform: translateY(-2px); box-shadow: 0 8px 20px var(--kv-shadow); }}
[data-testid="stMetricValue"] {{ font-family: 'Space Grotesk', sans-serif; font-weight: 600; }}

.stButton button, .stDownloadButton button, .stFormSubmitButton button {{
  font-weight: 600; transition: transform .15s ease, box-shadow .15s ease;
}}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {{
  transform: translateY(-1px); box-shadow: 0 6px 16px var(--kv-shadow);
}}
.stButton button:active, .stDownloadButton button:active, .stFormSubmitButton button:active {{
  transform: translateY(1px) scale(.98); box-shadow: none;
}}
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible {{ outline: 3px solid var(--kv-gold) !important; outline-offset: 2px; }}

[data-testid="stSidebarNavLink"] {{ border-radius: 8px; transition: padding .15s ease; }}
[data-testid="stSidebarNavLink"]:hover {{ padding-left: 1.1rem; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ box-shadow: inset 3px 0 0 var(--kv-gold); }}

iframe[title="streamlit_folium.st_folium"] {{
  border-radius: 12px; border: 1px solid var(--kv-line) !important; box-shadow: 0 4px 18px var(--kv-shadow);
}}
[data-testid="stVegaLiteChart"] {{
  background: var(--kv-card); border: 1px solid var(--kv-line); padding: 10px 8px 4px; border-radius: 12px;
}}
[data-baseweb="tab"] {{ font-weight: 600; }}

@keyframes kv-pop {{ from {{ opacity: 0; transform: scale(.97); }} to {{ opacity: 1; transform: none; }} }}
@media (max-width: 900px) {{ .kv-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>""")


def header(model_label: str, stats: list[tuple[str, str]]) -> None:
    team = ", ".join(f"<b>{html.escape(n)}</b> ({no})" for n, no in cfg.STUDENTS)
    cells = "".join(f'<div class="kv-stat"><b>{html.escape(v)}</b><span>{html.escape(k)}</span></div>'
                    for k, v in stats)
    links = " · ".join(f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(name)}</a>'
                       for name, url in cfg.LINKS.items() if url)
    links = f"<br>{links}" if links else ""
    st.html(f"""
    <section class="kv-head">
      <h1>{html.escape(cfg.PROJECT_TITLE)}</h1>
      <div class="kv-meta">{html.escape(cfg.COURSE)} · {html.escape(cfg.STUDY_AREA)}<br>
        {team} · Supervisor: <b>{html.escape(cfg.SUPERVISOR)}</b><br>
        Model <span class="kv-chip">{html.escape(model_label)}</span> · {html.escape(cfg.DISCLAIMER)}{links}</div>
      <div class="kv-stats">{cells}</div>
    </section>""")


def page_header(title: str, text: str = "") -> None:
    para = f"<p>{html.escape(text)}</p>" if text else ""
    st.html(f'<div class="kv-page"><h2>{html.escape(title)}</h2>{para}</div>')


def verdict(value_class: str, ratio: float) -> None:
    color = cfg.CLASS_COLORS[value_class]
    ink = "#14213D" if value_class == "Fair" else "#FFFFFF"
    st.html(f'<div class="kv-verdict" role="status" style="background:{color};color:{ink}">'
            f'<div class="kv-big">{cfg.CLASS_SYMBOLS[value_class]} {value_class}</div>'
            f'<div class="kv-sub">Asking price is <b>{ratio:+.0%}</b> compared with the predicted value.</div></div>')


def file_card(ext: str, title: str, text: str) -> None:
    st.html(f'<div class="kv-file"><span class="kv-ext">{html.escape(ext)}</span>'
            f'<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>')


def group_select(key: str, label: str = "Zoning (imar) group", default: str = "tarla_arazi") -> str:
    keys = list(cfg.GROUPS)
    return st.selectbox(label, keys, index=keys.index(default), format_func=cfg.GROUPS.get, key=key)


def area_input(key: str, value: float, label: str = "Parcel area (m²)") -> float:
    return st.number_input(label, min_value=50.0, max_value=500_000.0, value=float(round(value)), step=50.0,
                           format="%.0f", key=key)


def tapu_select(key: str) -> int:
    return st.selectbox("Tapu (title deed)", [1, 0], key=key,
                        format_func=lambda v: "Müstakil Tapulu" if v else "Hisseli / other")


def basemap_toggle(key: str) -> bool:
    return st.toggle("OpenStreetMap basemap", value=True, key=key)
