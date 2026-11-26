import streamlit as st

# ---------------------------------------------------------------------------
# Tema: LIGHT lembut (krem hangat, bukan putih murni supaya nggak silau)
#
# Semua nilai warna di bawah berasal dari palette "ECG Light"
# (LCH, preset Tailwind, source: neutral #78746A, primary #3F6C8F,
#  good #2F8A5B, bad #C4483F, warn #B5791C, violet #7B5FC4).
#
# Peta token semantik (Role x Level) -> shade primitif:
#   surface : subtle=neutral-100  base=neutral-50   strong=neutral-200
#   text    : subtle=neutral-600  base=neutral-700  strong=neutral-950
#   border  : subtle=neutral-100  base=neutral-200  strong=neutral-300
#   brand   : subtle=primary-200  base=primary-700  strong=primary-900
#   good/bad/warn/violet : subtle=-100  base=-600  strong=-800
#
# Tiga nilai turunan (bukan shade langsung, hasil campuran antar-shade):
#   --surface #FBF9F4 (sedikit lebih terang dari bg supaya kartu terangkat)
#   --raised  #EFEAE0 (antara neutral-50 dan neutral-100, untuk track/skeleton)
#   --faint   #6E6A60 (neutral-600 digelapkan tipis biar tetap AA di atas krem)
# ---------------------------------------------------------------------------
CUSTOM_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&display=swap');

:root {
  color-scheme: light;

  /* --- primitif (dari get_palette) ------------------------------------- */
  --neutral-50:  #F7F3EB; --neutral-100: #E0DCD3; --neutral-200: #CAC6BC;
  --neutral-300: #B4B0A6; --neutral-600: #767268; --neutral-700: #625E55;
  --neutral-900: #3C3932; --neutral-950: #2A2822;
  --primary-200: #A6CAED; --primary-600: #4B7699; --primary-700: #386283; --primary-900: #163C56;
  --good-100: #A4EDC0;   --good-600: #288154;   --good-800: #005831;
  --bad-100:  #FFBEAD;   --bad-600:  #C34A40;   --bad-800:  #8E2421;
  --warn-100: #FFD186;   --warn-600: #9E6605;   --warn-800: #6E4100;
  --violet-100: #ECCDFF; --violet-600: #7D61C3; --violet-800: #523C91;

  /* --- semantik --------------------------------------------------------- */
  --bg: var(--neutral-50);          /* kanvas halaman */
  --surface: #FBF9F4;               /* kartu / panel */
  --raised: #EFEAE0;                /* track, skeleton, hover ringan */
  --line: rgba(42,40,34,0.10);
  --line-strong: rgba(42,40,34,0.20);
  --highlight: inset 0 1px 0 rgba(255,255,255,0.8);
  --shadow-1: 0 1px 2px rgba(42,40,34,0.05), 0 1px 1px rgba(42,40,34,0.03);

  --text: var(--neutral-950);
  --muted: var(--neutral-700);
  --faint: #6E6A60;

  --ink: var(--neutral-950);        /* tombol utama (gelap) */
  --ink-hover: var(--neutral-900);
  --on-ink: var(--neutral-50);

  --brand: var(--primary-700);
  --good: var(--good-600); --bad: var(--bad-600); --warn: var(--warn-600);
  --violet: var(--violet-600); --blue: var(--primary-600);

  --r-sm: 8px; --r-md: 12px; --r-lg: 16px;

  /* spacing (8pt, mikro 4pt) */
  --s-1: 4px; --s-2: 8px; --s-3: 12px; --s-4: 16px; --s-5: 24px;
  --s-6: 32px; --s-7: 40px; --s-8: 56px; --s-9: 72px;
  --prose: 70ch;

  /* type */
  --font-regular: 400; --font-medium: 500; --font-semibold: 600;
  --text-meta: 0.75rem; --text-secondary: 0.875rem; --text-body: 1rem;
  --text-h3: 1.25rem; --text-h1: clamp(1.75rem, 3.6vw, 2.5rem);
  --leading-tight: 1.2; --leading-body: 1.55; --leading-meta: 1.4;

  /* viewport */
  --vp-narrow: 375px; --vp-medium: 768px; --vp-wide: 1280px;
  --hit: 44px;
  --gutter: clamp(16px, 3.5vw, 64px);

  /* motion */
  --motion-100: 100ms; --motion-150: 150ms; --motion-200: 200ms; --motion-300: 300ms;
  --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  --ease-in: cubic-bezier(0.7, 0, 0.84, 0);
  --ease: var(--ease-out);
}

html, body, [class*="css"], .stApp {
  font-family: 'Instrument Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  font-variant-numeric: tabular-nums;
  font-size: var(--text-body);
  font-weight: var(--font-regular);
  -webkit-font-smoothing: antialiased;
}

#MainMenu, header[data-testid="stHeader"], footer { visibility: hidden; height: 0; }
section[data-testid="stSidebar"] { display: none !important; }

.stApp { background: var(--bg); color: var(--text); }
.stApp p, .stApp label, .stApp li, .stApp span { color: inherit; }

.block-container {
  width: 100%;
  max-width: none !important;
  padding: var(--s-6) var(--gutter) var(--s-9) var(--gutter) !important;
}
div[data-testid="stHorizontalBlock"] { gap: var(--s-5) !important; }
div.element-container { margin-bottom: 0 !important; }

::selection { background: rgba(56,98,131,0.20); color: var(--text); }
:focus-visible { outline: 2px solid var(--brand) !important; outline-offset: 2px; }
hr { border-color: var(--line) !important; }

/* --- Type -------------------------------------------------------------- */
h1, h2, h3, h4, h5 { color: var(--text) !important; font-family: inherit !important; line-height: var(--leading-tight) !important; }
h1 { font-weight: var(--font-semibold) !important; letter-spacing: -0.02em !important;
  font-size: var(--text-h1) !important; margin: 0 !important; padding: 0 !important; max-width: 20em; }
h3, h5 { font-weight: var(--font-medium) !important; font-size: var(--text-h3) !important; }
p { line-height: var(--leading-body); }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; font-size: var(--text-secondary) !important; }

/* --- Hero ---------------------------------------------------------------- */
.hero { padding: 0; margin-bottom: var(--s-7); display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr);
  gap: var(--s-6) var(--s-8); align-items: center; animation: riseIn var(--motion-300) var(--ease-out) both; }
.hero-copy { min-width: 0; }
.hero-eyebrow { margin: 0 0 var(--s-4) 0; font-size: var(--text-meta); line-height: var(--leading-meta);
  letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint); font-weight: var(--font-medium); }
.hero-sub { color: var(--muted); font-size: var(--text-body); margin: var(--s-4) 0 0 0; max-width: var(--prose); line-height: var(--leading-body); }

.ecg-trace-wrap { width: 100%; margin: 0;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 12%, #000 88%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 12%, #000 88%, transparent);
  animation: fadeIn var(--motion-300) var(--ease-out) var(--motion-100) both; }
.ecg-trace-svg { width: 100%; height: auto; display: block; overflow: visible; }
.ecg-trace-path { stroke: var(--brand); stroke-opacity: 0.8; stroke-width: 1.5; stroke-linejoin: round; }

/* --- Section headings ------------------------------------------------------ */
.section-title { font-size: var(--text-h3); font-weight: var(--font-medium); line-height: var(--leading-tight);
  color: var(--text); margin: 0 0 var(--s-2) 0; }
.section-hint { font-size: var(--text-secondary); color: var(--muted); margin: 0 0 var(--s-5) 0; max-width: var(--prose); }

/* --- Controls (target tap >= 44px) ----------------------------------------- */
.stButton > button, button[data-testid="stBaseButton-secondary"] {
  min-height: var(--hit); border-radius: var(--r-sm); font-size: var(--text-body); font-weight: var(--font-medium);
  border: 1px solid var(--line-strong); background: var(--surface); color: var(--text);
  box-shadow: var(--shadow-1);
  transition: background var(--motion-150) var(--ease), border-color var(--motion-150) var(--ease),
              color var(--motion-150) var(--ease), transform var(--motion-150) var(--ease); }

.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  min-height: var(--hit); background: var(--ink); color: var(--on-ink); border: 1px solid var(--ink);
  font-weight: var(--font-semibold); padding: 12px 24px; }
.stButton > button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p { color: var(--on-ink); }
.stButton > button:active { transform: scale(0.98); }

@media (hover: hover) {
  .stButton > button:hover { background: var(--raised); border-color: rgba(42,40,34,0.32); color: var(--text); }
  .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background: var(--ink-hover); border-color: var(--ink-hover); color: var(--on-ink); }
  div[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(42,40,34,0.38) !important; background: var(--raised) !important; }
  div[data-testid="stTabs"] button[role="tab"]:hover { color: var(--text); background: transparent; }
  .dx-row:hover { background: rgba(42,40,34,0.025); }
  .step:hover { border-color: rgba(42,40,34,0.28); }
}

.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] {
  min-height: var(--hit); border-radius: var(--r-sm) !important; background: var(--surface) !important;
  border: 1px solid var(--line) !important; }

div[data-testid="stFileUploader"] label p { color: var(--muted); font-size: var(--text-secondary); }
div[data-testid="stFileUploaderDropzone"] { min-height: var(--hit); background: var(--surface) !important;
  border: 1px dashed var(--line-strong) !important; border-radius: var(--r-md) !important;
  transition: border-color var(--motion-150) var(--ease), background var(--motion-150) var(--ease); }
div[data-testid="stFileUploaderDropzone"] small, div[data-testid="stFileUploaderDropzone"] span { color: var(--muted) !important; font-size: var(--text-secondary); }
div[data-testid="stFileUploaderFile"] { color: var(--text); }

div[role="radiogroup"] label { min-height: var(--hit); display: inline-flex; align-items: center;
  font-size: var(--text-body); color: var(--muted); transition: color var(--motion-150) var(--ease); }
div[role="radiogroup"] label:has(input:checked) { color: var(--text); }
div[data-testid="stToggle"] label { min-height: var(--hit); display: inline-flex; align-items: center; }
div[data-testid="stToggle"] label p { font-size: var(--text-secondary); color: var(--muted); }
div[data-testid="stSlider"] label p { font-size: var(--text-secondary); color: var(--muted); }

div[data-testid="stAlert"] { border-radius: var(--r-md); border: 1px solid var(--line-strong); background: var(--surface) !important;
  box-shadow: var(--highlight), var(--shadow-1); animation: riseIn var(--motion-200) var(--ease) both; }
div[data-testid="stAlert"] > div { background: transparent !important; }
div[data-testid="stAlert"] p { color: var(--text); font-size: var(--text-secondary); max-width: var(--prose); }
div[data-testid="stToast"] { background: var(--surface); border: 1px solid var(--line-strong); box-shadow: var(--shadow-1); }

div[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line) !important; border-radius: var(--r-md); box-shadow: var(--highlight); }
div[data-testid="stExpander"] summary p { color: var(--text); }

/* chip kecil di tab Alur Model */
.legend-chip { display: inline-flex; align-items: center; gap: var(--s-2); padding: 2px 10px; border-radius: 999px;
  background: var(--raised); border: 1px solid var(--line); font-size: var(--text-secondary); color: var(--text); }
.legend-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

/* --- Tabs ----------------------------------------------------------------- */
div[data-testid="stTabs"] { margin-top: var(--s-2); }
div[data-testid="stTabs"] button[role="tab"] { min-height: var(--hit); font-weight: var(--font-medium); color: var(--muted);
  font-size: var(--text-body); padding: 0 var(--s-1); margin-right: var(--s-5); transition: color var(--motion-150) var(--ease); }
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--text); }
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--brand) !important; height: 2px !important;
  transition: transform var(--motion-200) var(--ease), width var(--motion-200) var(--ease) !important; }
div[data-testid="stTabs"] [data-baseweb="tab-border"] { background-color: var(--line) !important; }
div[data-testid="stTabs"] [role="tablist"] { gap: 0; }
div[data-testid="stTabs"] [role="tabpanel"] { animation: riseIn var(--motion-200) var(--ease) both; }

/* --- Progress (tinggi tetap; hanya transform yang beranimasi) --------------- */
.scan-banner { margin: var(--s-5) 0 var(--s-2) 0; min-height: 40px; }
.scan-track { height: 3px; background: var(--raised); overflow: hidden; border-radius: 3px; }
.scan-fill { height: 100%; width: 100%; background: var(--brand); transform-origin: left center;
  transition: transform var(--motion-300) var(--ease); }
.scan-label { margin-top: var(--s-3); font-size: var(--text-secondary); color: var(--muted); }

/* --- Recording summary ------------------------------------------------------- */
.meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); margin: 0 0 var(--s-6) 0; padding: 0;
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); box-shadow: var(--highlight), var(--shadow-1);
  overflow: hidden; animation: riseIn var(--motion-300) var(--ease) both; }
.meta div { display: flex; flex-direction: column; gap: var(--s-1); padding: var(--s-4) var(--s-5);
  border-left: 1px solid var(--line); }
.meta div:first-child { border-left: 0; }
.meta dt { font-size: var(--text-meta); line-height: var(--leading-meta); color: var(--faint); }
.meta dd { margin: 0; font-size: var(--text-body); color: var(--text); font-weight: var(--font-medium); }

/* --- Verdict + diagnosis rows ---------------------------------------------- */
.verdict { margin: var(--s-2) 0 var(--s-5) 0; animation: riseIn var(--motion-300) var(--ease) both; }
.verdict-label { font-size: var(--text-meta); line-height: var(--leading-meta); letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--faint); font-weight: var(--font-medium); margin: 0 0 var(--s-2) 0; }
.verdict-value { display: flex; flex-wrap: wrap; gap: var(--s-2) 32px; margin: 0; font-size: clamp(1.75rem, 3vw, 2.25rem);
  font-weight: var(--font-semibold); letter-spacing: -0.015em; line-height: var(--leading-tight); color: var(--text); }
.verdict-value.none { color: var(--muted); }
.verdict-item { display: inline-flex; align-items: center; gap: var(--s-3); }
.verdict-item i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }

.dx-list { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md);
  box-shadow: var(--highlight), var(--shadow-1); overflow: hidden; }
.dx-row { display: grid; grid-template-columns: minmax(160px, 240px) 1fr 64px minmax(112px, 144px);
  align-items: center; gap: var(--s-5); padding: var(--s-5); border-top: 1px solid var(--line);
  transition: background var(--motion-150) var(--ease);
  animation: riseIn var(--motion-200) var(--ease-out) both; animation-delay: var(--d, 0s); }
.dx-row:first-child { border-top: 0; }
.dx-name { display: flex; flex-direction: column; gap: var(--s-1); min-width: 0; }
.dx-code { display: inline-flex; align-items: center; gap: var(--s-3); font-size: var(--text-body); font-weight: var(--font-semibold); color: var(--muted); }
.dx-code i { width: 8px; height: 8px; border-radius: 50%; background: var(--c); opacity: 0.55; display: inline-block; }
.dx-long { font-size: var(--text-secondary); color: var(--faint); padding-left: 20px; }
.dx-row.active .dx-code { color: var(--text); }
.dx-row.active .dx-code i { opacity: 1; }
.dx-row.active .dx-long { color: var(--muted); }

.dx-bar { position: relative; height: 5px; background: var(--raised); border-radius: 5px; }
.dx-fill { position: absolute; left: 0; top: 0; bottom: 0; background: var(--c); border-radius: 5px; opacity: 0.45;
  transform-origin: left center;
  animation: barGrow var(--motion-300) var(--ease) both; animation-delay: calc(var(--d, 0s) + 100ms); }
.dx-row.active .dx-fill { opacity: 1; }
.dx-tick { position: absolute; top: -4px; width: 2px; height: 13px; background: var(--text); opacity: 0; border-radius: 1px;
  animation: tickIn var(--motion-200) var(--ease) both; animation-delay: calc(var(--d, 0s) + 200ms); }

.dx-pct { text-align: right; font-size: var(--text-h3); font-weight: var(--font-medium); color: var(--muted); }
.dx-row.active .dx-pct { color: var(--text); }
.dx-state { text-align: right; display: flex; flex-direction: column; gap: 2px; font-size: var(--text-secondary); color: var(--faint); }
.dx-state b { font-weight: var(--font-medium); color: var(--faint); }
.dx-row.active .dx-state b { color: var(--c); }
.dx-state span { font-size: var(--text-meta); line-height: var(--leading-meta); color: var(--faint); }
.dx-note { font-size: var(--text-secondary); color: var(--faint); margin: var(--s-4) 0 0 0; max-width: var(--prose); }

/* --- Signal panel --------------------------------------------------------------- */
.wide-plot-hint { color: var(--faint); font-size: var(--text-secondary); margin: var(--s-4) 0 var(--s-3) 0; max-width: var(--prose); }

/* --- Empty state -------------------------------------------------------------------- */
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: var(--s-4); margin-top: var(--s-7); }
.step { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); box-shadow: var(--highlight), var(--shadow-1);
  padding: var(--s-5); transition: border-color var(--motion-150) var(--ease);
  animation: riseIn var(--motion-300) var(--ease) both; animation-delay: var(--d, 0s); }
.step-num { font-size: var(--text-secondary); color: var(--brand); font-weight: var(--font-semibold); }
.step-title { font-size: var(--text-body); font-weight: var(--font-medium); color: var(--text); margin: var(--s-2) 0; }
.step-desc { font-size: var(--text-secondary); color: var(--muted); line-height: var(--leading-body); margin: 0; }

.legend { margin-top: var(--s-8); }
.legend-title { font-size: var(--text-h3); font-weight: var(--font-medium); line-height: var(--leading-tight); color: var(--text); margin: 0 0 var(--s-4) 0; }
.legend-grid { display: flex; flex-wrap: wrap; gap: var(--s-3) 32px; }
.legend-item { display: inline-flex; align-items: center; gap: var(--s-3); font-size: var(--text-secondary); color: var(--muted); }
.legend-item i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.legend-item b { color: var(--text); font-weight: var(--font-semibold); }

.disclaimer { margin: var(--s-7) 0 0 0; padding-top: var(--s-4); border-top: 1px solid var(--line);
  font-size: var(--text-meta); line-height: var(--leading-meta); color: var(--faint); max-width: var(--prose); }

/* --- Loader: tombol sibuk (inline, 100ms-1s) ---------------------------------------------- */
.stApp[data-test-script-state="running"] button[data-testid="stBaseButton-primary"] {
  pointer-events: none; position: relative; }
.stApp[data-test-script-state="running"] button[data-testid="stBaseButton-primary"]::after {
  content: ""; position: absolute; right: var(--s-4); top: 50%; width: 16px; height: 16px; margin-top: -8px;
  border: 2px solid rgba(247,243,235,0.30); border-top-color: var(--on-ink); border-radius: 50%;
  opacity: 0; animation: spinIn var(--motion-150) var(--ease-out) var(--motion-100) forwards, spin 800ms linear var(--motion-100) infinite; }

/* --- Loader: skeleton (> 1 dtk), geometri sama dengan hasil ------------------------------ */
.sk { display: block; background: var(--raised); border-radius: var(--r-sm); }
.sk-meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); margin: 0 0 var(--s-6) 0;
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; }
.sk-meta > div { display: flex; flex-direction: column; gap: var(--s-2); padding: var(--s-4) var(--s-5); border-left: 1px solid var(--line); }
.sk-meta > div:first-child { border-left: 0; }
.sk-line { height: 12px; width: 60%; } .sk-line.s { width: 40%; height: 10px; } .sk-line.l { height: 16px; width: 80%; }
.sk-body { display: grid; grid-template-columns: minmax(220px, 2fr) 5fr; gap: var(--s-6); align-items: start; }
.sk-verdict { display: flex; flex-direction: column; gap: var(--s-3); padding-top: var(--s-2); }
.sk-verdict .sk-line.xl { height: 32px; width: 70%; }
.sk-list { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; }
.sk-row { display: grid; grid-template-columns: minmax(160px, 240px) 1fr 64px minmax(112px, 144px); gap: var(--s-5);
  align-items: center; padding: var(--s-5); border-top: 1px solid var(--line); min-height: 90px; }
.sk-row:first-child { border-top: 0; }
.sk-row .sk-bar { height: 4px; }
@media (prefers-reduced-motion: no-preference) {
  .sk { animation: shimmer 1.5s ease-in-out infinite; }
}

/* --- Motion (hanya opacity dan transform) ------------------------------------------------- */
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes spinIn { to { opacity: 1; } }
@keyframes shimmer { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }
@keyframes fadeIn { from { opacity: 0; } }
@keyframes riseIn { from { opacity: 0; transform: translateY(6px); } }
@keyframes barGrow { from { transform: scaleX(0); } }
@keyframes tickIn { to { opacity: 0.7; } }

/* --- Narrow (< 768px) ----------------------------------------------------------------- */
@media (max-width: 767.98px) {
  :root { --gutter: 16px; }
  .block-container { padding-top: var(--s-5) !important; }
  .hero { margin-bottom: var(--s-6); grid-template-columns: 1fr; }
  .sk-body { grid-template-columns: 1fr; }
  .sk-row { grid-template-columns: 1fr auto; gap: var(--s-3) var(--s-4); padding: var(--s-4); min-height: 0; }
  .sk-row .sk-bar { grid-column: 1 / -1; grid-row: 2; }
  .sk-row .sk-line.l:last-child { display: none; }
  .meta { grid-template-columns: 1fr 1fr; }
  .meta div { padding: var(--s-3) var(--s-4); }
  .meta div:nth-child(odd) { border-left: 0; }
  .meta div:nth-child(n+3) { border-top: 1px solid var(--line); }
  .dx-row { grid-template-columns: 1fr auto; gap: var(--s-3) var(--s-4); padding: var(--s-4); }
  .dx-bar { grid-column: 1 / -1; grid-row: 2; }
  .dx-pct { grid-row: 1; grid-column: 2; }
  .dx-state { grid-column: 1 / -1; grid-row: 3; text-align: left; flex-direction: row; gap: var(--s-3); align-items: baseline; }
  .steps { gap: var(--s-3); }
  .step { padding: var(--s-4); }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-delay: 0ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }
  .hero, .meta, .verdict, .dx-row, .step, div[data-testid="stAlert"], div[data-testid="stTabs"] [role="tabpanel"] {
    animation: fadeIn var(--motion-100) ease both !important; animation-delay: 0ms !important; }
  .dx-fill { animation: none !important; }
  .dx-tick { opacity: 0.7; animation: none !important; }
  .scan-fill { transition: none !important; }
  .stApp[data-test-script-state="running"] button[data-testid="stBaseButton-primary"]::after { animation: spinIn var(--motion-100) ease forwards; }
}
"""


def inject_css():
    st.markdown(f'<style>{CUSTOM_CSS}</style>', unsafe_allow_html=True)