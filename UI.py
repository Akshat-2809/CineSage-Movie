import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

st.set_page_config(page_title="CineSage · Movie Extractor", page_icon="🎬", layout="centered")

# ── Global page CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg:      #f0f2ff;
    --card:    #ffffff;
    --accent:  #6c63ff;
    --accent2: #a78bfa;
    --text:    #1e1b4b;
    --muted:   #6b7280;
    --border:  #e5e7eb;
    --shadow:  0 6px 30px rgba(108,99,255,0.13);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text);
}

/* ── Animated page background blobs ── */
body::before, body::after {
    content: '';
    position: fixed;
    border-radius: 50%;
    filter: blur(90px);
    opacity: 0.18;
    z-index: 0;
    animation: float 9s ease-in-out infinite alternate;
}
body::before {
    width: 520px; height: 520px;
    background: radial-gradient(circle, #6c63ff, #a78bfa);
    top: -120px; left: -120px;
}
body::after {
    width: 420px; height: 420px;
    background: radial-gradient(circle, #f472b6, #a78bfa);
    bottom: -100px; right: -100px;
    animation-delay: 3s;
}

/* ── Header ── */
.cine-header {
    text-align: center;
    padding: 3rem 0 1.5rem;
    animation: fadeDown 0.8s cubic-bezier(.22,1,.36,1) both;
}
.cine-header h1 {
    font-size: 3.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6c63ff 0%, #a78bfa 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-size: 200% 200%;
    animation: gradientShift 5s ease infinite;
    margin-bottom: 0.4rem;
    letter-spacing: -0.5px;
}
.cine-header p {
    color: var(--muted);
    font-size: 1.2rem;
    font-weight: 400;
    margin: 0;
    animation: fadeIn 1.2s ease both;
    animation-delay: 0.3s;
}

/* ── Divider ── */
.cine-divider {
    height: 3px;
    background: linear-gradient(90deg, transparent, #6c63ff, #a78bfa, #f472b6, transparent);
    border: none;
    border-radius: 99px;
    margin: 1rem auto 2.5rem;
    width: 50%;
    animation: expandWidth 1s ease both;
    animation-delay: 0.5s;
}

/* ── Input card ── */
.input-card {
    background: var(--card);
    border-radius: 24px;
    padding: 2.4rem 2.8rem;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    animation: slideUp 0.7s cubic-bezier(.22,1,.36,1) both;
    animation-delay: 0.2s;
    width: 100%;
    margin: 0 auto 2rem;
}

/* ── Textarea ── */
textarea {
    border-radius: 14px !important;
    border: 1.5px solid var(--border) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.05rem !important;
    line-height: 1.7 !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
    background: #fafbff !important;
    padding: 0.9rem 1.1rem !important;
}
textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 4px rgba(108,99,255,0.12) !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}

/* ── Button ── */
div.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6c63ff 0%, #a78bfa 100%);
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.9rem 2rem !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px;
    cursor: pointer;
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
    box-shadow: 0 5px 18px rgba(108,99,255,0.4) !important;
    animation: pulse 3s ease-in-out infinite;
}
div.stButton > button:hover {
    transform: translateY(-3px) scale(1.01) !important;
    box-shadow: 0 10px 28px rgba(108,99,255,0.5) !important;
    filter: brightness(1.08) !important;
}
div.stButton > button:active { transform: translateY(0) !important; }

/* ── Error ── */
.error-card {
    background: #fff1f2;
    border: 1.5px solid #fca5a5;
    border-radius: 16px;
    padding: 1.3rem 1.7rem;
    color: #991b1b;
    font-size: 1rem;
    animation: shake 0.4s ease both;
    max-width: 860px;
    margin: 0 auto;
}

/* ── Animations ── */
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-30px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(35px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes expandWidth {
    from { width: 0%; opacity: 0; }
    to   { width: 50%; opacity: 1; }
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes float {
    from { transform: translateY(0px) scale(1); }
    to   { transform: translateY(30px) scale(1.05); }
}
@keyframes pulse {
    0%, 100% { box-shadow: 0 5px 18px rgba(108,99,255,0.4); }
    50%       { box-shadow: 0 5px 28px rgba(108,99,255,0.65); }
}
@keyframes shake {
    0%,100% { transform: translateX(0); }
    20%     { transform: translateX(-6px); }
    40%     { transform: translateX(6px); }
    60%     { transform: translateX(-4px); }
    80%     { transform: translateX(4px); }
}

#MainMenu, footer, header { visibility: hidden; }

/* ── Responsive ── */
@media (max-width: 768px) {
    .cine-header h1  { font-size: 2.3rem; }
    .cine-header p   { font-size: 1rem; }
    .cine-divider    { width: 80%; }
    .input-card      { padding: 1.5rem 1.2rem; border-radius: 18px; }
    .error-card      { padding: 1rem 1.2rem; font-size: 0.95rem; }
    div.stButton > button { font-size: 1rem !important; padding: 0.8rem 1.2rem !important; }
    body::before     { width: 280px; height: 280px; }
    body::after      { width: 220px; height: 220px; }
}
@media (max-width: 480px) {
    .cine-header     { padding: 1.8rem 0 1rem; }
    .cine-header h1  { font-size: 1.9rem; }
    .input-card      { padding: 1.2rem 1rem; border-radius: 14px; }
}
</style>
""", unsafe_allow_html=True)

# ── Card CSS (runs inside iframe) ──────────────────────────────────────────────
CARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Inter', sans-serif;
    background: #f0f2ff;
    padding: 10px 6px 16px;
}

/* ── Card wrapper ── */
.movie-card {
    background: #ffffff;
    border-radius: 28px;
    padding: 2.6rem 3rem;
    box-shadow: 0 12px 50px rgba(108,99,255,0.18), 0 2px 8px rgba(0,0,0,0.04);
    border: 1px solid #e5e7eb;
    position: relative;
    overflow: hidden;
    animation: popIn 0.65s cubic-bezier(0.175,0.885,0.32,1.275) both;
}

/* Rainbow top bar */
.movie-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 6px;
    background: linear-gradient(90deg, #6c63ff, #a78bfa, #f472b6, #fb923c, #a78bfa, #6c63ff);
    background-size: 300% 100%;
    animation: shimmer 4s linear infinite;
    border-radius: 28px 28px 0 0;
}

/* Top watermark icon */
.movie-card::after {
    content: '🎬';
    position: absolute;
    top: 1.4rem; right: 1.6rem;
    font-size: 2.8rem;
    opacity: 0.07;
    pointer-events: none;
    line-height: 1;
}

/* ── Title row ── */
.title-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1.2rem;
    margin-bottom: 0.7rem;
    flex-wrap: wrap;
}
.movie-title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #1e1b4b;
    line-height: 1.15;
    letter-spacing: -0.5px;
    animation: slideRight 0.5s ease both;
    animation-delay: 0.15s;
}
.year-badge {
    background: linear-gradient(135deg, #ede9fe, #f5f3ff);
    color: #6c63ff;
    border: 1.5px solid #a78bfa;
    border-radius: 99px;
    padding: 0.35rem 1.1rem;
    font-size: 1rem;
    font-weight: 700;
    white-space: nowrap;
    align-self: center;
    animation: popBadge 0.5s cubic-bezier(0.175,0.885,0.32,1.275) both;
    animation-delay: 0.3s;
}

/* ── Rating ── */
.rating-row {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 1.4rem;
}
.stars {
    color: #f59e0b;
    font-size: 1.4rem;
    letter-spacing: 2px;
    animation: starPop 0.6s ease both;
    animation-delay: 0.4s;
}
.rating-num {
    font-weight: 700;
    color: #4b5563;
    font-size: 1.05rem;
}
.rating-bar-wrap {
    flex: 1;
    height: 7px;
    background: #e5e7eb;
    border-radius: 99px;
    overflow: hidden;
    max-width: 180px;
}
.rating-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f59e0b, #fbbf24);
    animation: barGrow var(--bar-dur, 1s) ease both;
    animation-delay: 0.5s;
}

/* ── Genre chips ── */
.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-bottom: 1.6rem;
}
.chip {
    background: linear-gradient(135deg, #ede9fe, #f5f3ff);
    color: #6c63ff;
    border: 1px solid #c4b5fd;
    border-radius: 99px;
    padding: 0.35rem 1rem;
    font-size: 0.88rem;
    font-weight: 600;
    animation: chipPop 0.4s cubic-bezier(0.175,0.885,0.32,1.275) both;
}

/* ── Divider ── */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #e5e7eb, transparent);
    margin: 1.4rem 0;
}

/* ── Meta grid ── */
.meta-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.3rem 3rem;
    margin-bottom: 0;
}
.meta-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #9ca3af;
    margin-bottom: 0.35rem;
}
.meta-value {
    font-size: 1.05rem;
    font-weight: 600;
    color: #1e1b4b;
    line-height: 1.5;
}
.cast-value {
    font-size: 0.98rem;
    color: #374151;
    font-weight: 400;
    line-height: 1.6;
}

/* ── Summary ── */
.summary-wrap {
    margin-top: 1.4rem;
    animation: fadeIn 0.6s ease both;
    animation-delay: 0.6s;
}
.summary-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #9ca3af;
    margin-bottom: 0.6rem;
}
.summary-text {
    font-size: 1.05rem;
    line-height: 1.85;
    color: #374151;
    background: linear-gradient(135deg, #f8f7ff, #faf5ff);
    border-left: 4px solid #a78bfa;
    padding: 1.1rem 1.4rem;
    border-radius: 0 14px 14px 0;
}

/* ── Animations ── */
@keyframes popIn {
    from { opacity: 0; transform: scale(0.91) translateY(22px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes shimmer {
    from { background-position: 0% 0%; }
    to   { background-position: 300% 0%; }
}
@keyframes slideRight {
    from { opacity: 0; transform: translateX(-18px); }
    to   { opacity: 1; transform: translateX(0); }
}
@keyframes popBadge {
    from { opacity: 0; transform: scale(0.6); }
    to   { opacity: 1; transform: scale(1); }
}
@keyframes starPop {
    from { opacity: 0; transform: scale(0.5) rotate(-15deg); }
    to   { opacity: 1; transform: scale(1) rotate(0deg); }
}
@keyframes barGrow {
    from { width: 0%; }
    to   { width: var(--bar-width, 80%); }
}
@keyframes chipPop {
    from { opacity: 0; transform: scale(0.7) translateY(8px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}

/* ── Responsive card ── */
@media (max-width: 700px) {
    body { padding: 6px 4px 12px; }
    .movie-card { padding: 1.8rem 1.4rem; border-radius: 20px; }
    .movie-title { font-size: 1.7rem; }
    .meta-grid { grid-template-columns: 1fr; gap: 1rem 0; }
    .rating-bar-wrap { display: none; }
    .stars { font-size: 1.2rem; }
    .rating-num { font-size: 0.95rem; }
    .summary-text { font-size: 0.97rem; padding: 0.9rem 1rem; }
    .chip { font-size: 0.82rem; padding: 0.3rem 0.8rem; }
    .year-badge { font-size: 0.88rem; padding: 0.25rem 0.85rem; }
    .movie-card::after { font-size: 2rem; top: 1rem; right: 1rem; }
}
@media (max-width: 440px) {
    .movie-card { padding: 1.4rem 1rem; border-radius: 16px; }
    .movie-title { font-size: 1.45rem; letter-spacing: 0; }
    .title-row { gap: 0.6rem; }
    .summary-text { font-size: 0.92rem; line-height: 1.7; }
}
</style>
"""

# ── Pydantic model & LLM chain ─────────────────────────────────────────────────
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genres: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

@st.cache_resource(show_spinner=False)
def get_chain():
    model  = ChatMistralAI(model="mistral-small-latest")
    parser = PydanticOutputParser(pydantic_object=Movie)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract movie information from the paragraph.\n\n{format_instructions}"),
        ("human", "{paragraph}")
    ])
    return model, parser, prompt

def extract_movie(paragraph: str) -> Movie:
    model, parser, prompt = get_chain()
    res = model.invoke(prompt.invoke({
        "paragraph": paragraph,
        "format_instructions": parser.get_format_instructions()
    }))
    return parser.parse(res.content)

def rating_stars(r: float) -> str:
    full  = int(r / 2)
    half  = 1 if (r / 2 - full) >= 0.5 else 0
    empty = 5 - full - half
    return "★" * full + ("½" if half else "") + "☆" * empty

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="cine-header">
    <h1>🎬 CineSage</h1>
    <p>Paste any paragraph about a movie and let AI extract its details instantly.</p>
</div>
<hr class="cine-divider">
""", unsafe_allow_html=True)

# ── Input ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="input-card">', unsafe_allow_html=True)
paragraph = st.text_area(
    "Movie Paragraph",
    placeholder="e.g. Released in 1994, The Shawshank Redemption was directed by Frank Darabont...",
    height=180,
)
extract_btn = st.button("✨  Extract Movie Info", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Result ─────────────────────────────────────────────────────────────────────
if extract_btn:
    if not paragraph.strip():
        st.markdown(
            '<div class="error-card">⚠️  Please enter a paragraph about a movie first.</div>',
            unsafe_allow_html=True
        )
    else:
        with st.spinner("Analysing with AI…"):
            try:
                movie = extract_movie(paragraph)

                # Rating block
                rating_block = ""
                if movie.rating is not None:
                    stars     = rating_stars(movie.rating)
                    bar_pct   = round(movie.rating / 10 * 100, 1)
                    bar_dur   = round(0.5 + movie.rating / 10, 2)
                    rating_block = (
                        '<div class="rating-row">'
                        f'<span class="stars">{stars}</span>'
                        f'<span class="rating-num">{movie.rating} / 10</span>'
                        '<div class="rating-bar-wrap">'
                        f'<div class="rating-bar-fill" style="--bar-width:{bar_pct}%; --bar-dur:{bar_dur}s;"></div>'
                        '</div>'
                        '</div>'
                    )

                # Chips with staggered delay
                if movie.genres:
                    chips = "".join(
                        f'<span class="chip" style="animation-delay:{i*0.08:.2f}s">{g}</span>'
                        for i, g in enumerate(movie.genres)
                    )
                else:
                    chips = '<span class="chip">Unknown</span>'

                cast_str   = ", ".join(movie.cast) if movie.cast else "—"
                director   = movie.director or "—"
                year_badge = (
                    f'<span class="year-badge">{movie.release_year}</span>'
                    if movie.release_year else ""
                )

                card_html = (
                    CARD_CSS
                    + '<div class="movie-card">'
                    +   '<div class="title-row">'
                    +     f'<div class="movie-title">{movie.title}</div>'
                    +     year_badge
                    +   '</div>'
                    +   rating_block
                    +   f'<div class="chips">{chips}</div>'
                    +   '<div class="section-divider"></div>'
                    +   '<div class="meta-grid">'
                    +     '<div>'
                    +       '<div class="meta-label">Director</div>'
                    +       f'<div class="meta-value">{director}</div>'
                    +     '</div>'
                    +     '<div>'
                    +       '<div class="meta-label">Cast</div>'
                    +       f'<div class="cast-value">{cast_str}</div>'
                    +     '</div>'
                    +   '</div>'
                    +   '<div class="section-divider"></div>'
                    +   '<div class="summary-wrap">'
                    +     '<div class="summary-label">Summary</div>'
                    +     f'<div class="summary-text">{movie.summary}</div>'
                    +   '</div>'
                    + '</div>'
                )

                approx_height = 600 + min(400, int(len(movie.summary or "") * 0.7))
                components.html(card_html, height=approx_height, scrolling=False)

            except Exception as e:
                st.markdown(
                    f'<div class="error-card">❌  Extraction failed: {e}</div>',
                    unsafe_allow_html=True
                )
