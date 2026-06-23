"""
app.py
Bói chỉ tay — Streamlit front end for the palmistry SmallUNet (best.pt).

Flow:
  1. User clicks "Mo camera" -> launches camera_capture.py as a subprocess.
     A native OpenCV window opens with a live feed; SPACE captures, ESC cancels.
  2. The captured frame is written to disk, then loaded back here.
  3. PalmReader (palm_engine.py) runs the model and produces either a
     Vietnamese reading or a "need_retake" diagnostic with a concrete fix.
  4. Result, overlay, and per-line scores are rendered in a lofi / liquid-glass UI.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from palm_engine import PalmReader

APP_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = APP_DIR / "best.pt"
CAPTURE_SCRIPT = APP_DIR / "camera_capture.py"
CAPTURE_TMP = Path(tempfile.gettempdir()) / "palm_capture_frame.png"

LINE_LABELS_VI = {
    "life_line": "Sinh đạo",
    "head_line": "Trí đạo",
    "heart_line": "Tâm đạo",
}
LINE_COLORS = {
    "life_line": "#ff8a7a",
    "head_line": "#7fb2ff",
    "heart_line": "#e89bf0",
}

st.set_page_config(
    page_title="Bói Chỉ Tay",
    page_icon="🔮",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# Liquid-glass / lofi styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    :root{
        --ink:#f3e8d8;
        --ink-dim:#cdbfae;
        --plum-1:#1b1320;
        --plum-2:#2a1d2e;
        --rose-gold:#d9a06b;
        --sage:#7fa39a;
        --violet-glass: rgba(167,139,202,0.14);
        --glass-border: rgba(243,232,216,0.14);
        --glass-fill: rgba(255,255,255,0.045);
    }

    html, body, [class*="stApp"]{
        background: radial-gradient(circle at 20% -10%, #382740 0%, #1b1320 45%, #120c16 100%);
        color: var(--ink);
        font-family: 'Inter', sans-serif;
    }

    /* faint grain overlay for the lofi feel */
    [class*="stApp"]::before{
        content:"";
        position:fixed; inset:0;
        pointer-events:none;
        opacity:0.05;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
        z-index:0;
        mix-blend-mode: overlay;
    }

    .block-container{
        max-width: 760px;
        padding-top: 2.4rem;
    }

    h1, h2, h3 { font-family: 'Fraunces', serif; letter-spacing: 0.2px; }

    .parlor-eyebrow{
        font-family:'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--rose-gold);
        margin-bottom: 0.4rem;
    }

    .parlor-title{
        font-size: 2.3rem;
        font-weight: 600;
        margin: 0 0 0.3rem 0;
        color: var(--ink);
    }

    .parlor-sub{
        color: var(--ink-dim);
        font-size: 0.98rem;
        margin-bottom: 1.6rem;
        line-height: 1.55;
    }

    /* Liquid glass card */
    .glass-card{
        position: relative;
        background: linear-gradient(160deg, var(--glass-fill), rgba(255,255,255,0.015));
        border: 1px solid var(--glass-border);
        border-radius: 22px;
        padding: 1.8rem 1.9rem;
        backdrop-filter: blur(18px) saturate(130%);
        -webkit-backdrop-filter: blur(18px) saturate(130%);
        box-shadow:
            0 1px 0 rgba(255,255,255,0.06) inset,
            0 18px 40px -20px rgba(0,0,0,0.55);
        margin-bottom: 1.4rem;
        overflow: hidden;
    }
    .glass-card::after{
        content:"";
        position:absolute; top:-40%; left:-20%;
        width:60%; height:160%;
        background: linear-gradient(120deg, rgba(255,255,255,0.10), transparent 60%);
        transform: rotate(8deg);
        pointer-events:none;
    }

    .glass-card.tint-violet{ background: linear-gradient(160deg, var(--violet-glass), rgba(255,255,255,0.02)); }

    .line-chip{
        display:inline-flex; align-items:center; gap:0.45rem;
        font-family:'JetBrains Mono', monospace;
        font-size: 0.78rem;
        padding: 0.32rem 0.7rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.05);
        border: 1px solid var(--glass-border);
        margin: 0.2rem 0.35rem 0.2rem 0;
    }
    .line-dot{ width:8px; height:8px; border-radius:50%; display:inline-block; }

    .reading-text{
        white-space: pre-wrap;
        font-size: 1.0rem;
        line-height: 1.75;
        color: var(--ink);
    }
    .reading-text b{ color: var(--rose-gold); font-weight: 600; }

    .fix-box{
        border-left: 3px solid var(--sage);
        padding: 0.7rem 1rem;
        background: rgba(127,163,154,0.08);
        border-radius: 0 10px 10px 0;
        font-size: 0.92rem;
        color: var(--ink-dim);
        margin-top: 0.6rem;
    }

    .stButton > button{
        background: linear-gradient(160deg, rgba(217,160,107,0.22), rgba(217,160,107,0.08));
        border: 1px solid rgba(217,160,107,0.5);
        color: var(--ink);
        border-radius: 14px;
        padding: 0.6rem 1.3rem;
        font-weight: 500;
        font-family: 'Inter', sans-serif;
        backdrop-filter: blur(6px);
        transition: all 0.2s ease;
    }
    .stButton > button:hover{
        background: linear-gradient(160deg, rgba(217,160,107,0.36), rgba(217,160,107,0.14));
        border-color: var(--rose-gold);
        transform: translateY(-1px);
    }
    .stButton > button:active{ transform: translateY(0px); }

    .footnote{
        color: var(--ink-dim);
        opacity: 0.6;
        font-size: 0.78rem;
        text-align:center;
        margin-top: 2.4rem;
        font-family:'JetBrains Mono', monospace;
    }

    div[data-testid="stImage"] img{
        border-radius: 18px;
        border: 1px solid var(--glass-border);
    }

    .score-row{
        display:flex; justify-content: space-between;
        font-family:'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: var(--ink-dim);
        padding: 0.25rem 0;
        border-bottom: 1px dashed rgba(243,232,216,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Model loading (cached across reruns, keyed by threshold so the slider below
# can swap in a fresh reader without reloading the checkpoint from disk)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_reader(read_threshold: float) -> PalmReader:
    return PalmReader(checkpoint_path=str(CHECKPOINT_PATH), read_threshold=read_threshold)


def run_camera_capture() -> Path | None:
    """Launches the OpenCV capture window as a subprocess. Blocks until closed."""
    if CAPTURE_TMP.exists():
        CAPTURE_TMP.unlink()
    cmd = [sys.executable, str(CAPTURE_SCRIPT), "--out", str(CAPTURE_TMP)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = (proc.stdout or "").strip()
    if "CAPTURED" in stdout and CAPTURE_TMP.exists():
        return CAPTURE_TMP
    return None


def bgr_path_to_rgb_array(path: Path) -> np.ndarray:
    data = cv2.imread(str(path))
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def score_bar(label: str, value: float) -> str:
    pct = max(0.0, min(1.0, value))
    return (
        f"<div class='score-row'><span>{label}</span>"
        f"<span>{pct*100:5.1f}%</span></div>"
    )


with st.sidebar:
    st.markdown("##### Độ nhạy nhận diện")
    read_threshold = st.slider(
        "Ngưỡng tin cậy của model (thấp hơn = dễ chấp nhận hơn)",
        min_value=0.20, max_value=0.85, value=0.55, step=0.05,
    )
    st.caption(
        "Nếu ảnh rõ đường chỉ tay mà vẫn báo 'cần chụp lại', hãy kéo ngưỡng "
        "này xuống thấp hơn rồi bấm 'Phân tích lại'."
    )

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown("<div class='parlor-eyebrow'>palm reading studio</div>", unsafe_allow_html=True)
st.markdown("<div class='parlor-title'>Bói Chỉ Tay</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='parlor-sub'>Đặt lòng bàn tay trước camera, nhấn <b>SPACE</b> để chụp. "
    "Hệ thống sẽ đọc Sinh đạo, Trí đạo và Tâm đạo từ ảnh chụp thật.</div>",
    unsafe_allow_html=True,
)

if not CHECKPOINT_PATH.exists():
    st.error(f"Không tìm thấy model tại `{CHECKPOINT_PATH}`. Hãy đặt file `best.pt` cùng thư mục với `app.py`.")
    st.stop()

if "result" not in st.session_state:
    st.session_state.result = None
if "captured_rgb" not in st.session_state:
    st.session_state.captured_rgb = None

# ----------------------------------------------------------------------------
# Capture card
# ----------------------------------------------------------------------------
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    capture_clicked = st.button("📷  Mở camera & chụp", use_container_width=True)
with col2:
    reanalyze_clicked = st.button("🔁  Phân tích lại", use_container_width=True,
                                   disabled=st.session_state.captured_rgb is None)
with col3:
    clear_clicked = st.button("↺  Làm mới", use_container_width=True)
st.caption("Một cửa sổ camera riêng sẽ mở ra. Nhấn **SPACE** để chụp, **ESC** để huỷ.")
st.markdown("</div>", unsafe_allow_html=True)

if clear_clicked:
    st.session_state.result = None
    st.session_state.captured_rgb = None
    st.rerun()

if capture_clicked:
    with st.spinner("Đang mở camera... đặt lòng bàn tay vào khung và nhấn SPACE."):
        out_path = run_camera_capture()
    if out_path is None:
        st.warning("Đã huỷ chụp ảnh hoặc không mở được camera.")
    else:
        rgb = bgr_path_to_rgb_array(out_path)
        st.session_state.captured_rgb = rgb
        with st.spinner("Đang phân tích đường chỉ tay..."):
            reader = get_reader(read_threshold)
            st.session_state.result = reader.analyze(rgb)
        st.rerun()

if reanalyze_clicked and st.session_state.captured_rgb is not None:
    with st.spinner("Đang phân tích lại với ngưỡng mới..."):
        reader = get_reader(read_threshold)
        st.session_state.result = reader.analyze(st.session_state.captured_rgb)
    st.rerun()

# ----------------------------------------------------------------------------
# Result rendering
# ----------------------------------------------------------------------------
result = st.session_state.result

if result is None:
    st.markdown(
        """
        <div class='glass-card tint-violet' style='text-align:center; padding: 2.6rem 1.5rem;'>
            <div style='font-size:2.4rem; margin-bottom:0.4rem;'>🤚</div>
            <div style='color:var(--ink-dim); font-size:0.95rem;'>
                Chưa có ảnh nào được chụp.<br>Nhấn "Mở camera & chụp" để bắt đầu.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    crop = result.get("crop")
    overlay = result.get("overlay")

    if crop is not None and overlay is not None:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.image(crop, caption="Ảnh đã căn chỉnh", use_container_width=True)
        with c2:
            st.image(overlay, caption="Đường chỉ tay nhận diện", use_container_width=True)
        chips = "".join(
            f"<span class='line-chip'><span class='line-dot' style='background:{LINE_COLORS[k]}'></span>{v}</span>"
            for k, v in LINE_LABELS_VI.items()
        )
        st.markdown(chips, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if result["status"] == "success":
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("##### 🔮 Luận giải")
        st.markdown(f"<div class='reading-text'>{result['reading_vi']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Xem điểm tin cậy chi tiết"):
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            for name, label in LINE_LABELS_VI.items():
                if name in result["accepted_lines"]:
                    item = result["accepted_lines"][name]
                    st.markdown(score_bar(f"{label} — final score", item["final_score"]), unsafe_allow_html=True)
            for k, v in result["scores"].items():
                st.markdown(score_bar(k, v), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("##### ⚠️ Cần chụp lại")
        st.markdown(f"<div class='reading-text'><b>{result.get('reason_vi','')}</b></div>", unsafe_allow_html=True)
        if result.get("fix_vi"):
            st.markdown(f"<div class='fix-box'>{result['fix_vi']}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Xem điểm chẩn đoán"):
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            for k, v in result.get("scores", {}).items():
                st.markdown(score_bar(k, v), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='footnote'>SmallUNet · best.pt · local inference only</div>", unsafe_allow_html=True)
