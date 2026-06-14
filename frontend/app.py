"""
=============================================================
EyeScan AI - Streamlit Frontend Application
=============================================================
Production-ready UI with:
  - Image upload + prediction pipeline
  - Symptom text entry + prediction pipeline
  - Confidence visualization
  - Disease information cards
  - Model status indicators

Run:
    streamlit run frontend/app.py
"""

import sys
import os
import json
import time
from pathlib import Path
sys.path.append(os.path.abspath("backend"))

# ── Ensure project root is on path ────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import numpy as np

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title       = "EyeScan AI",
    page_icon        = "👁️",
    layout           = "wide",
    initial_sidebar_state = "expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── Root Variables ── */
:root {
    --primary     : #1A6EFC;
    --success     : #22C55E;
    --warning     : #F59E0B;
    --danger      : #EF4444;
    --surface     : #0F1117;
    --surface-2   : #1A1D2E;
    --surface-3   : #232640;
    --text-primary: #F1F5F9;
    --text-muted  : #94A3B8;
    --border      : rgba(255,255,255,0.08);
    --radius      : 12px;
    --glow        : 0 0 30px rgba(26,110,252,0.15);
}

/* ── Global ── */
* { font-family: 'DM Sans', sans-serif !important; }
.stApp { background: var(--surface); color: var(--text-primary); }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Hero Section ── */
.hero-container {
    background: linear-gradient(135deg, #0A0F1E 0%, #111827 50%, #0F172A 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 40px 48px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero-container::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(26,110,252,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #60A5FA, #818CF8, #A78BFA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px 0;
    line-height: 1.1;
}
.hero-subtitle {
    color: var(--text-muted);
    font-size: 1.1rem;
    font-weight: 300;
    margin: 0;
    letter-spacing: 0.02em;
}
.hero-badge {
    display: inline-block;
    background: rgba(26,110,252,0.15);
    border: 1px solid rgba(26,110,252,0.4);
    border-radius: 100px;
    padding: 4px 14px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #60A5FA;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 20px;
    font-family: 'Space Mono', monospace !important;
}

/* ── Tab Styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: var(--surface-2);
    border-radius: var(--radius);
    padding: 6px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: var(--text-muted);
    padding: 10px 24px;
    font-weight: 500;
    font-size: 0.95rem;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: var(--primary) !important;
    color: white !important;
}

/* ── Cards ── */
.card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px;
    margin-bottom: 16px;
    transition: border-color 0.2s;
}
.card:hover { border-color: rgba(26,110,252,0.3); }

/* ── Result Card ── */
.result-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px;
    margin-top: 24px;
    position: relative;
    overflow: hidden;
}
.result-card.success { border-color: rgba(34,197,94,0.4); }
.result-card.warning { border-color: rgba(239,68,68,0.4); }
.result-card.normal  { border-color: rgba(34,197,94,0.4); }

/* ── Disease Badge ── */
.disease-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(26,110,252,0.15);
    border: 1px solid rgba(26,110,252,0.35);
    border-radius: 100px;
    padding: 8px 20px;
    font-size: 1rem;
    font-weight: 600;
    color: #93C5FD;
    margin-bottom: 20px;
}

/* ── Confidence Bar ── */
.conf-bar-container {
    background: rgba(255,255,255,0.06);
    border-radius: 100px;
    height: 8px;
    margin-top: 6px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #1A6EFC, #818CF8);
    transition: width 0.6s ease;
}

/* ── Info Grid ── */
.info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 16px;
}
.info-item {
    background: rgba(255,255,255,0.04);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
}
.info-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 4px;
    font-family: 'Space Mono', monospace !important;
}
.info-value {
    font-size: 0.92rem;
    font-weight: 500;
    color: var(--text-primary);
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.3);
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 20px;
    font-size: 0.82rem;
    color: #FCD34D;
    line-height: 1.5;
}

/* ── Status Dots ── */
.status-dot-green { color: #22C55E; }
.status-dot-red   { color: #EF4444; }
.status-dot-grey  { color: #94A3B8; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface-2);
    border-right: 1px solid var(--border);
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1A6EFC, #4F46E5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 32px;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    transition: all 0.2s;
    box-shadow: 0 4px 15px rgba(26,110,252,0.3);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(26,110,252,0.45);
}

/* ── File Uploader ── */
.stFileUploader {
    background: var(--surface-3);
    border: 2px dashed rgba(26,110,252,0.3);
    border-radius: var(--radius);
    transition: border-color 0.2s;
}
.stFileUploader:hover { border-color: rgba(26,110,252,0.6); }

/* ── Text Area ── */
.stTextArea textarea {
    background: var(--surface-3) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    resize: vertical;
}
.stTextArea textarea:focus {
    border-color: rgba(26,110,252,0.5) !important;
    box-shadow: 0 0 0 3px rgba(26,110,252,0.1) !important;
}

/* ── Metric Cards ── */
.metric-mini {
    background: var(--surface-3);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}
.metric-mini-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #60A5FA;
    font-family: 'Space Mono', monospace !important;
}
.metric-mini-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 2px;
}
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────

if "predictors_loaded" not in st.session_state:
    st.session_state.predictors_loaded = False
if "image_predictor" not in st.session_state:
    st.session_state.image_predictor = None
if "text_predictor" not in st.session_state:
    st.session_state.text_predictor = None
if "prediction_count" not in st.session_state:
    st.session_state.prediction_count = 0


# ─── Load Predictors ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_predictors():
    """Load both predictors (cached across sessions)."""
    from backend.predict import ImagePredictor, TextPredictor
    from backend.utils.helpers import check_model_status

    model_dir = str(ROOT / "models")
    status    = check_model_status(model_dir)

    img_pred  = ImagePredictor(model_dir) if status["image_model_ready"] else None
    txt_pred  = TextPredictor(model_dir)  if status["text_model_ready"]  else None

    return img_pred, txt_pred, status


# ─── Helper: Render Prediction Result ─────────────────────────────────────────

SEVERITY_COLORS = {
    "None"    : "#22C55E",
    "Moderate": "#F59E0B",
    "High"    : "#EF4444"
}

def render_prediction(result: dict):
    """Render a rich prediction result card."""
    if result.get("error"):
        st.error(f"⚠️ {result['error']}")
        return

    pred_class   = result["predicted_class"]
    confidence   = result["confidence"]
    input_type   = result["input_type"]
    disease_info = result.get("disease_info", {})
    top_preds    = result.get("top_predictions", [])

    display_name = disease_info.get("display_name", pred_class.replace("_", " ").title())
    icon         = disease_info.get("icon", "👁️")
    severity     = disease_info.get("severity", "Unknown")
    sev_color    = SEVERITY_COLORS.get(severity, "#94A3B8")
    description  = disease_info.get("description", "")
    treatment    = disease_info.get("treatment", "")
    urgency      = disease_info.get("urgency", "")

    # Card class based on severity
    card_class = "normal" if pred_class == "normal" else "warning"

    st.markdown(f"""
    <div class="result-card {card_class}">
        <div class="disease-badge">{icon} {display_name}</div>
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:20px;">
            <div style="flex:1;">
                <div style="font-size:0.8rem; color:var(--text-muted); text-transform:uppercase;
                            letter-spacing:0.05em; margin-bottom:4px; font-family:'Space Mono',monospace;">
                    Confidence
                </div>
                <div style="font-size:2.2rem; font-weight:700; color:#F1F5F9;
                            font-family:'Space Mono',monospace;">
                    {confidence:.1f}%
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.8rem; color:var(--text-muted); text-transform:uppercase;
                            letter-spacing:0.05em; margin-bottom:4px;">Severity</div>
                <div style="font-size:1rem; font-weight:600; color:{sev_color};">{severity}</div>
            </div>
        </div>
        <div class="conf-bar-container">
            <div class="conf-bar-fill" style="width:{min(confidence, 100)}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Disease details
    st.markdown("#### 📋 Clinical Details")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="info-item">
            <div class="info-label">Description</div>
            <div class="info-value">{description}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="info-item">
            <div class="info-label">Urgency</div>
            <div class="info-value" style="color:{sev_color};">{urgency}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-item" style="margin-top:12px;">
        <div class="info-label">Recommended Treatment</div>
        <div class="info-value">{treatment}</div>
    </div>
    """, unsafe_allow_html=True)

    # Probability breakdown
    st.markdown("#### 📊 All Probabilities")
    for pred in top_preds:
        cls_name = pred["class"].replace("_", " ").title()
        prob     = pred["probability"]
        bar_color = "#1A6EFC" if pred["class"] == pred_class else "#334155"
        st.markdown(f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                <span style="font-size:0.88rem; font-weight:500;">{cls_name}</span>
                <span style="font-size:0.88rem; font-weight:600; font-family:'Space Mono',monospace;
                             color:{'#60A5FA' if pred['class'] == pred_class else 'var(--text-muted)'};">
                    {prob:.1f}%
                </span>
            </div>
            <div class="conf-bar-container">
                <div style="height:100%; border-radius:100px; background:{bar_color};
                            width:{min(prob, 100)}%; transition:width 0.6s ease;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        ⚠️ <strong>Medical Disclaimer:</strong> This AI prediction is for educational purposes only
        and does not constitute medical advice. Always consult a qualified ophthalmologist for
        proper diagnosis and treatment. Do not use this tool as a substitute for professional
        medical evaluation.
    </div>
    """, unsafe_allow_html=True)

    st.session_state.prediction_count += 1


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar(img_ready: bool, txt_ready: bool, status: dict):
    with st.sidebar:
        st.markdown("### 👁️ EyeScan AI")
        st.markdown("---")

        # Model status
        st.markdown("**Model Status**")
        img_dot = "🟢" if img_ready else "🔴"
        txt_dot = "🟢" if txt_ready else "🔴"
        st.markdown(f"{img_dot} Image Model (EfficientNetB0)")
        st.markdown(f"{txt_dot} Text Model (TF-IDF + Ensemble)")

        if not status.get("both_ready", False):
            st.markdown("---")
            st.warning("⚠️ Some models not trained yet.")
            st.code("python backend/train.py", language="bash")

        st.markdown("---")

        # Stats
        st.markdown("**Session Stats**")
        st.markdown(f"""
        <div class="metric-mini">
            <div class="metric-mini-value">{st.session_state.prediction_count}</div>
            <div class="metric-mini-label">Predictions Made</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Disease info
        st.markdown("**Target Diseases**")
        diseases = [
            ("🔵", "Cataract", "#4A90D9"),
            ("🔴", "Diabetic Retinopathy", "#D94A4A"),
            ("🟠", "Glaucoma", "#E8A838"),
            ("🟢", "Normal / Healthy", "#4CAF50")
        ]
        for icon, name, color in diseases:
            st.markdown(f"{icon} **{name}**")

        st.markdown("---")
        st.markdown(
            "<div style='color:#64748B; font-size:0.75rem;'>EyeScan AI v1.0.0<br>Built for educational purposes</div>",
            unsafe_allow_html=True
        )


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    # Load predictors
    with st.spinner("Loading AI models..."):
        img_predictor, txt_predictor, status = load_predictors()

    # Sidebar
    render_sidebar(
        img_ready = status.get("image_model_ready", False),
        txt_ready = status.get("text_model_ready", False),
        status    = status
    )

    # ── Hero ─────────────────────────────────────────────
    st.markdown("""
    <div class="hero-container">
        <div class="hero-badge">🔬 AI-Powered Diagnosis</div>
        <h1 class="hero-title">EyeScan AI</h1>
        <p class="hero-subtitle">
            Advanced eye disease detection using deep learning.<br>
            Upload a fundus image or describe your symptoms to get an instant AI assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Main Tabs ─────────────────────────────────────────
    tab_img, tab_txt, tab_about = st.tabs([
        "📷  Image Analysis",
        "📝  Symptom Checker",
        "ℹ️   About"
    ])

    # ═══════════════════════════════════════════════════════
    # TAB 1: IMAGE ANALYSIS
    # ═══════════════════════════════════════════════════════
    with tab_img:
        st.markdown("### 📷 Eye Fundus Image Analysis")
        st.markdown(
            "<p style='color:var(--text-muted); margin-bottom:24px;'>"
            "Upload a retinal fundus photograph for AI-powered disease detection. "
            "Supports JPG, PNG, BMP, TIFF formats (max 10MB).</p>",
            unsafe_allow_html=True
        )

        col_upload, col_result = st.columns([1, 1], gap="large")

        with col_upload:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Drop your eye image here",
                type=["jpg", "jpeg", "png", "bmp", "tiff", "tif"],
                help="Upload a clear fundus photograph for best results"
            )

            if uploaded_file:
                st.image(
                    uploaded_file,
                    caption=f"Uploaded: {uploaded_file.name}",
                    use_column_width=True
                )
                file_size = uploaded_file.size / 1024
                st.markdown(
                    f"<p style='color:var(--text-muted); font-size:0.82rem;'>"
                    f"📁 {uploaded_file.name} · {file_size:.1f} KB</p>",
                    unsafe_allow_html=True
                )

                analyze_btn = st.button(
                    "🔍 Analyze Image",
                    key="analyze_image",
                    use_container_width=True
                )
            else:
                st.markdown(
                    "<div style='text-align:center; padding:40px; color:var(--text-muted);'>"
                    "<div style='font-size:3rem;'>📷</div>"
                    "<div style='margin-top:8px;'>No image uploaded yet</div>"
                    "</div>",
                    unsafe_allow_html=True
                )
                analyze_btn = False
            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            if analyze_btn and uploaded_file:
                if not status.get("image_model_ready"):
                    st.error(
                        "❌ Image model not trained yet.\n\n"
                        "Run: `python backend/train.py --model image`"
                    )
                else:
                    with st.spinner("🤖 Analyzing eye image..."):
                        # Validate
                        from backend.utils.helpers import validate_image_file
                        uploaded_file.seek(0)
                        validation = validate_image_file(uploaded_file)

                        if not validation["valid"]:
                            st.error(f"❌ {validation['error']}")
                        else:
                            uploaded_file.seek(0)
                            t0     = time.time()
                            result = img_predictor.predict(uploaded_file)
                            elapsed = time.time() - t0

                            if result.error:
                                st.error(f"❌ {result.error}")
                            else:
                                # Enrich with disease info
                                from backend.predict import DISEASE_INFO
                                output = result.to_dict()
                                output["disease_info"] = DISEASE_INFO.get(result.predicted_class, {})
                                output["top_predictions"] = [
                                    {"class": c, "probability": p * 100}
                                    for c, p in result.top_predictions(4)
                                ]
                                st.success(f"✅ Analysis complete in {elapsed:.2f}s")
                                render_prediction(output)
            else:
                st.markdown(
                    "<div style='text-align:center; padding:60px 20px; color:var(--text-muted);'>"
                    "<div style='font-size:3rem; opacity:0.4;'>👁️</div>"
                    "<div style='margin-top:12px; font-size:0.95rem;'>"
                    "Upload an image and click Analyze to see results</div>"
                    "</div>",
                    unsafe_allow_html=True
                )

        # Tips
        st.markdown("---")
        st.markdown("#### 💡 Image Quality Tips")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.info("📸 **Use fundus photos** — images taken by ophthalmic cameras work best")
        with c2:
            st.info("💡 **Good lighting** — ensure the retina is clearly visible")
        with c3:
            st.info("🎯 **Centered image** — optic disc and macula should be visible")

    # ═══════════════════════════════════════════════════════
    # TAB 2: SYMPTOM CHECKER
    # ═══════════════════════════════════════════════════════
    with tab_txt:
        st.markdown("### 📝 Symptom-Based Disease Checker")
        st.markdown(
            "<p style='color:var(--text-muted); margin-bottom:24px;'>"
            "Describe your eye symptoms in plain language. "
            "Our NLP model will analyze your description and predict the most likely condition.</p>",
            unsafe_allow_html=True
        )

        col_input, col_result = st.columns([1, 1], gap="large")

        with col_input:
            st.markdown('<div class="card">', unsafe_allow_html=True)

            # Quick symptom suggestions
            st.markdown("**Quick symptom templates:**")
            quick_templates = {
                "🔵 Cataract symptoms": "I have blurry and cloudy vision, especially at night. Colors seem faded and I see halos around lights. My prescription keeps changing.",
                "🔴 Diabetic Retinopathy": "I have diabetes and I'm experiencing floaters, dark spots in my central vision, and blurry vision that fluctuates.",
                "🟠 Glaucoma symptoms": "I have been gradually losing my peripheral side vision. My eye pressure was found to be elevated during a recent check.",
                "🟢 No symptoms": "I have clear vision with no complaints. This is a routine checkup with no symptoms."
            }

            selected_template = st.selectbox(
                "Choose a template (optional)",
                ["— Type your own —"] + list(quick_templates.keys()),
                index=0
            )

            # Populate text area from template
            default_text = ""
            if selected_template != "— Type your own —":
                default_text = quick_templates[selected_template]

            symptoms_text = st.text_area(
                "Describe your symptoms:",
                value=default_text,
                height=200,
                placeholder=(
                    "Example: I have blurry vision in my right eye that has been worsening "
                    "over the past few months. I see halos around lights at night and my "
                    "colors appear faded. Bright light is uncomfortable..."
                ),
                help="Be as specific as possible for better accuracy"
            )

            # Character counter
            char_count = len(symptoms_text)
            word_count = len(symptoms_text.split()) if symptoms_text.strip() else 0
            st.markdown(
                f"<p style='font-size:0.78rem; color:var(--text-muted); text-align:right;'>"
                f"{char_count} chars · {word_count} words</p>",
                unsafe_allow_html=True
            )

            predict_btn = st.button(
                "🔍 Analyze Symptoms",
                key="analyze_text",
                use_container_width=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            if predict_btn:
                if not status.get("text_model_ready"):
                    st.error(
                        "❌ Text model not trained yet.\n\n"
                        "Run: `python backend/train.py --model text`"
                    )
                elif not symptoms_text.strip():
                    st.warning("⚠️ Please enter your symptoms first.")
                else:
                    from backend.utils.helpers import validate_text_input
                    validation = validate_text_input(symptoms_text)
                    if not validation["valid"]:
                        st.error(f"❌ {validation['error']}")
                    else:
                        with st.spinner("🤖 Analyzing symptoms..."):
                            t0     = time.time()
                            result = txt_predictor.predict(symptoms_text)
                            elapsed = time.time() - t0

                        if result.error:
                            st.error(f"❌ {result.error}")
                        else:
                            from backend.predict import DISEASE_INFO
                            output = result.to_dict()
                            output["disease_info"] = DISEASE_INFO.get(result.predicted_class, {})
                            output["top_predictions"] = [
                                {"class": c, "probability": p * 100}
                                for c, p in result.top_predictions(4)
                            ]
                            st.success(f"✅ Analysis complete in {elapsed:.3f}s")
                            render_prediction(output)
            else:
                st.markdown(
                    "<div style='text-align:center; padding:60px 20px; color:var(--text-muted);'>"
                    "<div style='font-size:3rem; opacity:0.4;'>📝</div>"
                    "<div style='margin-top:12px; font-size:0.95rem;'>"
                    "Describe symptoms and click Analyze to see results</div>"
                    "</div>",
                    unsafe_allow_html=True
                )

        # Example symptoms
        st.markdown("---")
        st.markdown("#### 🩺 Common Symptom Indicators")
        cols = st.columns(4)
        symptom_cards = [
            ("🔵", "Cataract", ["Cloudy/blurry vision", "Halos at night", "Faded colors", "Frequent Rx changes"]),
            ("🔴", "Diabetic Retinopathy", ["Floaters/dark spots", "Central vision loss", "Fluctuating vision", "History of diabetes"]),
            ("🟠", "Glaucoma", ["Peripheral vision loss", "Eye pain/redness", "High IOP detected", "Rainbow halos"]),
            ("🟢", "Normal", ["Clear vision", "No pain or floaters", "Normal exam results", "No recent changes"])
        ]
        for col, (icon, name, symptoms) in zip(cols, symptom_cards):
            with col:
                st.markdown(f"**{icon} {name}**")
                for s in symptoms:
                    st.markdown(f"· {s}")

    # ═══════════════════════════════════════════════════════
    # TAB 3: ABOUT
    # ═══════════════════════════════════════════════════════
    with tab_about:
        st.markdown("### ℹ️ About EyeScan AI")

        col1, col2 = st.columns([3, 2], gap="large")
        with col1:
            st.markdown("""
            **EyeScan AI** is a production-ready AI system for detecting four common
            eye diseases using two independent input pipelines.

            #### 🏗️ Architecture

            ```
            EyeScan AI
            ├── Image Pipeline
            │   ├── EfficientNetB0 (ImageNet pretrained)
            │   ├── 2-Stage transfer learning
            │   ├── Target: ≥ 80% test accuracy
            │   └── Inference: ~50ms per image
            │
            └── Text Pipeline
                ├── TF-IDF (word + char n-grams)
                ├── Voting Ensemble (LR + SVM + GB)
                ├── Target: ≥ 85% accuracy
                └── Inference: < 5ms
            ```

            #### 🎯 Target Classes
            - 🔵 **Cataract** — Lens opacity causing blurry/cloudy vision
            - 🔴 **Diabetic Retinopathy** — Diabetes-related retinal damage
            - 🟠 **Glaucoma** — Optic nerve damage from elevated eye pressure
            - 🟢 **Normal** — No disease detected

            #### 📊 Training Details
            | Model | Architecture | Params | Inference |
            |-------|-------------|--------|-----------|
            | Image | EfficientNetB0 | ~5.3M | ~50ms |
            | Text  | TF-IDF + Ensemble | — | < 5ms |
            """)

        with col2:
            st.markdown("#### 📦 Datasets Used")
            datasets = [
                {
                    "name": "Eye Diseases Classification",
                    "source": "Kaggle (AndreaRubisMD)",
                    "url": "https://www.kaggle.com/datasets/andrearubis/eye-diseases-classification",
                    "size": "~250MB",
                    "classes": "4 classes"
                },
                {
                    "name": "ODIR-5K",
                    "source": "Kaggle (FastML)",
                    "url": "https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k",
                    "size": "~450MB",
                    "classes": "Multiple conditions"
                },
                {
                    "name": "Glaucoma Detection",
                    "source": "Kaggle",
                    "url": "https://www.kaggle.com/datasets/sshikamaru/glaucoma-detection",
                    "size": "~120MB",
                    "classes": "Glaucoma focused"
                }
            ]
            for ds in datasets:
                with st.expander(f"📁 {ds['name']}"):
                    st.markdown(f"- **Source:** {ds['source']}")
                    st.markdown(f"- **Size:** {ds['size']}")
                    st.markdown(f"- **Classes:** {ds['classes']}")
                    st.markdown(f"- **Link:** [Open on Kaggle]({ds['url']})")

            st.markdown("#### ⚙️ Quick Start")
            st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download datasets
python data/download_datasets.py

# 3. Train both models
python backend/train.py

# 4. Launch app
streamlit run frontend/app.py
            """, language="bash")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
