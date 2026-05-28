"""
RAG Support Ticket Classifier — Streamlit UI (v2, clean user-facing redesign)
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.config import settings
from src.llm import generate_response
from src.retrieval import HybridRetriever

st.set_page_config(
    page_title="Support Ticket Classifier",
    page_icon="🎫",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
/* ── global ── */
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #1a1d27; }
* { font-family: 'Inter', sans-serif; }

/* ── header ── */
.app-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
}
.app-title {
    font-size: 2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
}
.app-subtitle {
    font-size: 0.9rem;
    color: #6b7280;
    margin-top: 0.3rem;
}

/* ── classification cards ── */
.cards-row {
    display: flex;
    gap: 12px;
    margin: 1.2rem 0;
}
.card {
    flex: 1;
    background: #1e2130;
    border: 1px solid #2d3148;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.card-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b7280;
    margin-bottom: 0.4rem;
}
.card-value {
    font-size: 1rem;
    font-weight: 700;
    color: #ffffff;
}
.card-high   { border-top: 3px solid #10b981; }
.card-medium { border-top: 3px solid #f59e0b; }
.card-low    { border-top: 3px solid #ef4444; }
.conf-high   { color: #10b981 !important; }
.conf-medium { color: #f59e0b !important; }
.conf-low    { color: #ef4444 !important; }

/* ── summary box ── */
.summary-box {
    background: #1a2744;
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    color: #bfdbfe;
    font-size: 0.95rem;
    margin-bottom: 1.2rem;
}

/* ── resolution steps ── */
.steps-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #ffffff;
    margin: 1.2rem 0 0.7rem 0;
}
.step-card {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    background: #1e2130;
    border: 1px solid #2d3148;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}
.step-num {
    background: #3b82f6;
    color: #ffffff;
    font-size: 0.8rem;
    font-weight: 700;
    border-radius: 50%;
    width: 26px;
    height: 26px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    line-height: 1;
}
.step-text {
    color: #e5e7eb;
    font-size: 0.95rem;
    padding-top: 2px;
    line-height: 1.5;
}

/* ── complaint textarea ── */
textarea {
    background: #1e2130 !important;
    color: #ffffff !important;
    border: 1px solid #2d3148 !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
}

/* ── classify button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white;
    font-weight: 600;
    font-size: 1rem;
    border: none;
    border-radius: 10px;
    padding: 0.75rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

/* ── selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: #1e2130;
    border: 1px solid #2d3148;
    color: #ffffff;
    border-radius: 8px;
}

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <div class="app-title">🎫 Support Ticket Classifier</div>
  <div class="app-subtitle">Describe your issue and get instant categorization and resolution steps</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar (config — collapsed by default) ──────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    if "openai_api_key" not in st.session_state:
        st.session_state["openai_api_key"] = os.environ.get("OPENAI_API_KEY", "")

    api_key_input = st.text_input(
        "OpenAI API Key",
        type="password",
        value=st.session_state["openai_api_key"],
        placeholder="sk-...",
    )
    if api_key_input != st.session_state["openai_api_key"]:
        st.session_state["openai_api_key"] = api_key_input
        st.session_state.pop("retriever", None)

    st.divider()
    top_k = st.slider("Context entries (top-k)", 1, 10, 5)
    alpha  = st.slider("Semantic weight (α)", 0.0, 1.0, 0.6, 0.05,
                       help="0 = keyword only · 1 = semantic only")

    st.divider()
    try:
        from qdrant_client import QdrantClient
        qc   = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        info = qc.get_collection(settings.QDRANT_COLLECTION)
        st.success(f"Qdrant · {info.points_count} vectors")
    except Exception:
        st.error("Qdrant not connected")
        st.caption("docker-compose up -d")

# ── Complaint input ───────────────────────────────────────────────────────────
SAMPLES = [
    "Select a sample…",
    "I paid via UPI but my order was not placed. Money got deducted.",
    "My account is locked and I cannot log in after resetting my password.",
    "Package arrived completely crushed. The product inside is broken.",
    "I haven't received my refund even though I returned the item 2 weeks ago.",
    "The app keeps crashing every time I try to open it.",
    "Someone made a purchase from my account without my knowledge.",
    "My coupon code is showing invalid at checkout.",
    "I received a completely different product than what I ordered.",
    "My wallet balance hasn't updated after adding money.",
    "I was charged twice for the same order.",
]

sample = st.selectbox("Try a sample complaint:", SAMPLES, label_visibility="collapsed")
complaint_val = "" if sample == SAMPLES[0] else sample

complaint = st.text_area(
    "Describe your issue:",
    value=complaint_val,
    height=130,
    placeholder="e.g. I paid via UPI but my order was not placed and money was deducted from my account…",
    label_visibility="collapsed",
)

classify_btn = st.button("🔍  Classify & Get Resolution", use_container_width=True)

# ── Pipeline ──────────────────────────────────────────────────────────────────
if classify_btn:
    text = complaint.strip()

    if not text:
        st.warning("Please describe your issue before submitting.")
        st.stop()

    api_key = st.session_state.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        st.error("OpenAI API key is missing. Open the sidebar (←) and enter your key.")
        st.stop()

    os.environ["OPENAI_API_KEY"] = api_key

    # Build / reuse cached retriever
    if "retriever" not in st.session_state or st.session_state.get("retriever_alpha") != alpha:
        with st.spinner("Initialising…"):
            try:
                st.session_state["retriever"] = HybridRetriever(alpha=alpha)
                st.session_state["retriever_alpha"] = alpha
            except Exception as exc:
                st.error(f"Could not connect: {exc}")
                st.stop()

    retriever: HybridRetriever = st.session_state["retriever"]

    with st.spinner("Finding relevant knowledge…"):
        try:
            retrieved = retriever.retrieve(text, top_k=top_k)
        except Exception as exc:
            st.error(f"Retrieval error: {exc}")
            st.stop()

    with st.spinner("Generating resolution…"):
        try:
            result = generate_response(text, retrieved)
        except Exception as exc:
            st.error(f"Generation error: {exc}")
            st.stop()

    # ── Results ──────────────────────────────────────────────────────────────

    conf      = result.get("confidence", "Low")
    conf_cls  = {"High": "conf-high", "Medium": "conf-medium", "Low": "conf-low"}.get(conf, "conf-low")
    card_cls  = {"High": "card-high", "Medium": "card-medium", "Low": "card-low"}.get(conf, "card-low")

    st.markdown(f"""
    <div class="cards-row">
      <div class="card">
        <div class="card-label">Category</div>
        <div class="card-value">{result.get('category','—')}</div>
      </div>
      <div class="card">
        <div class="card-label">Subcategory</div>
        <div class="card-value">{result.get('subcategory','—')}</div>
      </div>
      <div class="card">
        <div class="card-label">Journey Stage</div>
        <div class="card-value">{result.get('journey_stage','—')}</div>
      </div>
      <div class="card {card_cls}">
        <div class="card-label">Confidence</div>
        <div class="card-value {conf_cls}">{conf}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if result.get("summary"):
        st.markdown(f'<div class="summary-box">📋 {result["summary"]}</div>',
                    unsafe_allow_html=True)

    # Resolution steps
    steps = result.get("resolution_steps", [])
    if steps:
        st.markdown('<div class="steps-title">🛠️ Resolution Steps</div>', unsafe_allow_html=True)
        steps_html = ""
        for i, step in enumerate(steps, 1):
            steps_html += f"""
            <div class="step-card">
              <div class="step-num">{i}</div>
              <div class="step-text">{step}</div>
            </div>"""
        st.markdown(steps_html, unsafe_allow_html=True)

    # Technical details — collapsed, for developers / portfolio demo
    with st.expander("🔬 Technical details (retrieval scores)", expanded=False):
        st.caption(f"α={alpha:.2f} · top_k={top_k} · "
                   f"embed cache: {len(retriever._embed_cache)} entries")
        for _, row in retrieved.iterrows():
            c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
            c1.markdown(f"**{row['category']}** › {row['subcategory']}")
            c2.metric("Hybrid",   f"{row['hybrid_score']:.3f}")
            c3.metric("Semantic", f"{row['semantic_score']:.3f}")
            c4.metric("Keyword",  f"{row['keyword_score']:.3f}")
            st.caption(row['issue_description'][:160] + "…"
                       if len(row['issue_description']) > 160
                       else row['issue_description'])
            st.divider()
