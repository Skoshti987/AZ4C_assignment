"""Streamlit web interface for the Tarangini Softworks HR Policy Assistant.

Uses the existing backend directly via `from assistant.qa import answer` without
duplicating retrieval, safety, or LLM logic.
"""
from __future__ import annotations

import html
import os
import re
import urllib.error
import urllib.request

import streamlit as st

from assistant.chunking import chunk_by_section
from assistant.qa import _get_index, answer, handbook_path, load_handbook

# Candidate suggested questions mapped to topic keywords checked in the actual handbook
_SUGGESTED_CANDIDATES: list[tuple[str, str]] = [
    ("What is the casual leave policy?", "casual leave"),
    ("What is the work-from-home policy?", "work from home"),
    ("What are the working hours?", "working week"),
    ("What is the attendance policy?", "attendance"),
]

_CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F6F8FB;
        color: #162436;
        font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hr-header-card {
        background: linear-gradient(135deg, #0F2942 0%, #163A5C 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.12);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .hr-header-title {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #FFFFFF;
    }
    .hr-header-company {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #5EEAD4;
        margin-bottom: 0.2rem;
    }
    .hr-header-sub {
        margin: 0.25rem 0 0 0;
        font-size: 0.95rem;
        color: #CBD5E1;
    }
    .hr-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .hr-status-ready {
        background-color: rgba(13, 148, 136, 0.22);
        color: #99F6E4;
        border: 1px solid rgba(94, 234, 212, 0.45);
    }
    .hr-status-warn {
        background-color: rgba(245, 158, 11, 0.22);
        color: #FDE68A;
        border: 1px solid rgba(252, 211, 77, 0.45);
    }
    .hr-status-err {
        background-color: rgba(239, 68, 68, 0.24);
        color: #FECACA;
        border: 1px solid rgba(252, 165, 165, 0.45);
    }
    .hr-welcome-card {
        background-color: #FFFFFF;
        border: 1px solid #DCE5F0;
        border-left: 4px solid #0D9488;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(15, 41, 66, 0.04);
    }
    .hr-chat-row-user {
        display: flex;
        justify-content: flex-end;
        margin: 0.65rem 0;
    }
    .hr-bubble-user {
        background-color: #0F2942;
        color: #FFFFFF;
        padding: 0.8rem 1.05rem;
        border-radius: 14px 14px 4px 14px;
        max-width: 78%;
        font-size: 0.96rem;
        line-height: 1.5;
        box-shadow: 0 2px 6px rgba(15, 41, 66, 0.10);
    }
    .hr-chat-row-assistant {
        display: flex;
        justify-content: flex-start;
        margin: 0.65rem 0;
    }
    .hr-bubble-assistant {
        background-color: #FFFFFF;
        color: #162436;
        border: 1px solid #DCE5F0;
        padding: 0.95rem 1.15rem;
        border-radius: 14px 14px 14px 4px;
        max-width: 82%;
        font-size: 0.96rem;
        line-height: 1.55;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.05);
    }
    .hr-source-badge {
        display: inline-block;
        margin-top: 0.65rem;
        padding: 0.28rem 0.7rem;
        border-radius: 8px;
        background-color: #E6F4F3;
        color: #0F5E59;
        border: 1px solid #B2E0DC;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .hr-fallback-note {
        margin-top: 0.6rem;
        padding: 0.45rem 0.75rem;
        border-radius: 8px;
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
        font-size: 0.83rem;
    }
    .hr-offline-note {
        margin-top: 0.5rem;
        font-size: 0.8rem;
        color: #64748B;
    }
    .hr-disclaimer {
        text-align: center;
        font-size: 0.82rem;
        color: #52637A;
        margin-top: 0.75rem;
        padding-top: 0.6rem;
        border-top: 1px solid #E2E8F0;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def _load_handbook_metadata_cached(path_str: str, mtime_ns: int) -> tuple[list[str], list[str]]:
    """Parse handbook topics and verified suggested questions once per file version."""
    text = load_handbook()
    chunks = chunk_by_section(text)
    active_chunks = [c for c in chunks if not c.is_superseded]
    active_text = "\n".join(f"{c.section_title} {c.body}".lower() for c in active_chunks)

    seen_chapters: set[str] = set()
    topics: list[str] = []
    for ch in active_chunks:
        label = f"{ch.chapter_num}. {ch.chapter_title}" if ch.chapter_num.isdigit() else ch.chapter_title
        if label not in seen_chapters:
            seen_chapters.add(label)
            topics.append(label)

    suggestions = [q for q, kw in _SUGGESTED_CANDIDATES if kw in active_text]
    return topics, suggestions


@st.cache_resource(show_spinner=False)
def _warm_backend_index(path_str: str, mtime_ns: int) -> bool:
    """Pre-build and cache the hybrid retrieval index on startup."""
    _get_index()
    return True


def _check_handbook_topics_and_suggestions() -> tuple[bool, list[str], list[str]]:
    """Inspect the actual handbook to list supported chapters and valid suggested questions."""
    hb = handbook_path()
    if not hb.exists():
        return False, [], []
    try:
        mtime_ns = hb.stat().st_mtime_ns
        topics, suggestions = _load_handbook_metadata_cached(str(hb), mtime_ns)
        _warm_backend_index(str(hb), mtime_ns)
        return True, topics, suggestions
    except OSError:
        return False, [], []


@st.cache_data(ttl=15, show_spinner=False)
def _check_model_reachability_cached(base: str, has_key: bool, timeout: float = 0.5) -> bool:
    """Cached reachability check so Streamlit reruns never block on repeated HTTP probes."""
    key = os.environ.get("LLM_API_KEY", "") if has_key else ""
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        headers["api-key"] = key
    req = urllib.request.Request(f"{base}/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        return False


def _check_model_reachability(timeout: float = 0.5) -> bool:
    """Check whether the configured LLM endpoint responds without exposing URLs or keys."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    has_key = bool(os.environ.get("LLM_API_KEY", ""))
    return _check_model_reachability_cached(base, has_key, timeout=timeout)


def _normalize_backend_result(raw_result: object) -> tuple[str, str | None]:
    """Safely normalize backend output without duplicating backend logic."""
    if isinstance(raw_result, dict):
        ans = str(raw_result.get("answer") or "Please ask HR").strip()
        sec = raw_result.get("section")
        sec_str = str(sec).strip() if sec else None
        return ans, sec_str
    text = str(raw_result or "").strip()
    if not text:
        return "Please ask HR", None
    return text, None


def _render_user_message(text: str) -> None:
    safe = html.escape(text)
    st.markdown(
        f'<div class="hr-chat-row-user"><div class="hr-bubble-user">{safe}</div></div>',
        unsafe_allow_html=True,
    )


def _render_assistant_message(ans: str, section: str | None, model_offline_note: bool = False) -> None:
    safe_ans = html.escape(ans)
    is_refusal = section is None or "ask hr" in re.sub(r"\s+", " ", ans.lower())

    extra_html = ""
    if section and not is_refusal:
        safe_sec = html.escape(section)
        extra_html += f'<div class="hr-source-badge">📘 Source: Section {safe_sec}</div>'
    else:
        extra_html += (
            '<div class="hr-fallback-note">'
            "⚠️ This topic is not clearly covered in the handbook or cannot be resolved from policy text. "
            "Please contact HR directly."
            "</div>"
        )

    if model_offline_note:
        extra_html += (
            '<div class="hr-offline-note">'
            "Note: Language model endpoint was unavailable; this response used grounded handbook extraction."
            "</div>"
        )

    st.markdown(
        f'<div class="hr-chat-row-assistant"><div class="hr-bubble-assistant">{safe_ans}{extra_html}</div></div>',
        unsafe_allow_html=True,
    )


def _handle_question(question_text: str, model_online: bool, fast_mode: bool = False) -> None:
    cleaned = question_text.strip()
    if not cleaned:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned})
    prev_fast = os.environ.get("ASSISTANT_FAST_MODE")
    if fast_mode:
        os.environ["ASSISTANT_FAST_MODE"] = "1"
    else:
        os.environ.pop("ASSISTANT_FAST_MODE", None)

    spinner_msg = "Searching handbook..." if fast_mode else "Searching handbook and verifying policy..."
    with st.spinner(spinner_msg):
        try:
            raw = answer(cleaned)
            ans, sec = _normalize_backend_result(raw)
            err_msg = None
        except FileNotFoundError:
            ans, sec = "Handbook file not found. Please generate the handbook first.", None
            err_msg = "Handbook not found. Run `python data/generate.py --me <your-email>` from the project root."
        except Exception:
            ans, sec = "Please ask HR", None
            err_msg = "An unexpected error occurred while consulting the handbook."
        finally:
            if prev_fast is None:
                os.environ.pop("ASSISTANT_FAST_MODE", None)
            else:
                os.environ["ASSISTANT_FAST_MODE"] = prev_fast

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": ans,
            "section": sec,
            "offline_note": (not model_online) and (not fast_mode),
            "error": err_msg,
        }
    )


def main() -> None:
    st.set_page_config(
        page_title="HR Policy Assistant | Tarangini Softworks",
        page_icon="🏢",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    handbook_ok, supported_topics, suggested_questions = _check_handbook_topics_and_suggestions()
    model_online = _check_model_reachability() if handbook_ok else False

    # Sidebar
    with st.sidebar:
        st.markdown("### 🏢 Tarangini Softworks")
        st.caption("HR Policy Assistant")
        st.divider()

        st.markdown("**About the Assistant**")
        st.write(
            "Answers employee questions strictly using the Tarangini Softworks HR Handbook, "
            "cites the exact section, and replies **Please ask HR** when a topic is not covered."
        )

        st.markdown("**How to Use**")
        st.markdown(
            "1. Ask an HR question below or pick a sample topic.\n"
            "2. Check the **Source Section** badge on every answer.\n"
            "3. Contact HR directly if the assistant replies **Please ask HR**."
        )

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        fast_mode = st.toggle(
            "⚡ Fast Mode (~10ms)",
            value=False,
            help="Uses instant grounded handbook extraction without waiting for local Ollama CPU inference.",
        )

        st.divider()
        with st.expander("📚 Supported Handbook Topics", expanded=False):
            if supported_topics:
                for topic in supported_topics:
                    st.markdown(f"- {topic}")
            else:
                st.info("Generate `data/handbook.md` to load supported topics.")

        st.divider()
        st.markdown("**Technology**")
        st.caption(
            "Python • Section Chunking • Hybrid Retrieval (BM25 + TF-IDF/LSA) • "
            "Grounded Verification • Streamlit"
        )

    # Header status pill
    if not handbook_ok:
        status_html = '<span class="hr-status-pill hr-status-err">● Handbook Missing</span>'
    elif model_online:
        status_html = '<span class="hr-status-pill hr-status-ready">● Assistant Ready</span>'
    else:
        status_html = '<span class="hr-status-pill hr-status-warn">● Model Unavailable (Fallback Mode)</span>'

    st.markdown(
        f"""
        <div class="hr-header-card">
            <div>
                <div class="hr-header-company">Tarangini Softworks</div>
                <h1 class="hr-header-title">HR Policy Assistant</h1>
                <p class="hr-header-sub">Your intelligent guide to company HR policies</p>
            </div>
            <div>{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not handbook_ok:
        st.error(
            "The HR handbook file (`data/handbook.md`) was not found. "
            "Run `python data/generate.py --me <your-email>` from the project root and refresh."
        )
    elif not model_online:
        st.warning(
            "The AI model endpoint is currently unreachable. You can still browse the welcome page and ask questions "
            "using grounded handbook extraction, or start Ollama (`ollama run llama3.2`) for full natural-language answers."
        )

    # Welcome card when chat is empty
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="hr-welcome-card">
                <strong>👋 Welcome!</strong> Ask any question about leave, hybrid work, travel allowances,
                expenses, IT equipment, insurance, or company conduct. Every answer is grounded strictly in the
                official handbook with its section reference.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Suggested questions verified against the actual handbook
    if suggested_questions:
        st.markdown("**Suggested questions:**")
        cols = st.columns(len(suggested_questions))
        for idx, (col, q_text) in enumerate(zip(cols, suggested_questions)):
            if col.button(q_text, key=f"suggested_{idx}", use_container_width=True):
                _handle_question(q_text, model_online, fast_mode=fast_mode)
                st.rerun()

    # Render chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            _render_user_message(msg["content"])
        else:
            if msg.get("error"):
                st.error(msg["error"])
            _render_assistant_message(
                msg["content"],
                msg.get("section"),
                model_offline_note=bool(msg.get("offline_note")),
            )

    # Chat input
    user_prompt = st.chat_input("Ask anything about company HR policies...")
    if user_prompt is not None:
        if not user_prompt.strip():
            st.warning("Please enter a question about company HR policies.")
        else:
            _handle_question(user_prompt, model_online, fast_mode=fast_mode)
            st.rerun()

    st.markdown(
        '<div class="hr-disclaimer">'
        "Answers are based on the company HR handbook. For unclear or uncovered policies, please contact HR."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
