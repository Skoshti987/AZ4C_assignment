"""Modern Streamlit web interface for the Tarangini Softworks HR Policy Assistant.

Calls the existing backend directly via `from assistant.qa import answer` without
duplicating retrieval, safety, or LLM logic.
"""
from __future__ import annotations

import html
import os
import re
import urllib.error
import urllib.request

import streamlit as st

from assistant.qa import _get_index, answer, handbook_path

# Candidate suggested question cards: (question, category_tag, helper_subtitle, handbook_keyword)
_SUGGESTED_CARDS: list[tuple[str, str, str, str]] = [
    (
        "What is the casual leave policy?",
        "Leave Policies",
        "Annual days, stretch limits & carry-forward rules",
        "casual leave",
    ),
    (
        "How can I apply for leave?",
        "Leave Process",
        "HR portal steps, advance notice & approval timeline",
        "apply for every kind of leave",
    ),
    (
        "What is the work-from-home policy?",
        "Work From Home",
        "Weekly remote allowance & mandatory anchor day",
        "work from home",
    ),
    (
        "What are the office working hours?",
        "Working Hours",
        "Standard weekly hours, core hours & meal breaks",
        "working week",
    ),
]

# Sidebar policy categories verified dynamically against the active handbook
_POLICY_CATEGORIES: list[tuple[str, tuple[str, ...]]] = [
    ("Leave Policies", ("casual leave", "earned leave", "sick leave")),
    ("Attendance", ("recording attendance", "late arrival", "attendance")),
    ("Working Hours", ("office hours", "working week", "core hours")),
    ("Work From Home", ("hybrid work", "work from home")),
    ("Employee Benefits", ("health insurance", "allowance", "provident fund")),
    ("Workplace Guidelines", ("code of conduct", "office and facilities", "information security")),
]

_BRAND_SVG = """
<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="hrGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0F2942"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
  </defs>
  <rect width="36" height="36" rx="10" fill="url(#hrGrad)"/>
  <path d="M11 11.5C11 10.6716 11.6716 10 12.5 10H20.5L25 14.5V24.5C25 25.3284 24.3284 26 23.5 26H12.5C11.6716 26 11 25.3284 11 24.5V11.5Z" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M20 10V15H25" stroke="#5EEAD4" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="M14.5 18.5H21.5M14.5 21.8H19" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>
</svg>
"""

_HERO_SVG = """
<svg width="56" height="56" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="heroBg" x1="0" y1="0" x2="56" y2="56" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0F2942"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>
  </defs>
  <rect width="56" height="56" rx="16" fill="url(#heroBg)"/>
  <circle cx="28" cy="22" r="7" stroke="#FFFFFF" stroke-width="2.2"/>
  <path d="M16 40C16 34.4772 21.3726 30 28 30C34.6274 30 40 34.4772 40 40" stroke="#99F6E4" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="43" cy="14" r="5" fill="#14B8A6" stroke="#FFFFFF" stroke-width="1.8"/>
</svg>
"""

_CUSTOM_CSS = """
<style>
    :root {
        --navy: #0F2942;
        --navy-soft: #163A5C;
        --teal: #0D9488;
        --teal-soft: #E6F4F3;
        --bg: #F8FAFC;
        --surface: #FFFFFF;
        --border: #E2E8F0;
        --text: #0F172A;
        --muted: #475569;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    html, body, .stApp {
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        font-size: 16px;
    }

    .block-container {
        max-width: 980px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: var(--text) !important;
        font-size: 0.95rem !important;
        line-height: 1.5 !important;
    }
    .sb-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.25rem 0 0.5rem 0;
    }
    .sb-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--navy);
        line-height: 1.2;
    }
    .sb-brand-sub {
        font-size: 0.82rem;
        color: var(--muted);
    }
    .sb-section-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        margin: 0.85rem 0 0.45rem 0;
    }
    .sb-cat-list {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .sb-cat-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.3rem 0.65rem;
        border-radius: 999px;
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        color: #0F2942;
        font-size: 0.83rem;
        font-weight: 600;
    }
    .sb-notice-box {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 3px solid var(--teal);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #334155;
        margin-top: 0.4rem;
    }

    /* Top navigation bar */
    .top-navbar {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.95rem 1.35rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.8rem;
    }
    .nav-left {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .nav-title-row {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .nav-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--navy);
        letter-spacing: -0.015em;
        margin: 0;
    }
    .nav-company-tag {
        font-size: 0.76rem;
        font-weight: 700;
        color: #0F5E59;
        background-color: var(--teal-soft);
        border: 1px solid #99D5CF;
        border-radius: 999px;
        padding: 0.16rem 0.6rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .nav-subtitle {
        font-size: 0.9rem;
        color: var(--muted);
        margin: 0.1rem 0 0 0;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .status-ready {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .status-warn {
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .status-err {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }

    /* Hero card */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.85rem 1.8rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 16px rgba(15, 41, 66, 0.05);
        display: flex;
        align-items: center;
        gap: 1.3rem;
    }
    .hero-headline {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--navy);
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-desc {
        font-size: 1.03rem;
        color: var(--muted);
        margin: 0;
        line-height: 1.55;
    }

    /* Suggested question card buttons */
    .stButton > button {
        background-color: var(--surface) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 0.8rem 1rem !important;
        font-size: 0.96rem !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
        text-align: left !important;
        min-height: 3.3rem !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
        transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease !important;
    }
    .stButton > button:hover {
        border-color: var(--teal) !important;
        background-color: #F0FDFA !important;
        color: var(--navy) !important;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.12) !important;
        transform: translateY(-1px);
    }

    /* Chat messages */
    .chat-row {
        display: flex;
        align-items: flex-start;
        gap: 0.7rem;
        margin: 0.9rem 0;
    }
    .chat-row-user {
        justify-content: flex-end;
    }
    .chat-row-assistant {
        justify-content: flex-start;
    }
    .avatar {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
        font-weight: 700;
        flex-shrink: 0;
        margin-top: 0.15rem;
    }
    .avatar-user {
        background-color: #E2E8F0;
        color: var(--navy);
        border: 1px solid #CBD5E1;
    }
    .avatar-bot {
        background: linear-gradient(135deg, #0F2942 0%, #0D9488 100%);
        color: #FFFFFF;
    }
    .bubble-user {
        background: linear-gradient(135deg, #0F2942 0%, #163A5C 100%);
        color: #FFFFFF !important;
        padding: 0.9rem 1.15rem;
        border-radius: 16px 16px 4px 16px;
        max-width: 76%;
        font-size: 1.02rem;
        line-height: 1.55;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.14);
    }
    .bubble-assistant {
        background-color: var(--surface);
        color: var(--text) !important;
        border: 1px solid var(--border);
        padding: 1.05rem 1.25rem;
        border-radius: 16px 16px 16px 4px;
        max-width: 82%;
        font-size: 1.02rem;
        line-height: 1.62;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    .bubble-assistant p {
        margin: 0 0 0.55rem 0;
        color: var(--text) !important;
        font-size: 1.02rem;
        line-height: 1.62;
    }
    .bubble-assistant p:last-child {
        margin-bottom: 0;
    }
    .bubble-assistant ul {
        margin: 0.35rem 0 0.55rem 1.15rem;
        padding: 0;
    }
    .bubble-assistant li {
        margin-bottom: 0.25rem;
        color: var(--text) !important;
    }
    .source-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        margin-top: 0.75rem;
        padding: 0.32rem 0.78rem;
        border-radius: 8px;
        background-color: var(--teal-soft);
        color: #0B4F4A !important;
        border: 1px solid #99D5CF;
        font-size: 0.88rem;
        font-weight: 600;
    }
    .fallback-box {
        margin-top: 0.65rem;
        padding: 0.55rem 0.85rem;
        border-radius: 9px;
        background-color: #FFFBEB;
        color: #78350F !important;
        border: 1px solid #FDE68A;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    .offline-caption {
        margin-top: 0.45rem;
        font-size: 0.84rem;
        color: var(--muted) !important;
    }

    /* Chat input bar */
    [data-testid="stChatInput"] {
        background-color: var(--surface) !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--text) !important;
        background-color: var(--surface) !important;
        font-size: 1.01rem !important;
    }

    .footer-disclaimer {
        text-align: center;
        font-size: 0.87rem;
        color: var(--muted);
        margin-top: 0.75rem;
        padding-top: 0.65rem;
        border-top: 1px solid var(--border);
    }

    /* Tablet & Mobile responsiveness */
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-top: 0.9rem !important;
        }
        .hero-card {
            flex-direction: column;
            align-items: flex-start;
            padding: 1.25rem;
        }
        .hero-headline {
            font-size: 1.45rem;
        }
        .bubble-user, .bubble-assistant {
            max-width: 90%;
            font-size: 0.97rem;
        }
        .top-navbar {
            padding: 0.85rem 1rem;
        }
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def _load_handbook_state_cached(path_str: str, mtime_ns: int) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Build index once per handbook file version and derive covered categories & suggestions."""
    retriever, _, _, _ = _get_index()
    active_chunks = [c for c in retriever.chunks if not c.is_superseded]
    active_text = "\n".join(f"{c.chapter_title} {c.section_title} {c.body}".lower() for c in active_chunks)

    categories = [cat for cat, keywords in _POLICY_CATEGORIES if any(kw in active_text for kw in keywords)]
    suggestions = [(q, tag, sub) for q, tag, sub, kw in _SUGGESTED_CARDS if kw in active_text]
    return categories, suggestions


def _get_handbook_ui_state() -> tuple[bool, list[str], list[tuple[str, str, str]]]:
    """Inspect the active handbook safely without repeated disk reads or re-indexing."""
    hb = handbook_path()
    if not hb.exists():
        return False, [], []
    try:
        mtime_ns = hb.stat().st_mtime_ns
        categories, suggestions = _load_handbook_state_cached(str(hb), mtime_ns)
        return True, categories, suggestions
    except OSError:
        return False, [], []


@st.cache_data(ttl=20, show_spinner=False)
def _check_model_reachability_cached(base: str, has_key: bool, timeout: float = 0.4) -> bool:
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


def _check_model_reachability(timeout: float = 0.4) -> bool:
    """Check whether the configured LLM endpoint responds without exposing URLs or keys."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    has_key = bool(os.environ.get("LLM_API_KEY", ""))
    return _check_model_reachability_cached(base, has_key, timeout=timeout)


def _normalize_backend_result(raw_result: object) -> tuple[str, str | None]:
    """Normalize backend return structure without duplicating backend logic."""
    if isinstance(raw_result, dict):
        ans = str(raw_result.get("answer") or "Please ask HR").strip()
        sec = raw_result.get("section")
        sec_str = str(sec).strip() if sec else None
        return ans, sec_str
    text = str(raw_result or "").strip()
    if not text:
        return "Please ask HR", None
    return text, None


def _format_answer_html(text: str) -> str:
    """Format multi-line paragraphs and bullet lists safely using HTML escaping."""
    blocks: list[str] = []
    bullets: list[str] = []

    def flush_bullets() -> None:
        if bullets:
            items = "".join(f"<li>{html.escape(b)}</li>" for b in bullets)
            blocks.append(f"<ul>{items}</ul>")
            bullets.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_bullets()
            continue
        if line.startswith(("- ", "* ", "• ")):
            bullets.append(line[2:].strip())
        else:
            flush_bullets()
            blocks.append(f"<p>{html.escape(line)}</p>")

    flush_bullets()
    return "".join(blocks) if blocks else f"<p>{html.escape(text)}</p>"


def _render_navbar(handbook_ok: bool, model_online: bool) -> None:
    if not handbook_ok:
        pill = '<span class="status-pill status-err">● Handbook Missing</span>'
    elif model_online:
        pill = '<span class="status-pill status-ready">● Assistant Ready</span>'
    else:
        pill = '<span class="status-pill status-warn">● Model Offline (Fallback Active)</span>'

    st.markdown(
        f"""
        <div class="top-navbar">
            <div class="nav-left">
                {_BRAND_SVG}
                <div>
                    <div class="nav-title-row">
                        <span class="nav-title">HR Policy Assistant</span>
                        <span class="nav-company-tag">Tarangini Softworks</span>
                    </div>
                    <p class="nav-subtitle">Intelligent Employee Policy Support</p>
                </div>
            </div>
            <div>{pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div>{_HERO_SVG}</div>
            <div>
                <h1 class="hero-headline">Your HR Questions. Clear Answers.</h1>
                <p class="hero-desc">
                    Get quick answers to employee policies, workplace guidelines, leave information,
                    and HR procedures.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_user_message(text: str) -> None:
    safe = html.escape(text)
    st.markdown(
        f"""
        <div class="chat-row chat-row-user">
            <div class="bubble-user">{safe}</div>
            <div class="avatar avatar-user" title="Employee">You</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_message(ans: str, section: str | None, model_offline_note: bool = False) -> None:
    formatted_body = _format_answer_html(ans)
    is_refusal = section is None or "ask hr" in re.sub(r"\s+", " ", ans.lower())

    extra_html = ""
    if section and not is_refusal:
        safe_sec = html.escape(section)
        extra_html += f'<div class="source-badge">📄 Source: Section {safe_sec}</div>'
    else:
        extra_html += (
            '<div class="fallback-box">'
            "This question is not covered or cannot be resolved from the available handbook. "
            "<strong>Please ask HR</strong> directly."
            "</div>"
        )

    if model_offline_note:
        extra_html += (
            '<div class="offline-caption">'
            "Language model endpoint unavailable; answered using grounded handbook extraction."
            "</div>"
        )

    st.markdown(
        f"""
        <div class="chat-row chat-row-assistant">
            <div class="avatar avatar-bot" title="HR Assistant">HR</div>
            <div class="bubble-assistant">{formatted_body}{extra_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _reset_conversation() -> None:
    st.session_state.messages = []
    st.session_state.is_processing = False
    st.session_state.last_submitted = None


def _submit_question(question_text: str, model_online: bool, fast_mode: bool = False) -> None:
    """Process one non-empty question safely through assistant.qa.answer."""
    cleaned = " ".join(question_text.strip().split())
    if not cleaned or st.session_state.get("is_processing"):
        return

    # Prevent accidental duplicate back-to-back submission of an identical active prompt
    if (
        st.session_state.messages
        and st.session_state.messages[-1]["role"] == "assistant"
        and len(st.session_state.messages) >= 2
        and st.session_state.messages[-2]["content"] == cleaned
        and st.session_state.get("last_submitted") == cleaned
    ):
        return

    st.session_state.is_processing = True
    st.session_state.last_submitted = cleaned
    st.session_state.messages.append({"role": "user", "content": cleaned})

    prev_fast = os.environ.get("ASSISTANT_FAST_MODE")
    if fast_mode:
        os.environ["ASSISTANT_FAST_MODE"] = "1"
    else:
        os.environ.pop("ASSISTANT_FAST_MODE", None)

    spinner_label = "Searching handbook..." if fast_mode else "Searching handbook and verifying answer..."
    try:
        with st.spinner(spinner_label):
            try:
                raw = answer(cleaned)
                ans, sec = _normalize_backend_result(raw)
                err_msg = None
            except FileNotFoundError:
                ans, sec = "Please ask HR", None
                err_msg = "Handbook file not found. Run `python data/generate.py --me <your-email>` first."
            except Exception:
                ans, sec = "Please ask HR", None
                err_msg = "Unable to complete the request right now. Please try again or contact HR."
    finally:
        st.session_state.is_processing = False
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


def _render_sidebar(handbook_ok: bool, categories: list[str]) -> bool:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sb-brand">
                {_BRAND_SVG}
                <div>
                    <div class="sb-brand-title">Tarangini Softworks</div>
                    <div class="sb-brand-sub">HR Policy Assistant</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown('<div class="sb-section-label">About the Assistant</div>', unsafe_allow_html=True)
        st.write(
            "Provides accurate answers strictly from the company employee handbook, cites the "
            "supporting section, and replies **Please ask HR** when information is not covered."
        )

        st.markdown('<div class="sb-section-label">Policy Categories</div>', unsafe_allow_html=True)
        if handbook_ok and categories:
            chips = "".join(f'<span class="sb-cat-chip">✓ {html.escape(c)}</span>' for c in categories)
            st.markdown(f'<div class="sb-cat-list">{chips}</div>', unsafe_allow_html=True)
        else:
            st.caption("Generate `data/handbook.md` to view covered policy categories.")

        st.markdown('<div class="sb-section-label">Quick Actions</div>', unsafe_allow_html=True)
        col_new, col_clear = st.columns(2)
        if col_new.button("✨ New Chat", key="new_chat_btn", use_container_width=True):
            _reset_conversation()
            st.rerun()
        if col_clear.button("🗑️ Clear Conversation", key="clear_chat_btn", use_container_width=True):
            _reset_conversation()
            st.rerun()

        fast_mode = st.toggle(
            "⚡ Fast Mode (~10ms)",
            value=False,
            help="Uses instant grounded handbook extraction without waiting for local Ollama CPU inference.",
        )

        st.markdown('<div class="sb-section-label">Important Notice</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sb-notice-box">'
            "Answers are based on the available employee handbook. For policies not covered in the "
            "handbook, please contact HR."
            "</div>",
            unsafe_allow_html=True,
        )
    return fast_mode


def _render_suggested_cards(suggestions: list[tuple[str, str, str]], model_online: bool, fast_mode: bool) -> None:
    if not suggestions:
        return
    st.markdown("**Suggested Questions**")
    for row_start in range(0, len(suggestions), 2):
        row_items = suggestions[row_start : row_start + 2]
        cols = st.columns(len(row_items))
        for offset, (col, (q_text, tag, subtitle)) in enumerate(zip(cols, row_items)):
            idx = row_start + offset
            label = f"{q_text}\n[{tag}] — {subtitle}"
            if col.button(
                label,
                key=f"suggested_{idx}",
                use_container_width=True,
                disabled=bool(st.session_state.get("is_processing")),
            ):
                st.session_state.last_submitted = None
                _submit_question(q_text, model_online, fast_mode=fast_mode)
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="HR Policy Assistant | Tarangini Softworks",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "is_processing" not in st.session_state:
        st.session_state.is_processing = False
    if "last_submitted" not in st.session_state:
        st.session_state.last_submitted = None

    handbook_ok, categories, suggestions = _get_handbook_ui_state()
    model_online = _check_model_reachability() if handbook_ok else False

    fast_mode = _render_sidebar(handbook_ok, categories)
    _render_navbar(handbook_ok, model_online)

    if not handbook_ok:
        st.error(
            "Employee handbook (`data/handbook.md`) not found. "
            "Run `python data/generate.py --me <your-email>` from the project root and refresh."
        )
    elif not model_online:
        st.warning(
            "The AI language model endpoint is currently unavailable. You can still ask questions using "
            "grounded handbook extraction, or start Ollama (`ollama run llama3.2`) for full responses."
        )

    # Show Hero + Suggested Question Cards prominently when starting a new conversation
    if not st.session_state.messages:
        _render_hero()
        _render_suggested_cards(suggestions, model_online, fast_mode)
    else:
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

    user_prompt = st.chat_input(
        "Ask anything about company HR policies...",
        disabled=not handbook_ok or bool(st.session_state.get("is_processing")),
    )
    if user_prompt is not None:
        if not user_prompt.strip():
            st.warning("Please enter a question about company HR policies.")
        else:
            st.session_state.last_submitted = None
            _submit_question(user_prompt, model_online, fast_mode=fast_mode)
            st.rerun()

    st.markdown(
        '<div class="footer-disclaimer">'
        "Answers are based on the available employee handbook. For policies not covered in the handbook, please contact HR."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
