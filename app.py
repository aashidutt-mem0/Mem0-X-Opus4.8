from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import requests
import streamlit as st


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-opus-4-8"
ANTHROPIC_VERSION = "2023-06-01"
MEM0_API_URL = "https://api.mem0.ai"
MEM0_AGENT_ID = "opus-4-8-cross-session-demo"
SESSION_ONE_DEFAULT = (
    "I joined a new company 5 weeks ago. The codebase feels massive, "
    "and my manager said it usually takes 3 months to feel settled."
)
SESSION_TWO_DEFAULT = (
    "It's 4 weeks later. I shipped my first feature, but I still feel behind. "
    "Based on what I told you before, how long have I been here and should I be worried?"
)


def load_env_file() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def anthropic_chat(api_key: str, system: str, user_message: str, max_tokens: int = 500) -> dict[str, Any]:
    response = requests.post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        },
        json={
            "model": ANTHROPIC_MODEL,
            "system": system,
            "messages": [{"role": "user", "content": user_message}],
            "max_tokens": max_tokens,
        },
        timeout=120,
    )
    if response.status_code >= 400:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Anthropic error {response.status_code}: {detail}")

    data = response.json()
    text_blocks = []
    for block in data.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            text_blocks.append(str(block.get("text", "")))
    return {
        "content": "\n".join(text_blocks).strip(),
        "usage": data.get("usage", {}),
        "model": data.get("model", ANTHROPIC_MODEL),
    }


def mem0_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def normalize_memories(search_result: Any) -> list[str]:
    if isinstance(search_result, dict):
        items = search_result.get("results", search_result.get("memories", []))
    else:
        items = search_result or []

    memories: list[str] = []
    for item in items:
        if isinstance(item, str):
            memories.append(item)
        elif isinstance(item, dict):
            text = item.get("memory") or item.get("text") or item.get("content")
            if text:
                memories.append(str(text))
    return memories


def store_session_one_memory(mem0_key: str, user_id: str, run_id: str, fact: str) -> Any:
    response = requests.post(
        f"{MEM0_API_URL}/v3/memories/add/",
        headers=mem0_headers(mem0_key),
        json={
            "messages": [{"role": "user", "content": fact}],
            "user_id": user_id,
            "run_id": run_id,
            "agent_id": MEM0_AGENT_ID,
            "metadata": {"demo": "cross_session_memory"},
        },
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Mem0 add error {response.status_code}: {response.text}")
    data = response.json()
    event_id = data.get("event_id")
    if event_id:
        data["event"] = wait_for_mem0_event(mem0_key, event_id)
    return data


def wait_for_mem0_event(mem0_key: str, event_id: str, timeout_seconds: int = 30) -> dict[str, Any]:
    deadline = time.time() + timeout_seconds
    last_event: dict[str, Any] = {}
    while time.time() < deadline:
        response = requests.get(
            f"{MEM0_API_URL}/v1/event/{event_id}/",
            headers={"Authorization": f"Token {mem0_key}", "Accept": "application/json"},
            timeout=20,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Mem0 event error {response.status_code}: {response.text}")
        last_event = response.json()
        if last_event.get("status") in {"SUCCEEDED", "FAILED"}:
            return last_event
        time.sleep(1.5)
    return last_event or {"status": "TIMEOUT", "event_id": event_id}


def get_user_memories(mem0_key: str, user_id: str) -> list[str]:
    response = requests.post(
        f"{MEM0_API_URL}/v3/memories/?page=1&page_size=20",
        headers=mem0_headers(mem0_key),
        json={"filters": {"user_id": user_id}},
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Mem0 get memories error {response.status_code}: {response.text}")
    return normalize_memories(response.json())


def search_cross_session_memory(mem0_key: str, user_id: str, query: str) -> tuple[list[str], str]:
    response = requests.post(
        f"{MEM0_API_URL}/v3/memories/search/",
        headers=mem0_headers(mem0_key),
        json={
            "query": query,
            "filters": {"user_id": user_id},
            "top_k": 5,
            "threshold": 0.0,
            "rerank": True,
        },
        timeout=60,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Mem0 search error {response.status_code}: {response.text}")
    memories = normalize_memories(response.json())
    if memories:
        return memories, "semantic search"

    fallback_memories = get_user_memories(mem0_key, user_id)
    return fallback_memories, "scoped memory list fallback"


def answer_without_memory(anthropic_key: str, question: str) -> dict[str, Any]:
    system = (
        "You are Claude Opus 4.8. This is a brand-new session. "
        "You have no memory, no previous chat history, and no hidden user profile. "
        "If the question depends on something from a prior session, be honest that you do not know. "
        "Do not estimate, invent, or infer missing prior-session facts."
    )
    return anthropic_chat(anthropic_key, system, question)


def answer_with_mem0(anthropic_key: str, question: str, memories: list[str]) -> dict[str, Any]:
    memory_block = "\n".join(f"- {memory}" for memory in memories) or "- No relevant memories found."
    system = (
        "You are Claude Opus 4.8. You are starting a new session, but Mem0 has retrieved "
        "durable user memories from prior sessions. Use only these memories when the user asks "
        "about prior context. Do not estimate, invent, or infer facts that are not present in "
        "the retrieved memories or the current user message. You may perform arithmetic using "
        "numbers explicitly stated in those memories or in the current user message.\n\n"
        f"Retrieved Mem0 memories:\n{memory_block}"
    )
    return anthropic_chat(anthropic_key, system, question)


def init_state() -> None:
    if "user_id" not in st.session_state:
        st.session_state.user_id = f"demo-user-{uuid.uuid4().hex[:8]}"
    if "session_one_id" not in st.session_state:
        st.session_state.session_one_id = f"session-1-{uuid.uuid4().hex[:6]}"
    if "session_two_id" not in st.session_state:
        st.session_state.session_two_id = f"session-2-{uuid.uuid4().hex[:6]}"
    if "result" not in st.session_state:
        st.session_state.result = None
    if "session_one_text" not in st.session_state:
        st.session_state.session_one_text = SESSION_ONE_DEFAULT
    if "session_two_text" not in st.session_state:
        st.session_state.session_two_text = SESSION_TWO_DEFAULT


def reset_local_state() -> None:
    st.session_state.user_id = f"demo-user-{uuid.uuid4().hex[:8]}"
    st.session_state.session_one_id = f"session-1-{uuid.uuid4().hex[:6]}"
    st.session_state.session_two_id = f"session-2-{uuid.uuid4().hex[:6]}"
    st.session_state.result = None


def css() -> None:
    st.markdown(
        """
        <style>
          :root {
            --ink: #1b1b18;
            --muted: #6f6b63;
            --line: #e1ded6;
            --paper: #fffdfa;
            --mem0: #c9a84c;
            --good: #146b43;
            --soft-good: #edf7f1;
            --soft-bad: #fff2f2;
            --bad: #b94545;
          }
          .block-container {
            max-width: 980px;
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
          }
          h1, h2, h3 { color: var(--ink); letter-spacing: 0 !important; }
          .topbar {
            background: #191917;
            color: white;
            border-bottom: 3px solid var(--mem0);
            padding: 0.8rem 1rem;
            margin: -1.4rem -2rem 1.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
          }
          .brand { color: var(--mem0); font-weight: 800; font-size: 1.1rem; }
          .subtle { color: #bdb8ad; font-weight: 650; }
          .hero {
            background: var(--paper);
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 1rem;
          }
          .hero p { color: var(--muted); margin: 0.4rem 0 0; line-height: 1.55; }
          .ready-box {
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            background: white;
            color: var(--muted);
            margin-bottom: 1rem;
          }
          .missing-box {
            border: 1px solid #f0b4b4;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            background: var(--soft-bad);
            color: var(--bad);
            margin-bottom: 1rem;
          }
          .session-card {
            border: 1px solid var(--line);
            border-radius: 10px;
            padding: 1rem;
            background: white;
            height: 100%;
          }
          .session-card p { margin-bottom: 0; line-height: 1.55; }
          .session-label {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
          }
          .result-card {
            border-radius: 10px;
            padding: 1rem;
            min-height: 220px;
          }
          .raw { border: 1px solid #f0b4b4; background: var(--soft-bad); }
          .mem { border: 1px solid #9ed5b4; background: var(--soft-good); }
          .pill {
            display: inline-flex;
            border-radius: 999px;
            padding: 0.2rem 0.55rem;
            background: #191917;
            color: white;
            font-size: 0.75rem;
            font-weight: 800;
            margin: 0.15rem 0.15rem 0.15rem 0;
          }
          .memory-box {
            border-left: 4px solid var(--mem0);
            background: #fff8df;
            padding: 0.75rem 0.9rem;
            border-radius: 8px;
            margin: 0.75rem 0;
          }
          .small-note { color: var(--muted); font-size: 0.9rem; }
          div[data-testid="stTextInput"] input,
          div[data-testid="stTextArea"] textarea {
            border-radius: 8px;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


load_env_file()
st.set_page_config(page_title="Mem0 + Opus 4.8", page_icon="m", layout="centered")
init_state()
css()

env_anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
env_mem0_key = os.getenv("MEM0_API_KEY", "")
keys_ready = bool(env_anthropic_key and env_mem0_key)

st.markdown(
    """
    <div class="topbar">
      <div><span class="brand">mem0</span> <span class="subtle">× Claude Opus 4.8</span></div>
      <div class="subtle">Cross-session memory demo</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Can Opus 4.8 remember across sessions?</h1>
      <p>
        The demo uses the two-session prompt below. The app stores the Session 1 fact
        in Mem0, starts a fresh Session 2,
        then asks Opus 4.8 once without memory and once with Mem0 retrieval.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if keys_ready:
    st.markdown(
        '<div class="ready-box">Backend configuration loaded. Ready to run the live demo.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="missing-box">Backend configuration is missing. Add the required environment variables, then rerun the app.</div>',
        unsafe_allow_html=True,
    )

st.markdown("### Sessions")
view_cols = st.columns(2)
with view_cols[0]:
    with st.container(border=True):
        st.markdown("#### Session 1")
        st.caption("Stored in Mem0")
        st.write(st.session_state.session_one_text)
with view_cols[1]:
    with st.container(border=True):
        st.markdown("#### Session 2")
        st.caption("Fresh session question")
        st.write(st.session_state.session_two_text)

run_cols = st.columns([0.35, 0.2, 0.45])
with run_cols[0]:
    run_demo = st.button("Run live demo", type="primary", use_container_width=True, disabled=not keys_ready)
with run_cols[1]:
    if st.button("Clear output", use_container_width=True):
        st.session_state.result = None
        st.rerun()
with run_cols[2]:
    st.caption(f"Model: `{ANTHROPIC_MODEL}`")

if run_demo:
    session_one_fact = st.session_state.session_one_text
    session_two_question = st.session_state.session_two_text
    if not session_one_fact.strip() or not session_two_question.strip():
        st.error("Enter both a Session 1 message and a Session 2 message. The demo does not generate hidden data.")
    else:
        try:
            with st.status("Running real cross-session demo...", expanded=True) as status:
                st.write("1. Storing Session 1 fact in Mem0...")
                add_response = store_session_one_memory(
                    mem0_key=env_mem0_key,
                    user_id=st.session_state.user_id,
                    run_id=st.session_state.session_one_id,
                    fact=session_one_fact,
                )

                st.write("2. Searching Mem0 from Session 2...")
                memories, retrieval_method = search_cross_session_memory(
                    mem0_key=env_mem0_key,
                    user_id=st.session_state.user_id,
                    query=session_two_question,
                )

                st.write("3. Calling Opus 4.8 without memory...")
                raw_answer = answer_without_memory(env_anthropic_key, session_two_question)

                st.write("4. Calling Opus 4.8 with Mem0 memories...")
                mem0_answer = answer_with_mem0(env_anthropic_key, session_two_question, memories)

                st.session_state.result = {
                    "add_response": add_response,
                    "memories": memories,
                    "retrieval_method": retrieval_method,
                    "session_one_fact": session_one_fact,
                    "session_two_question": session_two_question,
                    "raw_answer": raw_answer,
                    "mem0_answer": mem0_answer,
                }
                status.update(label="Demo complete", state="complete", expanded=False)
        except Exception as exc:
            st.session_state.result = None
            st.error("The live demo failed.")
            st.code(str(exc), language="text")

result = st.session_state.result

if result:
    st.markdown("### What Mem0 retrieved")
    memories = result["memories"]
    st.caption(f"Retrieval method: {result.get('retrieval_method', 'semantic search')}")
    if memories:
        st.markdown(
            '<div class="memory-box">'
            + "".join(f'<span class="pill">{memory}</span>' for memory in memories)
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("Mem0 did not return a relevant memory. Try a more explicit Session 1 fact and rerun.")

    st.markdown("### Session 2 answers")
    out_cols = st.columns(2)
    with out_cols[0]:
        with st.container(border=True):
            st.markdown("#### Opus 4.8 only")
            st.caption("New session. No prior messages. No Mem0 retrieval.")
            st.markdown("**Question asked**")
            st.write(result["session_two_question"])
            st.divider()
            st.write(result["raw_answer"]["content"])
            raw_usage = result["raw_answer"].get("usage") or {}
            if raw_usage:
                st.caption(f"Tokens: {raw_usage}")

    with out_cols[1]:
        with st.container(border=True):
            st.markdown("#### Opus 4.8 + Mem0")
            st.caption("New session. Mem0 retrieves Session 1 memory for the same user.")
            st.markdown("**Question asked**")
            st.write(result["session_two_question"])
            st.divider()
            st.write(result["mem0_answer"]["content"])
            mem_usage = result["mem0_answer"].get("usage") or {}
            if mem_usage:
                st.caption(f"Tokens: {mem_usage}")
else:
    st.info("Run the demo to compare a fresh Opus 4.8 session with a Mem0-powered session.")
