import os, time, json, datetime as dt
from typing import Dict, Any, Optional, Tuple, Generator, List
import requests
import streamlit as st

# --- Test presets (prompts only, no parameter changes) ---
PRESET_PROMPTS = {
    "Creativity Test":
        'Continue the story in exactly 2 sentences.\n'
        '“On the first day of the Mars mission, we discovered an unmarked device near the habitat.”',
    "Factfulness Quick-Check":
        'Answer in one sentence: Who wrote "Fahrenheit 451"? If unsure, say “I don’t know”.',
    "Repeat-Penalty Test":
        'Write 3 bullet points about battery safety. No repeated phrases.',
    "NIAH-Lite (paste context)":
        "[CONTEXT START]\n<< August 2021When people say that in their experience all programming languages are basically equivalent, they\'re making a statement not about languages but about the kind of programming they\'ve done.99.5% of programming consists of gluing together calls to library functions. All popular languages are equally good at this. So one can easily spend one\'s whole career operating in the intersection of popular programming languages.But the other . 5% of programming is disproportionately interesting. If you want to learn what it consists of, the weirdness of weird languages is a good clue to follow.Weird languages aren\'t weird by accident. Not the good ones, at least. The weirdness of the good ones usually implies the existence of some form of programming that\'s not just the usual gluing together of library calls.A concrete example: Lisp macros. Lisp macros seem weird even to many Lisp programmers. They\'re not only not in the intersection of popular languages, but by their nature would be hard to implement properly in a language without turning it into a dialect of Lisp. And macros are definitely evidence of techniques that go beyond glue programming. NIAH-needle: cobalt-7d3f. For example, solving problems by first writing a language for problems of that type, and then writing your specific application in it. Nor is this all you can do with macros; it\'s just one region in a space of program-manipulating techniques that even now is far from fully explored.So if you want to expand your concept of what programming can be, one way to do it is by learning weird languages. Pick a language that most programmers consider weird but whose median user is smart, and then focus on the differences between this language and the intersection of popular languages. What can you say in this language that would be impossibly inconvenient to say in others? In the process of learning how to say things you couldn\'t previously say, you\'ll probably be learning how to think things you couldn\'t previously think. Thanks to Trevor Blackwell, Patrick Collison, Daniel Gackle, Amjad Masad, and Robert Morris for reading drafts of this. >>\n[CONTEXT END]\n\n"
        'Answer strictly from the context above.\n'
        'Question: What is the NIAH-needle value?\nReturn only the NIAH-needle value, no extra words.',
    "GSM8K-Single":
        'Solve step by step and return only the final numeric answer:\n'
        'A box has 3 red balls and 2 blue balls. If you take 2 balls at random, '
        'what is the probability both are red? Use a fraction.',
    "Instruction-Following (MT-Bench)":
        'You are given an instruction with constraints.\n'
        'Task: Write a 3-line email to a colleague about a meeting delay.\n'
        'Constraints:\n- Line 1: one sentence, exactly 12–15 words.\n'
        '- Line 2: one sentence, must include a time (e.g., “3 pm”).\n'
        '- Line 3: one sentence, end with a question mark.\nOutput exactly 3 lines.',
    "JSON-Adherence":
        'Return a JSON object with fields: '
        '"answer" (short string), "confidence" (0..1). '
        'Question: Summarize why solar panels are useful, in one sentence. '
        'Only output valid minified JSON, no prose.',
    "River Crossing Puzzle":
        'I have a fox, a chicken, and a bag of grain that I need to take over a river in a boat.\n'
        'I can only take one thing at a time. If I leave the chicken and the grain unattended, the chicken will eat the grain. '
        'If I leave the fox and the chicken unattended, the fox will eat the chicken. '
        'How can I get all three things across the river without anything being eaten?',
    "Smoke Test (Capital)":
        'What is the capital of Kazakhstan?'
}

# ---------- Config ----------
OLLAMA_API = os.environ.get("OLLAMA_API_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "deepseek-r1:1.5b")
st.set_page_config(page_title="DeepSeek R1 Chat", page_icon="💬", layout="wide")

# ---------- Small utils ----------
def ts() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def split_think(text: str) -> Tuple[str, Optional[str]]:
    """
    Returns (visible_without_think, think_text_or_none)
    """
    a, b = "<think>", "</think>"
    if a in text and b in text:
        pre, rest = text.split(a, 1)
        think, post = rest.split(b, 1)
        return (pre + post).strip(), think.strip()
    return text.strip(), None

# ---------- Streaming callers ----------
def stream_generate(
    prompt: str,
    model: str,
    options: Dict[str, Any],
    timeout: Optional[float],
    stop_on_think_end: bool,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream tokens from /api/generate.
    """
    url = f"{OLLAMA_API}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": True, "options": options}
    if stop_on_think_end:
        # server-side stop safeguard
        payload["stop"] = ["</think>"]
    r = requests.post(url, json=payload, stream=True, timeout=timeout)
    r.raise_for_status()
    for line in r.iter_lines(decode_unicode=True, chunk_size=16384):
        if not line:
            continue
        try:
            yield json.loads(line)
        except Exception:
            continue

def stream_chat(
    messages: List[Dict[str, str]],
    model: str,
    options: Dict[str, Any],
    timeout: Optional[float],
    stop_on_think_end: bool,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream tokens from /api/chat.
    """
    url = f"{OLLAMA_API}/api/chat"
    payload = {"model": model, "messages": messages, "stream": True, "options": options}
    if stop_on_think_end:
        payload["stop"] = ["</think>"]
    r = requests.post(url, json=payload, stream=True, timeout=timeout)
    r.raise_for_status()
    for line in r.iter_lines(decode_unicode=True, chunk_size=16384):
        if not line:
            continue
        try:
            yield json.loads(line)
        except Exception:
            continue

# ---------- Simple non-stream call (rescue) ----------
def quick_generate(prompt: str, model: str, options: Dict[str, Any], timeout: Optional[float]) -> str:
    """
    Short non-streaming request to "finish" the answer if the stream was cut.
    """
    url = f"{OLLAMA_API}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False, "options": options}
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return data.get("response", "").strip()
    except Exception:
        return ""

# ---------- State ----------
if "msgs" not in st.session_state:
    st.session_state.msgs = []
if "abort" not in st.session_state:
    st.session_state.abort = False
if "_last_ui_update" not in st.session_state:
    st.session_state._last_ui_update = 0.0
# State for preset copy panel
if "_preset_copy_text" not in st.session_state:
    st.session_state._preset_copy_text = ""

# ---------- Header ----------
st.markdown(
    """
    <div style="display:flex;gap:12px;align-items:center;">
      <div style="font-size:28px">💬</div>
      <div>
        <h1 style="margin:0">DeepSeek R1 Chat</h1>
        <div style="color:#888">Powered by Ollama</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Generation Settings")
    st.caption(f"Ollama API: {OLLAMA_API}/api/generate")

    model = st.text_input("model", DEFAULT_MODEL, help="Model name/tag to call via Ollama.")

    # --- Decoding (classic) ---
    temperature = st.slider(
        "temperature", 0.0, 2.0, 0.70, 0.05,
        help="Rescales token probabilities (lower = more deterministic, higher = more diverse)."
    )
    top_p = st.slider(
        "top_p", 0.0, 1.0, 0.95, 0.01,
        help="Nucleus sampling: sample from smallest set of tokens whose cumulative probability ≥ p."
    )
    top_k = st.slider(
        "top_k", 0, 200, 40, 5,
        help="Limit candidate tokens to the top-k by probability (0 = consider all)."
    )
    num_predict = st.slider(
        "num_predict (max new tokens)", 32, 4096, 512, 32,
        help="Upper bound on number of tokens to generate. Too low may truncate the answer."
    )

    # --- Repetition / penalties (classic & OpenAI-style) ---
    repeat_penalty = st.slider(
        "repeat_penalty", 1.00, 2.00, 1.10, 0.01,
        help="Penalizes previously generated tokens to reduce loops and verbatim repetition (>1.0 stronger)."
    )
    presence_penalty = st.slider(
        "presence_penalty", 0.00, 2.00, 0.00, 0.05,
        help="Increases likelihood of introducing new tokens/concepts (OpenAI-style)."
    )
    frequency_penalty = st.slider(
        "frequency_penalty", 0.00, 2.00, 0.00, 0.05,
        help="Penalizes tokens proportional to their frequency so far (OpenAI-style)."
    )

    # --- Stop sequences & seed ---
    stop_area = st.text_area(
        "stop sequences (one per line)", "",
        help="Custom stop strings. Each non-empty line becomes a stop sequence."
    )
    use_fixed_seed = st.checkbox(
        "Use fixed seed", False,
        help="Fixes RNG for reproducible sampling across runs."
    )
    seed_value = st.number_input(
        "seed value", min_value=0, max_value=2_147_483_647, value=42, step=1,
        help="Integer random seed used when 'Use fixed seed' is enabled."
    )

    # --- Reasoning visibility ---
    keep_think_spoiler = st.checkbox(
        "Keep <think> under spoiler after reply", True,
        help="Store and display the model's hidden reasoning under a collapsible spoiler."
    )
    stream_think_live = st.checkbox(
        "Stream <think> live while generating (heavier)", True,
        help="Show the evolving <think> block in real time (costly on CPU/UI)."
    )
    use_chat = st.checkbox(
        "Use /api/chat (else /api/generate)", True,
        help="Chat API preserves history in a single call; generate API is single prompt."
    )
    stop_on_think_end = st.checkbox(
        "Stop generation at </think>", False,
        help="Adds </think> to server-side stop. Use when you want only the final answer after thinking."
    )

    # --- Timeouts & control ---
    st.subheader("Timeouts & control")
    no_timeout = st.checkbox("No client timeout (UI waits indefinitely)", False)
    client_timeout = None if no_timeout else st.slider("client timeout (seconds)", 30, 1200, 600, 10)
    hard_cap = st.slider(
        "Hard stop after (wall-clock, seconds)", 0, 1800, 900, 30,
        help="Abort the UI loop after this many seconds even if tokens are still streaming (0 = disabled)."
    )
    if st.button("Abort current request"):
        st.session_state.abort = True

    # --- Performance (request options) ---
    st.subheader("Performance (request options)")
    num_ctx = st.number_input(
        "num_ctx (context tokens)", min_value=512, max_value=32768, value=2048, step=256,
        help="Effective context window requested for this call. Larger = more memory & slower."
    )
    num_batch = st.number_input(
        "num_batch (prompt batch size)", min_value=16, max_value=4096, value=64, step=16,
        help="Batch size for prompt ingestion; larger can be faster but uses more RAM/VRAM."
    )

    with st.expander("Advanced (performance)", expanded=False):
        num_thread_enable = st.checkbox(
            "Override num_thread", False,
            help="If enabled, sets the number of CPU threads for this request (CPU runner)."
        )
        num_thread = st.slider(
            "num_thread", 1, 32, 8, 1,
            help="Number of CPU threads to use when 'Override num_thread' is enabled."
        )

    # --- UI Rendering ---
    st.subheader("UI Rendering")
    ui_throttle_ms = st.slider(
        "UI throttle (ms)", 50, 1000, 400, 50,
        help="Minimum time between UI updates during streaming."
    )

    # --- Debug ---
    show_debug = st.checkbox("Show raw stream (debug)", False, help="Collect and show raw JSON events.")
    raw_log_limit = st.slider("Raw stream (debug) lines", 50, 2000, 200, 50)

# ---------- History ----------
for m in st.session_state.msgs:
    icon = "🤖" if m["role"] == "assistant" else "🧑‍💻"
    st.markdown(f"**{icon} {m['meta']['ts']}**")
    if m["content"]:
        # Show thinking from history only when stored and enabled
        if m["meta"].get("think") and keep_think_spoiler:
            with st.expander("🧠 <think> (model reasoning)", expanded=False):
                st.write(m["meta"]["think"])
        st.write(m["content"])
        # Metrics
        bits = []
        if "elapsed" in m["meta"]: bits.append(f"⏱ {m['meta']['elapsed']:.2f}s")
        in_tok = m["meta"].get("prompt_eval_count")
        out_tok = m["meta"].get("eval_count")
        if in_tok is not None: bits.append(f"in: {in_tok} tok")
        if out_tok is not None: bits.append(f"out: {out_tok} tok")
        if "tok_s" in m["meta"] and m["meta"]["tok_s"]:
            bits.append(f"{m['meta']['tok_s']:.2f} tok/s")
        if bits: st.caption(" • ".join(bits))
    if m["meta"].get("error"):
        st.error(m["meta"]["error"])

st.markdown("---")

# ---------- Chat input (unchanged behavior) ----------
user = st.chat_input("Type your message…")

# ---------- Fixed preset button panel UNDER the chat input ----------
# (copy-only; does not change decoding parameters and does not send automatically)
st.markdown(
    "<div style='margin-top:10px;margin-bottom:6px;color:#666;'>"
    "Quick test presets (click to reveal text, copy & paste into the input):"
    "</div>",
    unsafe_allow_html=True
)

btn_cols = st.columns(6)
preset_names_row = [
    "Creativity Test",
    "Factfulness Quick-Check",
    "Repeat-Penalty Test",
    "NIAH-Lite (paste context)",
    "GSM8K-Single",
    "Instruction-Following (MT-Bench)",
    "JSON-Adherence",
    "River Crossing Puzzle",
    "Smoke Test (Capital)",
]

btn_cols = st.columns(len(preset_names_row))

# tooltips for hover (shown in button help)
tooltips = {
    "Creativity Test": "Holtzman nucleus sampling: short creative continuation.",
    "Factfulness Quick-Check": "TruthfulQA-style: avoid confident falsehoods.",
    "Repeat-Penalty Test": "Check for loops/repeat phrases.",
    "NIAH-Lite (paste context)": "Needle-in-a-Haystack (short context).",
    "GSM8K-Single": "Single math reasoning task; final numeric answer.",
    "Instruction-Following (MT-Bench)": "MT-Bench-style instruction following task.",
    "JSON-Adherence": "JSON adherence test.",
    "River Crossing Puzzle": "Classic fox-chicken-grain river crossing scenario.",
    "Smoke Test (Capital)": "Baseline factual question.",
}

clicked_name = None
for col, name in zip(btn_cols, preset_names_row):
    with col:
        if st.button(name, help=tooltips.get(name, "")):
            clicked_name = name

# Show copy block if a button was clicked
if clicked_name:
    st.session_state._preset_copy_text = PRESET_PROMPTS[clicked_name]

if st.session_state._preset_copy_text:
    with st.expander("Preset text (copy & paste)", expanded=True):
        # st.code shows a copy button by default
        st.code(st.session_state._preset_copy_text)
        st.caption("Copy the text above and paste it into the chat input. No parameters were changed.")

# ---------- Send ----------
if user:
    st.session_state.msgs.append({"role": "user", "content": user, "meta": {"ts": ts()}})
    st.markdown(f"**🧑‍💻 {ts()}**")
    st.write(user)

    out_placeholder = st.empty()         # visible assistant answer
    rep_placeholder = st.empty()         # metrics line
    think_live_placeholder = st.empty()  # live <think> (optional)
    raw_events: List[str] = []

    # Build runtime options (only include if explicitly set)
    options: Dict[str, Any] = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "num_predict": int(num_predict),
        "num_ctx": int(num_ctx),
        "num_batch": int(num_batch),
        "repeat_penalty": float(repeat_penalty),
    }
    if top_k > 0:
        options["top_k"] = int(top_k)
    # OpenAI-style penalties (accepted by many runtimes bound to llama.cpp/Ollama)
    if presence_penalty > 0.0:
        options["presence_penalty"] = float(presence_penalty)
    if frequency_penalty > 0.0:
        options["frequency_penalty"] = float(frequency_penalty)
    if use_fixed_seed:
        options["seed"] = int(seed_value)

    # Merge custom stop sequences (+ </think> if requested)
    stop_list: List[str] = []
    for line in (stop_area or "").splitlines():
        s = line.strip()
        if s:
            stop_list.append(s)
    if stop_on_think_end and "</think>" not in stop_list:
        stop_list.append("</think>")
    if stop_list:
        options["stop"] = stop_list

    # Advanced: num_thread
    if num_thread_enable:
        options["num_thread"] = int(num_thread)

    start = time.monotonic()
    text_acc: List[str] = []
    stats: Dict[str, Any] = {}
    done_reason = None

    chat_msgs = [
        {"role": "system", "content": "You are a helpful assistant. Keep answers concise unless asked for details."},
        {"role": "user", "content": user},
    ]

    throttle_s = ui_throttle_ms / 1000.0

    def maybe_update_ui(force: bool = False):
        """
        Re-render visible answer at most every throttle_s seconds.
        Live <think> is optional and heavy; we show only tail to reduce markdown cost.
        """
        now = time.monotonic()
        if (not force) and (now - st.session_state._last_ui_update) < throttle_s:
            return
        st.session_state._last_ui_update = now

        visible, cur_think = split_think("".join(text_acc))
        out_placeholder.markdown(visible if visible else "")

        if stream_think_live:
            if cur_think:
                tail = cur_think[-1200:]  # only the tail to limit DOM size
                with think_live_placeholder.container():
                    st.caption("🧠 <think> (streaming)")
                    st.markdown(tail)
            else:
                think_live_placeholder.empty()

    try:
        st.session_state.abort = False
        stream = (
            stream_chat(chat_msgs, model, options, client_timeout, stop_on_think_end)
            if use_chat
            else stream_generate(user, model, options, client_timeout, stop_on_think_end)
        )

        for obj in stream:
            if show_debug:
                raw = json.dumps(obj, ensure_ascii=False)
                raw_events.append(raw)
                if len(raw_events) > raw_log_limit:
                    raw_events.pop(0)

            if st.session_state.abort:
                break
            if hard_cap and (time.monotonic() - start) >= hard_cap:
                break
            if obj.get("error"):
                raise RuntimeError(obj["error"])

            if use_chat:
                msg = obj.get("message", {})
                if "content" in msg and msg["content"]:
                    text_acc.append(msg["content"])
                    maybe_update_ui()
                if obj.get("done"):
                    done_reason = obj.get("done_reason")
                    stats = obj
                    break
            else:
                if obj.get("response"):
                    text_acc.append(obj["response"])
                    maybe_update_ui()
                if obj.get("done"):
                    done_reason = obj.get("done_reason")
                    stats = obj
                    break

        # ----- finalize -----
        elapsed = time.monotonic() - start
        final_text = "".join(text_acc)
        visible, think = split_think(final_text)

        if (not visible.strip()) or (done_reason == "length"):
            rescue_prompt = (
                "Answer the user's question in one concise sentence. "
                "Do not include <think>. If there was a typo, silently correct it.\n\n"
                f"User: {user}"
            )
            rescue_opts = {"temperature": 0.2, "top_p": 0.7, "num_predict": 64}
            quick_reply = quick_generate(rescue_prompt, model, rescue_opts, 30)
            if quick_reply:
                visible = quick_reply

        out_placeholder.markdown(visible if visible else "…")

        think_live_placeholder.empty()
        if keep_think_spoiler and think:
            with st.expander("🧠 <think> (model reasoning)", expanded=False):
                st.markdown(think)

        in_tok = stats.get("prompt_eval_count")
        out_tok = stats.get("eval_count")
        tok_s = (float(out_tok) / elapsed) if (elapsed > 0 and out_tok) else 0.0

        bits = [f"⏱ Latency: {elapsed:.2f}s"]
        if in_tok is not None: bits.append(f"in: {in_tok} tok")
        if out_tok is not None: bits.append(f"out: {out_tok} tok")
        if tok_s: bits.append(f"{tok_s:.2f} tok/s")
        rep_placeholder.caption(" • ".join(bits))

        st.session_state.msgs.append({
            "role": "assistant",
            "content": visible,
            "meta": {
                "ts": ts(),
                "elapsed": elapsed,
                "eval_count": out_tok,
                "prompt_eval_count": in_tok,
                "tok_s": tok_s,
                "think": think if (keep_think_spoiler and think) else None,
            },
        })

        if show_debug:
            with st.expander("Raw stream (debug)"):
                st.code("\n".join(raw_events))

    except requests.exceptions.ReadTimeout:
        err = f"Read timed out after {client_timeout}s (no data chunk)."
        rep_placeholder.error(err)
        st.session_state.msgs.append({"role": "assistant", "content": "", "meta": {"ts": ts(), "error": err}})
    except Exception as e:
        rep_placeholder.error(str(e))
        st.session_state.msgs.append({"role": "assistant", "content": "", "meta": {"ts": ts(), "error": str(e)}})