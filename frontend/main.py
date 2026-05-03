import streamlit as st
import requests

st.set_page_config(
    page_title="GJIMT ChatBot",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_URL = "http://127.0.0.1:8000"

# ── Session state defaults ────────────────────────────────────────────────────
for key, default in {
    "messages":       [],
    "uploaded_files": set(),
    "last_input":     None,
    "doc_paths":      {},
    "documents":      None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── API helpers ───────────────────────────────────────────────────────────────

def get_documents() -> list[dict]:
    """GET /documents — no user_id in path (backend uses hardcoded USER_ID)."""
    try:
        res = requests.get(f"{BASE_URL}/documents", timeout=5)
        if res.status_code == 200:
            return res.json().get("documents", [])
        st.warning(f"Could not load documents ({res.status_code})")
    except Exception as e:
        st.warning(f"Could not reach backend: {e}")
    return []


def upload_file(file) -> str | None:
    """POST /upload — multipart file only (no user_id form field expected by backend)."""
    files = {
        "file": (
            file.name,
            file.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    }
    try:
        res = requests.post(f"{BASE_URL}/upload", files=files, timeout=60)
        if res.status_code == 200:
            return res.json().get("path")
        st.error(f"Upload failed ({res.status_code}): {res.text}")
    except Exception as e:
        st.error(f"Upload error: {e}")
    return None


def ask_question(question: str) -> str:
    """
    POST /chat
    Backend schema: { question: str, path: Optional[str] }
    """
    # Use the path of the most recently uploaded doc, if any
    active_path = next(iter(st.session_state.doc_paths.values()), None)

    payload = {
        "question": question,
        "path":     active_path,
    }
    try:
        res = requests.post(f"{BASE_URL}/chat", json=payload, timeout=60)
        if res.status_code == 200:
            data = res.json()
            return data.get("answer", "No response received.")
        return f"Error {res.status_code}: {res.text}"
    except Exception as e:
        return f"Request failed: {e}"


def delete_document(path: str) -> bool:
    """DELETE /delete?path=<path>"""
    try:
        res = requests.delete(f"{BASE_URL}/delete", params={"path": path}, timeout=10)
        return res.status_code == 200
    except Exception as e:
        st.error(f"Delete error: {e}")
        return False


# ── Load documents once on first render ──────────────────────────────────────
if "initialized" not in st.session_state:
    st.session_state.documents = get_documents()
    st.session_state.initialized = True


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# GJIMT ChatBot")
    st.markdown("---")

    # Upload
    st.markdown("### Upload File")
    uploaded_file = st.file_uploader(
        "Drop an Excel file",
        type=["xlsx"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        if uploaded_file.name not in st.session_state.uploaded_files:
            with st.spinner("Uploading…"):
                saved_path = upload_file(uploaded_file)

            if saved_path:
                st.success("Uploaded successfully!")
                st.session_state.uploaded_files.add(uploaded_file.name)
                st.session_state.doc_paths[uploaded_file.name] = saved_path

                new_doc = {
                    "filename":    uploaded_file.name,
                    "source":      saved_path,
                    "chunk_count": 0,
                }
                if st.session_state.documents is None:
                    st.session_state.documents = [new_doc]
                else:
                    # Avoid duplicates
                    existing_sources = {d["source"] for d in st.session_state.documents}
                    if saved_path not in existing_sources:
                        st.session_state.documents.append(new_doc)
            else:
                st.error("Upload failed.")
        else:
            st.info("Already uploaded in this session.")

    st.markdown("---")

    # Documents list with delete buttons
    st.markdown("### Documents")

    docs = st.session_state.documents or []
    if docs:
        for i, doc in enumerate(docs):
            name   = doc.get("filename", "Unknown")
            source = doc.get("source", "")
            chunks = doc.get("chunk_count", 0)

            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"📊 **{name}**")
                if chunks:
                    st.caption(f"{chunks} chunks")
            with col2:
                if st.button("🗑️", key=f"del_{i}", help=f"Delete {name}"):
                    with st.spinner(f"Deleting {name}…"):
                        ok = delete_document(source)
                    if ok:
                        st.session_state.documents = [
                            d for d in st.session_state.documents
                            if d["source"] != source
                        ]
                        st.session_state.doc_paths.pop(name, None)
                        st.session_state.uploaded_files.discard(name)
                        st.success(f"Deleted {name}")
                        st.rerun()
                    else:
                        st.error("Delete failed.")
    else:
        st.caption("No documents yet. Upload a file to get started.")


# ── MAIN — CHAT ───────────────────────────────────────────────────────────────
st.markdown(
    "<h2 style='text-align:center'>Hi! How can I assist you today?</h2>",
    unsafe_allow_html=True,
)

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Default greeting
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.write("Ask me about GJIMT Courses")

# Input
user_input = st.chat_input("Ask a question about your data…")

if user_input and user_input != st.session_state.last_input:
    st.session_state.last_input = user_input
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            reply = ask_question(user_input)
        st.write(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()