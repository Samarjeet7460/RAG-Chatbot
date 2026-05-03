import streamlit as st
import requests

st.set_page_config(page_title="RAG Chat App")

st.title("GJIMT ChatBot")

USER_ID = "12345"
BASE_URL = "http://127.0.0.1:8000"



# -------------------------------
# Session State Initialization
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = set()

if "last_input" not in st.session_state:
    st.session_state.last_input = None

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None

if "doc_paths" not in st.session_state:
    st.session_state.doc_paths = {} 

if "documents" not in st.session_state:
    st.session_state.documents = None



# -------------------------------
# Delete Button Pop-up
# -------------------------------
@st.dialog("Delete Document?")
def show_popup(doc_name: str, doc_source: str):
    st.markdown("### ⚠️ Confirm Deletion")
    st.write(f"Are you sure you want to delete '{doc_name}'? This action cannot be undone.")
    st.divider()

    col1, col2, col3 = st.columns([6, 1, 1])

    with col2:
        st.button("Cancel", key=f"cancel_{doc_name}")

    with col3:
        if st.button("Confirm", type="primary", key=f"confirm_{doc_name}"):
            try:
                delete_file = requests.delete(
                    url=f"{BASE_URL}/delete",
                    params={"user_id": USER_ID, "path": doc_source},
                )

                if delete_file.status_code == 200:
                    st.success("Document deleted successfully!")

                    # ✅ Remove from session state immediately so the UI updates
                    # right away — no waiting for Pinecone propagation
                    st.session_state.documents = [
                        d for d in (st.session_state.documents or [])
                        if d["source"] != doc_source
                    ]
                    st.session_state.uploaded_files.discard(doc_name)
                    st.session_state.doc_paths.pop(doc_name, None)

                    # Clear the API cache so a future page refresh fetches fresh data
                    get_documents.clear()
                    st.rerun()
                else:
                    st.error(f"Error: {delete_file.text}")
            except Exception as e:
                st.error(f"Delete request failed: {str(e)}")


# -------------------------------
# API Helpers
# -------------------------------
def get_documents(user_id):
    try:
        res = requests.get(f"{BASE_URL}/documents/{user_id}")
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return {"documents": []}


def upload_file(file):
    """Upload a PDF and return the server-side save path, or None on failure."""
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    data = {"user_id": USER_ID}

    try:
        res = requests.post(f"{BASE_URL}/upload", files=files, data=data)
        if res.status_code == 200:
            return res.json().get("path")
        else:
            st.error(f"Upload failed: {res.text}")
            return None
    except Exception as e:
        st.error(f"Upload failed: {str(e)}")
        return None


def ask_question(question: str) -> str:
    payload = {
        "user_id": USER_ID,
        "question": question,
        "thread_id": st.session_state.thread_id,
        "path": next(iter(st.session_state.doc_paths.values()), None),
    }

    try:
        res = requests.post(f"{BASE_URL}/chat", json=payload)
        if res.status_code == 200:
            data = res.json()
            st.session_state.thread_id = data.get("thread_id", st.session_state.thread_id)
            return data.get("answer", "No response")
        else:
            return f"Error: {res.text or f'HTTP {res.status_code}'}"
    except Exception as e:
        return f"Request failed: {str(e)}"


# -------------------------------
# Sidebar (Upload + Docs)
# -------------------------------
with st.sidebar:
    st.header("Upload PDF")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file:
        if uploaded_file.name not in st.session_state.uploaded_files:
            with st.spinner("Uploading file..."):
                saved_path = upload_file(uploaded_file)

            if saved_path is not None:
                st.success("File uploaded successfully!")
                st.session_state.uploaded_files.add(uploaded_file.name)
                st.session_state.doc_paths[uploaded_file.name] = saved_path

                # ✅ Add the new doc directly to session state so it appears
                # instantly without a cache-clear + refetch round-trip
                new_doc = {
                    "filename": uploaded_file.name,
                    "source": saved_path,
                    "chunk_count": 0,
                }
                if st.session_state.documents is None:
                    st.session_state.documents = [new_doc]
                else:
                    st.session_state.documents.append(new_doc)

                get_documents.clear()
            else:
                st.error("Upload failed")
        else:
            st.info("File already uploaded")

    st.divider()
    st.subheader("Previous Documents")

    # ✅ Fetch from API only on the very first load; after that, session_state
    # is the single source of truth — instant deletes, no Pinecone lag
    if st.session_state.documents is None:
        fetched = get_documents(USER_ID)
        st.session_state.documents = fetched.get("documents", [])

    if st.session_state.documents:
        for file in st.session_state.documents:
            if st.button(f"📄 {file['filename']}", use_container_width=True):
                show_popup(doc_name=file["filename"], doc_source=file["source"])
    else:
        st.write("No documents uploaded yet")


# -------------------------------
# Chat UI
# -------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Enter your message...")

if user_input and user_input != st.session_state.last_input:
    st.session_state.last_input = user_input

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("Thinking..."):
        bot_reply = ask_question(user_input)

    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

    st.rerun()