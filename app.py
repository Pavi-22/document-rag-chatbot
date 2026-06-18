import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
from docx import Document
import io
import time

#-------------PROCESS FILES-----------
@st.cache_data(show_spinner=False)
def process_files(file_names, file_bytes_list):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )

    chunks = []
    metadata = []

    for file, file_bytes in zip(file_names, file_bytes_list):
        name = file.lower()

        # ---------------- PDF ----------------
        if name.endswith(".pdf"):

            # 🔥 FIX: ensure fresh stream
            reader = PdfReader(file_bytes)

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()

                if text:
                    for c in splitter.split_text(text):
                        c = c.strip()
                        if len(c) > 40:
                            chunks.append(c)
                            metadata.append({
                                "source": file,
                                "page": page_num
                            })

        # ---------------- TXT ----------------
        elif name.endswith(".txt"):
            text = file_bytes.decode("utf-8")

            for c in splitter.split_text(text):
                c = c.strip()
                if len(c) > 40:
                    chunks.append(c)
                    metadata.append({
                        "source": file,
                        "page": "N/A"
                    })

        # ---------------- DOCX ----------------
        elif name.endswith(".docx"):

            file_stream = io.BytesIO(file_bytes.getvalue())
            doc = Document(file_stream)

            text = "\n".join([p.text for p in doc.paragraphs])

            for c in splitter.split_text(text):
                c = c.strip()
                if len(c) > 40:
                    chunks.append(c)
                    metadata.append({
                        "source": file,
                        "page": "N/A"
                    })

    return chunks, metadata

#--------build index-------
def build_index(chunks):

    # SAFETY CHECK
    if not chunks or len(chunks) == 0:
        return None

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False
    )

    embeddings = np.array(embeddings)

    # safety for single chunk
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype("float32"))

    return index


# ---------------- SETUP ----------------

import streamlit as st
from sentence_transformers import SentenceTransformer

# MUST BE FIRST STREAMLIT CALL
st.set_page_config(page_title="Document RAG Chatbot", page_icon="🤖", layout="wide")

# ---------------- MODEL LOAD ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()




# ---------------- STATE (FIXED SAFE VERSION) ----------------

if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {
        "Chat 1": {
            "messages": [],
            "chunks": [],
            "metadata": [],
            "index": None,
            "processed_files": None,
            "uploaded_files": []
        }
    }

if "current_chat" not in st.session_state:
    st.session_state.current_chat = "Chat 1"

if "pending_input" not in st.session_state:
    st.session_state.pending_input = None

# SAFE CHECK (prevents crash after delete)
if (
    not st.session_state.chat_sessions
    or st.session_state.current_chat not in st.session_state.chat_sessions
):
    st.session_state.current_chat = list(st.session_state.chat_sessions.keys())[0]

# ---------------- SIDEBAR ----------------
with st.sidebar:

    # -------- BRANDING --------
    st.markdown(
    """
    <h2 style='
        text-align:center;
        color:white;
        font-size:28px;
        margin-top:-35px;
        margin-bottom:6px;
    '>
        🤖 Document RAG Chatbot
    </h2>
    """,
    unsafe_allow_html=True
)

    # -------- NEW CHAT --------
    if st.button(
        "➕ New Chat",
        key="new_chat",
        use_container_width=True,
        type="primary"
    ):

        new_chat_name = f"Chat {len(st.session_state.chat_sessions) + 1}"

        st.session_state.chat_sessions[new_chat_name] = {
            "messages": [],
            "chunks": [],
            "metadata": [],
            "index": None,
            "processed_files": None,
            "uploaded_files": []
        }

        st.session_state.current_chat = new_chat_name
        st.session_state.pending_input = None

        st.rerun()

    # -------- RECENTS --------
    st.markdown("### 🕘 Recents")

    # -------- CHAT LIST --------
    for chat_name, chat_data in st.session_state.chat_sessions.items():

        if len(chat_data["messages"]) == 0:
            continue

        title = "Chat"

        for msg in chat_data["messages"]:
            if msg.get("role") == "user":
                title = msg["content"][:30]
                break

        is_active = chat_name == st.session_state.current_chat

        if st.button(
            f"💬 {title}",
            key=f"open_{chat_name}",
            use_container_width=True,
            type="secondary"
        ):
            st.session_state.current_chat = chat_name
            st.session_state.pending_input = None
            st.rerun()

#-----ui---------
st.markdown("""
<style>

/* Main Page */
.block-container{
    max-width:1200px;
    padding-top:2rem;
    padding-bottom:6rem;
}

/* Sidebar Background */
[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#081225,#0f172a);
}

/* Sidebar Headings */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p{
    color:white !important;
}

/* ALL SIDEBAR BUTTONS */
[data-testid="stSidebar"] button{
    border-radius:12px !important;
    height:50px !important;
    border:none !important;
    text-align:left !important;
    justify-content:flex-start !important;
    transition:all 0.2s ease !important;
}

/* ---------------- NEW CHAT ---------------- */

[data-testid="stSidebar"] button[kind="primary"]{
    background:linear-gradient(90deg,#5B6CFF,#7B4DFF) !important;
    color:white !important;
    font-weight:600 !important;
    border:none !important;
    box-shadow:0 4px 12px rgba(91,108,255,0.25) !important;
}

[data-testid="stSidebar"] button[kind="primary"]:hover{
    background:linear-gradient(90deg,#6676FF,#8560FF) !important;
    color:white !important;
    transform:translateY(-1px);
}
                       
/* ---------------- RECENTS ---------------- */

[data-testid="stSidebar"] button[kind="secondary"]{
    background:transparent !important;
    color:white !important;
    font-weight:400 !important;
    border:none !important;
    box-shadow:none !important;
    outline:none !important;
}

/* Hover */
[data-testid="stSidebar"] button[kind="secondary"]:hover{
    background:rgba(255,255,255,0.08) !important;
    color:white !important;
}

/* Click */
[data-testid="stSidebar"] button[kind="secondary"]:active{
    background:rgba(255,255,255,0.12) !important;
}

/* Focus */
[data-testid="stSidebar"] button[kind="secondary"]:focus,
[data-testid="stSidebar"] button[kind="secondary"]:focus-visible{
    background:rgba(255,255,255,0.08) !important;
    box-shadow:none !important;
    outline:none !important;
}

/* ---------------- CHAT MESSAGES ---------------- */

.chat-row{
    display:flex;
    margin:15px 0;
}

.user{
    justify-content:flex-end;
}

.assistant{
    justify-content:flex-start;
}

.user div{
    background:#f3edff;
    padding:14px 18px;
    border-radius:18px;
    max-width:70%;
    font-size:16px;
}

.msg{
    background:white;
    border:1px solid #e5e7eb;
    padding:18px;
    border-radius:18px;
    max-width:75%;
    font-size:16px;
    line-height:1.7;
    color:black;
    word-wrap:break-word;
    box-shadow:0 2px 6px rgba(0,0,0,0.04);
}

/* ---------------- TYPING ---------------- */

.typing{
    display:flex;
    align-items:center;
    gap:6px;
    padding:12px;
}

.typing span{
    width:10px;
    height:10px;
    border-radius:50%;
    background:#7c3aed;
    animation:bounce 1.2s infinite ease-in-out;
}

.typing span:nth-child(2){
    animation-delay:0.15s;
}

.typing span:nth-child(3){
    animation-delay:0.30s;
}

@keyframes bounce{
    0%,80%,100%{
        transform:translateY(0);
        opacity:0.5;
    }

    40%{
        transform:translateY(-8px);
        opacity:1;
    }
}

</style>
""", unsafe_allow_html=True)

# ------ upload files ------
import io
import streamlit as st

# Upload Section Title
st.markdown(
    "<h3 style='font-weight:700; margin-bottom:12px;'>Upload Documents</h3>",
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Upload PDF, TXT, DOCX files",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.current_chat}"
)

files_ready = False

# 🔥 ALWAYS GET CURRENT CHAT
c = st.session_state.chat_sessions[st.session_state.current_chat]
if c.get("uploaded_files"):
    st.markdown("📎 Uploaded Files:")

    for f in c["uploaded_files"]:
        st.write("•", f)


# ---- PROCESS NEW UPLOADS ----
if uploaded_files and len(uploaded_files) > 0:

    file_names = [f.name for f in uploaded_files]

    # 🔥 only reprocess if different files uploaded
    if c.get("processed_files") != file_names:

        status = st.empty()
        status.markdown("⏳ Files being processed...")

        # RESET OLD RAG DATA
        c["index"] = None
        c["chunks"] = []
        c["metadata"] = []

        file_bytes = []

        for f in uploaded_files:
            f.seek(0)
            file_bytes.append(io.BytesIO(f.read()))

        # 🔥 PROCESS FILES
        chunks, metadata = process_files(file_names, file_bytes)
        index = build_index(chunks)

        # STORE RAG DATA PER CHAT
        c["chunks"] = chunks
        c["metadata"] = metadata
        c["index"] = index

        # STORE FILE TRACKING (IMPORTANT FIX)
        c["processed_files"] = file_names
        c["uploaded_files"] = file_names

        # SAVE BACK TO SESSION STATE
        st.session_state.chat_sessions[st.session_state.current_chat] = c

        status.success("✅ Files uploaded successfully!")

# ---- READY CHECK ----
if c.get("index") is not None:
    files_ready = True


# ---------------- GET CURRENT CHAT (ONLY ONCE) ----------------
c = st.session_state.chat_sessions[st.session_state.current_chat]


# ---------------- SUMMARY BUTTON (ONLY AFTER SUCCESS) ----------------
if files_ready:

    if st.button("📄 Generate Summary"):

        # USE CURRENT CHAT CHUNKS
        full_text = "\n\n".join(c["chunks"])[:12000]

        summary_prompt = f"""
You are an expert document analyst.

Task: Generate a structured summary.

DOCUMENT:
{full_text}
"""

        with st.spinner("Generating summary..."):

            response = ollama.chat(
                model="llama3.2:3b",
                messages=[{"role": "user", "content": summary_prompt}],
                options={"temperature": 0.2, "num_predict": 1200}
            )

            summary = response["message"]["content"]

        # STORE INSIDE CURRENT CHAT
        c["messages"].append({
            "role": "assistant",
            "content": "📄 **Document Summary**\n\n" + summary
        })

        st.session_state.chat_sessions[st.session_state.current_chat] = c

        st.rerun()


# ---------------- CHAT HISTORY ----------------
for msg in c["messages"]:
    if isinstance(msg, dict):

        if msg.get("role") == "user":
            st.markdown(f"""
            <div class="chat-row user">
                <div>{msg.get('content', '')}</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="chat-row assistant">
                <div class="msg">{msg.get('content', '')}</div>
            </div>
            """, unsafe_allow_html=True)


# ---------------- CHAT INPUT ----------------
user_input = st.chat_input("Ask something from your documents...")

if user_input:

    c["messages"].append({
        "role": "user",
        "content": user_input
    })

    st.session_state.pending_input = user_input
    st.rerun()


# ---------------- PROCESS CHAT ----------------
if st.session_state.pending_input:

    query = st.session_state.pending_input

    # CHECK INDEX
    if c["index"] is None:
      st.warning(
        "No readable text found in the uploaded file. "
        "Please upload a text-based PDF, TXT, or DOCX document."
    )
      st.session_state.pending_input = None
      st.stop()

    # EMBEDDING
    q_emb = model.encode([query], normalize_embeddings=True)
    q_emb = np.array(q_emb).astype("float32")

    # RETRIEVAL
    distances, indices = c["index"].search(q_emb, k=8)

    retrieved_chunks = []

    for i, score in zip(indices[0], distances[0]):
        if i != -1 and i < len(c["chunks"]):
            if score >= 0.15:
                retrieved_chunks.append(c["chunks"][i])

    # FALLBACK
    if len(retrieved_chunks) == 0:
        retrieved_chunks = c["chunks"][:10]

    # CONTEXT
    context = "\n\n".join(retrieved_chunks[:5])

    # PROMPT (ONLY CHANGED THIS PART)
    prompt = f"""
You are a helpful document-based assistant.

RULES:
- Use ONLY the given context
- Do NOT invent information
- Do NOT add external knowledge
- Keep answers short, clear, and natural (like ChatGPT)
- Do NOT use bullet points unless explicitly asked
- Focus only on relevant information from the context
- If the answer is not in the context, say: "Not found in the document"

Context:
{context}

Question:
{query}

Answer in a natural, conversational sentence:
"""

    # TYPING ANIMATION
    typing_placeholder = st.empty()

    typing_placeholder.markdown("""
    <div class="chat-row assistant">
        <div class="typing">
            <span></span>
            <span></span>
            <span></span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    time.sleep(0.5)

    # LLM CALL
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"temperature": 0.2, "num_predict": 512}
    )

    placeholder = st.empty()
    answer = ""

    first_chunk = True

    # STREAM RESPONSE
    for chunk in response:

        if "message" in chunk:

            if first_chunk:
                typing_placeholder.empty()
                first_chunk = False

            answer += chunk["message"]["content"]

            placeholder.markdown(f"""
            <div class="chat-row assistant">
                <div class="msg">{answer}▌</div>
            </div>
            """, unsafe_allow_html=True)

    # FINAL RESPONSE
    placeholder.markdown(f"""
    <div class="chat-row assistant">
        <div class="msg">{answer}</div>
    </div>
    """,
    unsafe_allow_html=True
    )

    # SAVE RESPONSE
    c["messages"].append({
        "role": "assistant",
        "content": answer.strip()
    })

    st.session_state.chat_sessions[st.session_state.current_chat] = c

    st.session_state.pending_input = None

    st.rerun()