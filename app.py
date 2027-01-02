import hashlib
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
LLM_MODEL = "openai/gpt-oss-120b"
BATCH_SIZE = 64          # chunks embedded per step (drives the progress bar)
HISTORY_MESSAGES = 6     # how many earlier messages are sent to the LLM

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.
The earlier conversation is there only to help you understand the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
""",
        ),
        MessagesPlaceholder("history"),
        (
            "human",
            """Context:
{context}

Question:
{question}
""",
        ),
    ]
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource
def load_llm():
    return ChatGroq(model=LLM_MODEL)


def index_book(file_bytes):
    """Load, split, embed and store one PDF. Each book gets its own collection."""
    book_id = hashlib.sha256(file_bytes).hexdigest()[:32]

    # PyPDFLoader needs a path, so write the upload to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name
    try:
        docs = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("No text found. This looks like a scanned PDF, which needs OCR first.")

    vectorstore = Chroma(
        collection_name=f"book_{book_id}",
        embedding_function=load_embeddings(),
        persist_directory=PERSIST_DIR,
    )

    # Skip embedding if this exact book is already fully stored
    if len(vectorstore.get(include=[])["ids"]) != len(chunks):
        progress = st.progress(0.0, text="Creating embeddings...")
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            # Fixed ids mean a retry overwrites chunks instead of duplicating them
            vectorstore.add_documents(
                batch, ids=[str(i) for i in range(start, start + len(batch))]
            )
            done = start + len(batch)
            progress.progress(done / len(chunks), text=f"Embedded {done}/{len(chunks)} chunks")
        progress.empty()

    return {"id": book_id, "store": vectorstore, "pages": len(docs), "chunks": len(chunks)}


def show_sources(sources):
    with st.expander("Sources from the book"):
        for page, text in sources:
            st.markdown(f"**PDF page {page}**")
            st.text(text[:500] + ("..." if len(text) > 500 else ""))


# ---------------- Page ----------------
st.set_page_config(page_title="Book Chat", page_icon="📚")
st.title("📚 Chat with your book")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

st.session_state.setdefault("book", None)
st.session_state.setdefault("messages", [])

# ---------------- Sidebar: upload ----------------
with st.sidebar:
    st.header("Your book")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")

    if st.button("Process book", type="primary", disabled=uploaded is None):
        try:
            with st.spinner("Reading the book..."):
                book = index_book(uploaded.getvalue())
        except Exception as e:
            st.error(f"Could not process this PDF: {e}")
        else:
            previous = st.session_state.book
            if previous is None or previous["id"] != book["id"]:
                st.session_state.messages = []  # new book, new chat
            book["name"] = uploaded.name
            st.session_state.book = book

    book = st.session_state.book
    if book:
        st.success(f"Ready: {book['name']}")
        st.caption(f"{book['pages']} pages · {book['chunks']} chunks")
        if st.button("Clear chat"):
            st.session_state.messages = []

# ---------------- Chat ----------------
if not st.session_state.book:
    st.info("Upload a PDF in the sidebar and click **Process book** to start.")
    st.stop()

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)
        if msg.additional_kwargs.get("sources"):
            show_sources(msg.additional_kwargs["sources"])

query = st.chat_input("Ask a question about the book")

if query:
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            retriever = st.session_state.book["store"].as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
            )
            with st.spinner("Searching the book..."):
                docs = retriever.invoke(query)

            final_prompt = PROMPT.invoke(
                {
                    "context": "\n\n".join(doc.page_content for doc in docs),
                    "question": query,
                    # send only role and text, not the saved sources
                    "history": [
                        type(m)(content=m.content)
                        for m in st.session_state.messages[-HISTORY_MESSAGES:]
                    ],
                }
            )
            answer = st.write_stream(load_llm().stream(final_prompt))
        except Exception as e:
            st.error(f"Something went wrong: {e}")
        else:
            sources = [(d.metadata.get("page", 0) + 1, d.page_content) for d in docs]
            show_sources(sources)
            st.session_state.messages += [
                HumanMessage(content=query),
                AIMessage(content=answer, additional_kwargs={"sources": sources}),
            ]