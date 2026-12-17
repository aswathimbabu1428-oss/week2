import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# The vector database is saved on your computer, beside rag_app.py.
DB_FOLDER = "faiss_db"

st.set_page_config(page_title="Multi-PDF RAG", page_icon="📚")
st.title("📚 Ask Questions Across Multiple PDFs")
st.write("Upload PDFs, build a local FAISS database, then ask questions.")

from dotenv import load_dotenv
load_dotenv()
apikey=os.getenv("OPENAI_API_KEY")

if not os.getenv("OPENAI_API_KEY"):
    st.error("Set the OPENAI_API_KEY environment variable before starting the app.")
    st.stop()


# OpenAI makes the embeddings and generates the final answers.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Store the database in memory while this browser session is active.
if "store" not in st.session_state:
    st.session_state.store = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

files = st.file_uploader(
    "Upload PDF files (select several together)",
    type="pdf",
    accept_multiple_files=True,
)

if st.button("Build / Replace Vector Database", disabled=not files):
    all_pages = []
    try:
        with st.spinner("Reading PDFs and creating embeddings..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                for number, uploaded_file in enumerate(files):
                    # Unique temporary path prevents same-name file collisions.
                    temp_path = Path(temp_dir) / f"upload_{number}.pdf"
                    temp_path.write_bytes(uploaded_file.getvalue())
                    pages = PyPDFLoader(str(temp_path)).load()
                    for page in pages:
                        # Keep the original filename in the metadata.
                        page.metadata["source"] = Path(uploaded_file.name).name
                    all_pages.extend(pages)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800, chunk_overlap=120
            )
            chunks = splitter.split_documents(all_pages)
            if not chunks:
                st.error("No readable text found in these PDFs.")
            else:
                # One FAISS database containing chunks from ALL PDFs.
                new_store = FAISS.from_documents(chunks, embeddings)
                new_store.save_local(DB_FOLDER)
                st.session_state.store = new_store
                st.session_state.chunk_count = len(chunks)
                st.success(f"Indexed {len(chunks)} chunks from {len(files)} PDFs.")
    except Exception as error:
        st.error(f"Could not build the database: {error}")

# A freshly started app can reuse the previously saved local database.
if st.session_state.store is None and Path(DB_FOLDER, "index.faiss").exists():
    if st.button("Load Saved FAISS Database"):
        try:
            # Only load a database YOU created and trust: index.pkl uses pickle.
            st.session_state.store = FAISS.load_local(
                DB_FOLDER,
                embeddings,
                allow_dangerous_deserialization=True,
            )
            st.session_state.chunk_count = st.session_state.store.index.ntotal
            st.success(f"Loaded {st.session_state.chunk_count} stored chunks.")
        except Exception as error:
            st.error(f"Could not load database: {error}")

if st.session_state.store is not None:
    st.info(f"Database ready: {st.session_state.chunk_count} indexed chunks")

question = st.text_input("Ask a question about your uploaded PDFs")
if st.button("Get Answer"):
    if st.session_state.store is None:
        st.warning("Build or load the vector database first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching local FAISS and asking OpenAI..."):
                # Search the LOCAL FAISS vector database.
                docs = st.session_state.store.similarity_search(question, k=8)
                context = "\n\n".join(
                    f"[Source: {d.metadata.get('source', 'Unknown')}, "
                    f"page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
                    for d in docs
                )
                prompt = (
                    "You answer questions using ONLY the PDF excerpts below. "
                    "If the excerpts do not contain the answer, say "
                    "'I could not find that in the uploaded PDFs.' "
                    "If excerpts disagree, explain both claims, identify "
                    "the conflicting documents, and do not silently choose one. "
                    "Keep the answer simple and factual.\n\n"
                    f"PDF excerpts:\n{context}\n\nQuestion: {question}"
                )
                result = llm.invoke(prompt)
            st.subheader("Answer")
            st.write(result.content)
            st.subheader("Retrieved Sources")
            shown = set()
            for doc in docs:
                name = doc.metadata.get("source", "Unknown")
                # PyPDFLoader uses zero-based page numbers.
                page = doc.metadata.get("page", 0) + 1
                if (name, page) not in shown:
                    st.caption(f"{name} - page {page}")
                    shown.add((name, page))
            st.caption("Sources above are retrieved matches, not proof every one was used in the answer.")
        except Exception as error:
            st.error(f"Could not answer question: {error}")
