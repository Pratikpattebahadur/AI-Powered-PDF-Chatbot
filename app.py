
import os
import tempfile
import time
import hashlib

import streamlit as st
from dotenv import load_dotenv
from google import genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Document Q&A Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI-Powered PDF Question Answering Chatbot")
st.caption("Upload a PDF and ask questions about its content.")


# ==========================================
# 2. GEMINI API CONFIGURATION
# ==========================================

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("GOOGLE_API_KEY is missing. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

GEMINI_MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 3. LOAD EMBEDDINGS
# ==========================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"local_files_only": True},
        encode_kwargs={"normalize_embeddings": True}
    )


# ==========================================
# 4. SESSION STATE
# ==========================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "file_id" not in st.session_state:
    st.session_state.file_id = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==========================================
# 5. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_file_id = hashlib.sha256(pdf_bytes).hexdigest()

    if current_file_id != st.session_state.file_id:

        with st.spinner("Processing your PDF..."):

            temp_path = None

            try:

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                # Extract PDF text
                loader = PyPDFLoader(temp_path)

                documents = loader.load()

                # Split text into smaller chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=800,
                    chunk_overlap=100
                )

                chunks = splitter.split_documents(documents)

                if not chunks:

                    st.error("No readable text found in this PDF.")

                else:

                    # Load cached embedding model
                    embeddings = load_embeddings()

                    # Create vector database
                    vectorstore = InMemoryVectorStore.from_documents(
                        documents=chunks,
                        embedding=embeddings
                    )

                    # Save database in session
                    st.session_state.vectorstore = vectorstore

                    st.session_state.file_id = current_file_id

                    st.session_state.chat_history = []

                    st.success(
                        f"PDF processed successfully! "
                        f"Created {len(chunks)} text chunks."
                    )

            except Exception as e:

                st.error(f"PDF processing error: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# ==========================================
# 6. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 7. USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask a question about your PDF..."
)

if question:

    if st.session_state.vectorstore is None:

        st.warning("Please upload a PDF first.")

        st.stop()

    # Display user question
    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # ======================================
    # 8. GENERATE AI ANSWER
    # ======================================

    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        try:

            # --------------------------------
            # Retrieve relevant PDF chunks
            # --------------------------------

            start_retrieval = time.time()

            retrieved_docs = (
                st.session_state.vectorstore.similarity_search(
                    question,
                    k=3
                )
            )

            retrieval_time = time.time() - start_retrieval

            # Prepare context
            context = "\n\n".join(
                f"[Page {doc.metadata.get('page', 0) + 1}]\n"
                f"{doc.page_content}"
                for doc in retrieved_docs
            )

            # --------------------------------
            # Prepare Gemini prompt
            # --------------------------------

            prompt = f"""
You are a helpful PDF Question Answering Chatbot.

Answer the user's question using ONLY the information
provided in the PDF context.

If the answer is not available, say:
"I couldn't find the answer in the uploaded PDF."

Give clear, simple and accurate answers.

Avoid unnecessary explanations.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

            # --------------------------------
            # Gemini API
            # --------------------------------

            start_generation = time.time()

            with st.spinner("Gemini is generating your answer..."):

                interaction = client.interactions.create(
                    model=GEMINI_MODEL,
                    input=prompt
                )

                answer = interaction.output_text

            generation_time = time.time() - start_generation

            if not answer:

                answer = "Gemini returned an empty response."

            # Display answer
            response_placeholder.markdown(answer)

            # --------------------------------
            # 9. SAVE ANSWER
            # --------------------------------

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            # --------------------------------
            # 10. PERFORMANCE DETAILS
            # --------------------------------

            total_time = retrieval_time + generation_time

            with st.expander("⏱️ Performance Details"):

                st.write(
                    f"Document retrieval: {retrieval_time:.2f} seconds"
                )

                st.write(
                    f"Gemini response: {generation_time:.2f} seconds"
                )

                st.write(
                    f"Total time: {total_time:.2f} seconds"
                )

        except Exception as e:

            response_placeholder.error(
                f"Gemini API Error: {e}"
            )
