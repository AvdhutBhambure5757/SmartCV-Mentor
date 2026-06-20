import streamlit as st
from pypdf import PdfReader
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import chromadb
import os


st.set_page_config(page_title="AI Career Mentor", page_icon="🤖", layout="wide")

API_KEY = os.environ.get("GEMINI_API_KEY", "")

if not API_KEY:
    st.error("⚠️ GEMINI_API_KEY not found. Please set it as an environment variable and restart the app.")
    st.stop()

genai.configure(api_key=API_KEY)


@st.cache_resource
def load_gemini_model():
    return genai.GenerativeModel("gemini-2.5-flash")


@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_chroma_client():
    return chromadb.Client()


model = load_gemini_model()
embed_model = load_embed_model()
client = load_chroma_client()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None
if "ats_result" not in st.session_state:
    st.session_state.ats_result = None


def split_text(text):
    return [line.strip() for line in text.split("\n") if line.strip()]


@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes):
    import io
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def build_resume_index(resume_text, file_id):
    try:
        client.delete_collection(name="resume_chunks")
    except Exception:
        pass

    collection = client.get_or_create_collection(name="resume_chunks")

    chunks = split_text(resume_text)
    if not chunks:
        return collection

    vectors = embed_model.encode(chunks).tolist()
    collection.add(
        documents=chunks,
        embeddings=vectors,
        ids=[str(i) for i in range(len(chunks))]
    )
    return collection


def search_resume(collection, query, n_results=3):
    query_vector = embed_model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vector], n_results=n_results)
    return results["documents"][0]


with st.sidebar:
    st.title("🤖 AI Career Mentor")
    st.caption("Upload your resume and get instant AI-powered feedback.")
    st.divider()

    uploaded_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])

    st.divider()
    if st.button("🔄 Reset App", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.resume_text = ""
        st.session_state.processed_file = None
        st.session_state.ats_result = None
        try:
            client.delete_collection(name="resume_chunks")
        except Exception:
            pass
        st.rerun()

    st.divider()
    st.caption("Built with Streamlit + Gemini + ChromaDB")


if uploaded_file is None:
    st.title("Welcome to AI Career Mentor 👋")
    st.info("⬅️ Upload your resume PDF from the sidebar to get started.")
    st.markdown("""
    **What this tool does:**
    - 📊 Scores your resume like an ATS (Applicant Tracking System)
    - 💡 Highlights strengths, weaknesses, and missing skills
    - 💬 Answers questions about your resume using AI
    """)
    st.stop()


file_bytes = uploaded_file.getvalue()
file_signature = (uploaded_file.name, len(file_bytes))

if st.session_state.processed_file != file_signature:
    with st.spinner("📖 Reading and indexing your resume..."):
        resume_text = extract_pdf_text(file_bytes)
        st.session_state.resume_text = resume_text
        build_resume_index(resume_text, file_signature)
        st.session_state.processed_file = file_signature
        st.session_state.chat_history = []
        st.session_state.ats_result = None
    st.toast("Resume loaded successfully!", icon="✅")

resume_text = st.session_state.resume_text
collection = client.get_or_create_collection(name="resume_chunks")


tab1, tab2, tab3 = st.tabs(["📊 ATS Analysis", "💬 Ask About Resume", "📄 Resume Text"])

with tab1:
    st.subheader("ATS Resume Analysis")

    if st.button("Analyze Resume", type="primary"):
        prompt = f"""
        You are an ATS (Applicant Tracking System) expert.
        Analyze this resume and give a structured response with these exact headings:

        ### ATS Score (out of 100)
        ### Strengths
        ### Weaknesses
        ### Missing Skills
        ### Suggestions

        Resume:
        {resume_text}
        """
        with st.spinner("Analyzing resume..."):
            response = model.generate_content(prompt)
            st.session_state.ats_result = response.text

    if st.session_state.ats_result:
        st.markdown(st.session_state.ats_result)
    else:
        st.caption("Click 'Analyze Resume' to get your ATS score and feedback.")

with tab2:
    st.subheader("Ask Questions About Your Resume")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_question = st.chat_input("Ask something about your resume...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        relevant_chunks = search_resume(collection, user_question)
        context = "\n".join(relevant_chunks)

        prompt = f"""
        You are an AI Career Mentor.
        Use ONLY this resume information to answer. If the answer isn't in the resume, say so.

        Resume context:
        {context}

        Question:
        {user_question}

        Give a clear, concise, and helpful answer.
        """

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = model.generate_content(prompt)
                st.markdown(response.text)

        st.session_state.chat_history.append({"role": "assistant", "content": response.text})

with tab3:
    st.subheader("Extracted Resume Text")
    st.text_area("Raw text", resume_text, height=400)