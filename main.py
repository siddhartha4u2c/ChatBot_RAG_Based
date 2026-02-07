import streamlit as st
import os
import numpy as np
from openai import OpenAI
from PyPDF2 import PdfReader

# ------------------------
# CONFIG
# ------------------------

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

#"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")
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 3

# ------------------------
# LANGUAGE MAP
# ------------------------

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati"
}

# ------------------------
# SESSION STATE
# ------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------
# UTILS
# ------------------------

def extract_text(file):
    if file.type == "application/pdf":
        reader = PdfReader(file)
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    else:
        return file.read().decode("utf-8")

def chunk_text(text, chunk_size=500):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

def get_embedding(text):
    return np.array(
        client.embeddings.create(
            model=EMBED_MODEL,
            input=text
        ).data[0].embedding
    )

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def translate(text, target_lang):
    if target_lang == "en":
        return text

    prompt = f"Translate the following text to {LANGUAGES[target_lang]}:\n{text}"

    return client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a translation assistant."},
            {"role": "user", "content": prompt}
        ]
    ).choices[0].message.content

# ------------------------
# RAG FUNCTION WITH MEMORY
# ------------------------

def ask_rag(question, lang, chunks, embeddings, chat_history):
    # Translate question to English
    question_en = translate(question, "en") if lang != "en" else question

    # Retrieve relevant chunks
    q_emb = get_embedding(question_en)
    scores = [cosine_similarity(q_emb, emb) for emb in embeddings]
    top_indices = np.argsort(scores)[-TOP_K:]
    top_chunks = [chunks[i] for i in top_indices]

    context = "\n\n".join(top_chunks)

    system_prompt = f"""
You are a helpful assistant.
Use the context below to answer the question.
If the answer is not in the context, use general knowledge.

Context:
{context}
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(chat_history)
    messages.append({"role": "user", "content": question_en})

    answer_en = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages
    ).choices[0].message.content

    return translate(answer_en, lang)

# ------------------------
# STREAMLIT UI
# ------------------------

st.set_page_config(
    page_title="Multilingual RAG Demo",
    layout="wide"
)

st.title("📄🌍 Multilingual Document Assistant")

uploaded_file = st.file_uploader(
    "Upload a document (TXT or PDF)",
    type=["txt", "pdf"]
)

language_name = st.selectbox(
    "Answer Language",
    list(LANGUAGES.values())
)

language_code = [
    k for k, v in LANGUAGES.items()
    if v == language_name
][0]

if uploaded_file:
    with st.spinner("Processing document..."):
        text = extract_text(uploaded_file)
        chunks = chunk_text(text)
        embeddings = [get_embedding(chunk) for chunk in chunks]

    st.success("Document indexed successfully!")

    # Show conversation
    st.markdown("### 💬 Conversation")
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['content']}")
        else:
            st.markdown(f"**Assistant:** {msg['content']}")

    question = st.text_input("Ask a question:")

    col1, col2 = st.columns([1, 1])

    with col1:
        ask_clicked = st.button("Ask")

    with col2:
        clear_clicked = st.button("Clear Chat")

    if clear_clicked:
        st.session_state.messages = []
        st.rerun()

    if ask_clicked and question.strip():
        with st.spinner("Thinking..."):
            answer = ask_rag(
                question,
                language_code,
                chunks,
                embeddings,
                st.session_state.messages
            )

        # Save conversation
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        st.rerun()

elif not uploaded_file:
    st.info("Upload a document to begin.")