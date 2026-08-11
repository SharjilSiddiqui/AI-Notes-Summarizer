import nltk

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

import streamlit as st
from PyPDF2 import PdfReader
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

# Function to extract text from PDF
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# Function to summarize text using Sumy (LSA)
def summarize_text(text, num_sentences=5):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LsaSummarizer()
    summary = summarizer(parser.document, num_sentences)
    return " ".join(str(sentence) for sentence in summary)

# Streamlit App
st.set_page_config(page_title="AI Notes Summarizer", layout="wide")
st.title("📄 AI-Powered Notes Summarizer")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    with st.spinner("Extracting text..."):
        raw_text = extract_text_from_pdf(uploaded_file)
        st.success("Text extracted successfully!")

    st.subheader("📜 Extracted Text")
    st.write(raw_text[:1000] + "...")  # show first 1000 characters

    if st.button("Summarize"):
        with st.spinner("Summarizing..."):
            summary = summarize_text(raw_text, num_sentences=5)
            st.subheader("📌 Summary")
            st.write(summary)
