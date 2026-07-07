"""
Extracts raw text from uploaded resume files (PDF, DOCX, TXT).
Streamlit gives us file-like objects, so these functions accept
an already-opened file/buffer, not a path.
"""

import io
import pdfplumber
import docx
import pandas as pd


def parse_pdf(file_obj) -> str:
    text_parts = []
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def parse_docx(file_obj) -> str:
    document = docx.Document(file_obj)
    return "\n".join(p.text for p in document.paragraphs)


def parse_txt(file_obj) -> str:
    raw = file_obj.read()
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="ignore")
    return raw


def parse_csv(file_obj) -> str:
    """
    Parses a CSV file containing resume data.
    Expected columns: ID, Resume_str, Resume_html, Category
    Returns the Resume_str content.
    """
    df = pd.read_csv(file_obj)
    if "Resume_str" in df.columns:
        return "\n\n---\n\n".join(df["Resume_str"].astype(str))
    else:
        raise ValueError("CSV must contain 'Resume_str' column")


def parse_resume_file(uploaded_file) -> str:
    """
    Dispatches to the right parser based on file extension.
    `uploaded_file` is a Streamlit UploadedFile object (file-like + .name).
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return parse_pdf(uploaded_file)
    elif filename.endswith(".docx"):
        return parse_docx(uploaded_file)
    elif filename.endswith(".txt"):
        return parse_txt(uploaded_file)
    elif filename.endswith(".csv"):
        return parse_csv(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {filename}")
