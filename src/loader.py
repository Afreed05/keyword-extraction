# src/loader.py
# Ye file document ko padhti hai: .txt, .pdf ya pasted text, sab se plain text nikalti hai.

import pymupdf  # PDF padhne ke liye (PyMuPDF). Naye version me "import pymupdf" sahi hai, "fitz" purana naam hai.


def read_txt(file_bytes: bytes) -> str:
    """TXT file ke bytes ko text me badalta hai."""
    # errors="ignore" -> agar koi kharab character ho to crash nahi hoga, bas skip hoga
    return file_bytes.decode("utf-8", errors="ignore")


def read_pdf(file_bytes: bytes) -> str:
    """PDF ke saare pages ka text jod ke ek string banata hai."""
    # stream=file_bytes -> PDF ko disk par save kiye bina seedha memory se kholte hain
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages_text = [page.get_text() for page in doc]  # har page ka text
    doc.close()
    return "\n".join(pages_text)


def load_document(uploaded_file=None, pasted_text: str = ""):
    """
    Input: Streamlit ki uploaded file (ya None) aur pasted text.
    Output: (text, source_name)
    Priority: pehle uploaded file, agar wo nahi hai to pasted text.
    """
    if uploaded_file is not None:
        name = uploaded_file.name
        data = uploaded_file.getvalue()  # file ke raw bytes
        if name.lower().endswith(".pdf"):
            return read_pdf(data), name
        return read_txt(data), name

    if pasted_text and pasted_text.strip():
        return pasted_text, "Pasted text"

    return "", ""