"""document_tools.py - read and save student uploads (PDF, DOCX, TXT, MD).

Plain functions only. No Streamlit and no LangChain in this file, so it is easy to test.
"""

import os
import re
import shutil
from datetime import datetime
from io import BytesIO

RAG_FOLDER = "rag_files"
OTHER_FOLDER = os.path.join(RAG_FOLDER, "uploads")        # transcripts, cover letters, etc.
BACKUP_FOLDER = os.path.join(RAG_FOLDER, "backup")
RESUME_PATH = os.path.join(RAG_FOLDER, "student_resume.txt")  # the file skill_gap reads

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
DOC_TYPES = ("resume", "job_description", "other")
MAX_FILE_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_TEXT_CHARS = 200_000            # keeps one huge file from flooding the index


def clean_text(text):
    """Remove empty lines and extra spaces."""
    text = text.replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_pdf(data):
    from pypdf import PdfReader  # imported here so the app still starts without pypdf

    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            pass
        if reader.is_encrypted:
            raise ValueError("That PDF is password protected. Please remove the password and upload it again.")

    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_docx(data):
    import docx  # python-docx

    document = docx.Document(BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            parts.append(" | ".join(c for c in cells if c))
    return "\n".join(parts)


def extract_text(file_name, data):
    """Return clean text from an uploaded file. Raises ValueError with a student-friendly message."""
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"I can read {', '.join(ALLOWED_EXTENSIONS)} files. '{file_name}' is not one of those.")
    if len(data) == 0:
        raise ValueError(f"'{file_name}' is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"'{file_name}' is bigger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")

    try:
        if ext == ".pdf":
            text = extract_pdf(data)
        elif ext == ".docx":
            text = extract_docx(data)
        else:
            text = data.decode("utf-8", errors="replace")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"I could not open '{file_name}' ({type(e).__name__}). Is the file damaged?")

    text = clean_text(text)
    if len(text) < 50:
        raise ValueError(
            f"I could not find readable text in '{file_name}'. "
            "If it is a scanned PDF or a photo, export it as a text-based PDF or upload a DOCX instead."
        )
    return text[:MAX_TEXT_CHARS]


def name_looks_like_job(file_name):
    """True if the file name suggests a job posting (used to warn about a wrong upload type)."""
    return re.search(r"job|posting|desc|(?<![a-z])jd(?![a-z])|position|opening|hiring|internship", file_name.lower()) is not None


def name_looks_like_resume(file_name):
    """True if the file name suggests a resume or CV."""
    return re.search(r"resume|résumé|(?<![a-z])cv(?![a-z])|curriculum", file_name.lower()) is not None


def safe_name(file_name):
    """Turn a file name into a short, safe name: letters, numbers and underscores only."""
    stem = os.path.splitext(os.path.basename(file_name))[0].lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:50]
    return stem or "document"


def free_name(folder, stem):
    """Pick a name that does not overwrite an existing .txt file."""
    name = stem
    n = 2
    while os.path.exists(os.path.join(folder, name + ".txt")):
        name = f"{stem}_{n}"
        n += 1
    return name


def save_document(file_name, data, doc_type):
    """Extract the text and save it where the agent's tools and the index expect it.

    doc_type: "resume", "job_description" or "other".
    Returns {"saved_path", "doc_name", "doc_type", "replaced", "characters"}.
    """
    if doc_type not in DOC_TYPES:
        raise ValueError(f"doc_type must be one of {DOC_TYPES}")

    text = extract_text(file_name, data)
    header = f"Uploaded {doc_type.replace('_', ' ')}: {os.path.basename(file_name)}\n\n"

    replaced = False
    if doc_type == "resume":
        os.makedirs(RAG_FOLDER, exist_ok=True)
        if os.path.exists(RESUME_PATH):
            replaced = True
            # back up the current resume every time, so a wrong upload can be undone
            os.makedirs(BACKUP_FOLDER, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy(RESUME_PATH, os.path.join(BACKUP_FOLDER, f"student_resume_{stamp}.txt"))
        path = RESUME_PATH
        name = "student_resume"
    elif doc_type == "job_description":
        # top level of rag_files so list_job_descriptions and skill_gap can find it
        os.makedirs(RAG_FOLDER, exist_ok=True)
        name = free_name(RAG_FOLDER, safe_name(file_name))
        path = os.path.join(RAG_FOLDER, name + ".txt")
    else:
        os.makedirs(OTHER_FOLDER, exist_ok=True)
        name = free_name(OTHER_FOLDER, safe_name(file_name))
        path = os.path.join(OTHER_FOLDER, name + ".txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + text)

    return {"saved_path": path, "doc_name": name, "doc_type": doc_type,
            "replaced": replaced, "characters": len(text)}


def list_other_documents():
    """Names of uploaded documents that are not the resume or a job description."""
    if not os.path.isdir(OTHER_FOLDER):
        return []
    return [f[:-4] for f in sorted(os.listdir(OTHER_FOLDER)) if f.endswith(".txt")]


def read_saved_document(doc_name, max_chars=8000):
    """Return the text of a saved document. doc_name is 'student_resume', a job name, or an 'other' name."""
    stem = os.path.basename(doc_name.strip())  # basename blocks paths like ../../secret
    candidates = [os.path.join(RAG_FOLDER, stem + ".txt"), os.path.join(OTHER_FOLDER, stem + ".txt")]
    for path in candidates:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return f.read()[:max_chars]
    return None
