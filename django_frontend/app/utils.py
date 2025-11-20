from pdfminer.high_level import extract_text as pdf_extract_text
import docx
import os

def extract_text_from_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        try:
            return pdf_extract_text(path)
        except Exception:
            return ''
    elif ext in ('.docx', '.doc'):
        try:
            doc = docx.Document(path)
            return '\n'.join(p.text for p in doc.paragraphs)
        except Exception:
            return ''
    else:
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            return ''
