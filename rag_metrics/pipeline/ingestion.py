from typing import List, Dict
from pypdf import PdfReader
import re  # <-- add this

def load_pdf(file_path: str) -> List[Dict]:
    """
    Load a PDF and return a list of dictionaries:
    {
        "text": page_text,
        "metadata": {
            "source": filename,
            "page": page_number
        }
    }
    """
    reader = PdfReader(file_path)
    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()

        if text:
            # Clean PDF artifacts: remove spaces between letters
            cleaned_text = re.sub(r'\s([a-zA-Z])\s', r'\1', text.strip())

            documents.append(
                {
                    "text": cleaned_text,
                    "metadata": {
                        "source": file_path.split("/")[-1],
                        "page": i + 1
                    }
                }
            )

    return documents

