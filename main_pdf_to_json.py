import fitz
import json
import os
import traceback
from datetime import datetime


def pdf_to_json(pdf_path: str, output_path: str):

    try:

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"{pdf_path} not found.")

        document = fitz.open(pdf_path)

        pages = []
        full_text = []

        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text").strip()

            pages.append({
                "page_number": page_number,
                "text": text
            })

            full_text.append(text)

        data = {
            "metadata": {
                "file_name": os.path.basename(pdf_path),
                "pages": len(document),
                "created_at": datetime.now().isoformat()
            },

            "resume_text": "\n\n".join(full_text),

            "pages": pages
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False
            )

        print(f"Saved JSON to {output_path}")

    except Exception:

        print(traceback.format_exc())


if __name__ == "__main__":
    pdf_to_json(
        pdf_path="resumes/Nikhil-Singh-Resume.pdf",
        output_path="output/resume.json"
    )