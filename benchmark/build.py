"""
Build the benchmark PDFs into benchmark/pdfs/ (git-ignored).

    python benchmark/build.py

For each document in manifest.json it downloads the original, checks its
SHA-256 (so everyone tests on the identical file), and keeps only the listed
pages. The two career documents are written for this benchmark and turned
into PDFs from benchmark/synthetic/*.txt.
"""

import hashlib
import json
import sys
import tempfile
import textwrap
import urllib.request
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
OUT = HERE / "pdfs"


def parse_pages(spec: str, total: int) -> list[int]:
    """'all' or '5-7,16' -> zero-based page numbers."""
    if spec == "all":
        return list(range(total))
    pages: list[int] = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        pages.extend(range(int(first) - 1, int(last or first)))
    return pages


def download(url: str, sha256: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (benchmark builder)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ValueError(f"{url} changed: expected SHA-256 {sha256[:12]}…, got {actual[:12]}…")
    return data


def text_to_pdf(text: str) -> bytes:
    """A plain PDF from text: '# ' lines become bold headings, long lines wrap."""
    lines: list[tuple[str, str]] = []  # (font, text)
    for raw in text.splitlines():
        if raw.startswith("# "):
            lines += [("F1", ""), ("F2", raw[2:])]
        else:
            lines += [("F1", part) for part in (textwrap.wrap(raw, 92) or [""])]
    per_page = 50
    pages = [lines[i:i + per_page] for i in range(0, len(lines), per_page)]

    def escape(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    page_ids = []
    for page in pages:
        stream = "BT 14 TL 60 740 Td " + " ".join(
            f"/{font} {11 if font == 'F2' else 10} Tf ({escape(line)}) Tj T*" for font, line in page
        ) + " ET"
        body = stream.encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body))
        content_id = len(objects)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        page_ids.append(len(objects))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in page_ids)}] /Count {len(page_ids)} >>".encode()

    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return pdf


def build() -> None:
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for doc in manifest["documents"]:
        target = OUT / doc["file"]
        if target.exists():
            print(f"  have   {doc['file']}")
            continue
        if "source_text" in doc:
            target.write_bytes(text_to_pdf((HERE / doc["source_text"]).read_text(encoding="utf-8")))
        else:
            data = download(doc["url"], doc["sha256"])
            with tempfile.TemporaryDirectory() as tmp:
                original = Path(tmp) / "original.pdf"
                original.write_bytes(data)
                reader = PdfReader(original)
                writer = PdfWriter()
                for number in parse_pages(doc["pages"], len(reader.pages)):
                    writer.add_page(reader.pages[number])
                with target.open("wb") as handle:
                    writer.write(handle)
        print(f"  built  {doc['file']} ({len(PdfReader(target).pages)} pages)")


if __name__ == "__main__":
    try:
        build()
    except ValueError as error:
        sys.exit(f"Stopped: {error}")
