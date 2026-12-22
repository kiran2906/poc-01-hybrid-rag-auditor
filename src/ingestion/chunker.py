from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pypdf import PdfReader


@dataclass(frozen=True) 
class StructuralChunk:
    doc_id: str
    clause_ref: str
    content: str
    chunk_indx: int


# Matches patterns like:
#   "Section 4.2 — Termination", "SECTION 12.1: Indemnification",
#   "Article III - Rent", "## 2.1 Payment Terms"
_HEADER_RE = re.compile(
    r"^(?:#{1,4}\s+)?((?:Section|Article)\s+[0-9IVXivx]+(?:\.[0-9]+)*[^\n]{0,80})$",
    re.MULTILINE | re.IGNORECASE,
)


def extract_text_from_pdf(pdf_bytes: str) -> str:
    """Extract raw text from uploaded PDF using pypdf"""
    reader = PDFReader(io.BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def chunk_document(
    doc_id: str, text: str, max_chars: int = 1800, overlap_chars: int = 150
) -> list[StructuralChunk]:
    """Split Text along legal/policy section header boundaries, preserving clause_ref
    Falls back to bounded sliding slices only if single clause exceeds max_chars
    """
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    matches = list(_HEADER_RE.finditer(normalized))
    sections : list[tuple[str, str]] = []

    if not matches:
        sections.append(("General", normalized))

    else:
        # Capture any preamble before the first detected header
        if matches[0].start() > 0:
            preamble = normalized[: matches[0].start].strip()
            if preamble:
                sections.append(("Preable", preamble))

        for i, match in enumerate(matches):
            clause_ref = " ".join(match.group(1).strip().split())
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(normalized)
            body = normalized[start:end].strip()
            if body:
                sections.append((clause_ref, f"{clause_ref}\n{body}"))

    chunks: list[StructuralChunk] = []
    indx = 0
    for clause_ref, body in sections:
        if len(body) <= max_chars:
            chunks.append(
                StructuralChunk(
                    doc_id=doc_id, clause_ref=clause_ref, content=body, chunk_indx=indx
                )
            )
            indx += 1
        else:
            step = max(max_chars - overlap_chars, 1)
            for pos in range(0, len(body), step):
                part = body[pos : pos + max_chars].strip()
                if part:
                    chunks.append(
                        StructuralChunk(
                            doc_id=doc_id,
                            clause_ref=clause_ref,
                            content=part,
                            chunk_indx=indx,
                        )
                    )
                    indx += 1
                if pos + max_chars >= len(body):
                    break

    return chunks
