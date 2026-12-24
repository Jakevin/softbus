"""Contextualized atomic clause splitter supporting .md, .txt, and .pdf."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class Clause:
    clause_id: str
    source: str
    heading_path: str
    raw_text: str
    ctx_text: str


_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+(.*)")
_MD_HEAD_RE = re.compile(r"^(#{1,6})\s+(.*)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def chunk_document(text: str, source: str = "document", min_chars: int = 18, max_chars: int = 420) -> List[Clause]:
    """Split Markdown or plain text into contextualized atomic clauses."""
    clauses: List[Clause] = []
    heading_stack: List[Tuple[int, str]] = []  # type: ignore[name-defined]
    prev_para = ""
    counter = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        hm = _MD_HEAD_RE.match(line)
        if hm:
            lvl = len(hm.group(1))
            title = _clean(hm.group(2))
            heading_stack = [(l, t) for l, t in heading_stack if l < lvl]
            heading_stack.append((lvl, title))
            prev_para = ""
            continue
        bm = _BULLET_RE.match(line)
        body = _clean(bm.group(1) if bm else line)
        if len(body) < min_chars:
            continue

        # Split long prose paragraphs into atomic sentences
        pieces = [body] if len(body) <= max_chars else [_clean(p) for p in _SENT_SPLIT_RE.split(body) if len(_clean(p)) >= min_chars]
        if not pieces:
            pieces = [body[:max_chars]]

        hpath = " > ".join(t for _, t in heading_stack) if heading_stack else source
        for pc in pieces:
            counter += 1
            prefix = f"[{source} > {hpath}]" if hpath != source else f"[{source}]"
            ctx = f"{prefix} {prev_para} — {pc}" if prev_para else f"{prefix} {pc}"
            clauses.append(
                Clause(
                    clause_id=f"{source}-c{counter}",
                    source=source,
                    heading_path=hpath,
                    raw_text=pc,
                    ctx_text=ctx,
                )
            )
        if not bm and len(body) >= 24:
            prev_para = body[:220]
    return clauses


def chunk_file(path: str | Path, min_chars: int = 18, max_chars: int = 420) -> List[Clause]:
    """Read a .md, .txt, or .pdf file and split it into contextualized atomic clauses."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        pages = []
        for idx, page in enumerate(reader.pages, 1):
            t = page.extract_text() or ""
            if t.strip():
                pages.append(f"## Page {idx}\n{t}")
        text = "\n\n".join(pages)
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
    return chunk_document(text, source=p.stem, min_chars=min_chars, max_chars=max_chars)
