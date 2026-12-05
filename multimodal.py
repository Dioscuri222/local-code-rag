import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scanner import CodeChunk

MAX_BINARY_FILE_BYTES = 25 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ZIP_RATIO = 100.0
MAX_ZIP_ENTRIES = 2000
MAX_IMAGE_PIXELS = 25_000_000

_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def validate_binary_file(path: Path, max_bytes: int = MAX_BINARY_FILE_BYTES) -> None:
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"File exceeds size limit ({size} > {max_bytes} bytes): {path.name}")


def validate_zip_archive(
    path: Path,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_ZIP_RATIO,
    max_entries: int = MAX_ZIP_ENTRIES,
) -> None:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise ValueError(f"Archive has too many entries ({len(infos)} > {max_entries})")
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ".." in name.split("/"):
                    raise ValueError(f"Archive contains unsafe path entry: {info.filename}")
                total_uncompressed += max(0, info.file_size)
                total_compressed += max(0, info.compress_size)
                if total_uncompressed > max_uncompressed_bytes:
                    raise ValueError(
                        f"Archive uncompressed size exceeds limit ({total_uncompressed} > {max_uncompressed_bytes})"
                    )
            if total_compressed > 0 and (total_uncompressed / total_compressed) > max_ratio:
                raise ValueError(
                    f"Archive compression ratio exceeds limit ({total_uncompressed / total_compressed:.1f}x > {max_ratio}x)"
                )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid zip/Office archive: {path.name}") from exc


def resolve_safe_repo_path(repo_root: Path, doc_path: Path, ref_path: str) -> Optional[Path]:
    raw = ref_path.strip().strip("<>")
    if not raw or _URL_SCHEME_RE.match(raw):
        return None
    raw = raw.split("#", 1)[0].split("?", 1)[0]
    if not raw or Path(raw).is_absolute():
        return None
    try:
        root_resolved = repo_root.resolve()
        candidate = (doc_path.parent / raw).resolve()
        if not candidate.is_relative_to(root_resolved):
            return None
        if not candidate.is_file():
            return None
        return candidate
    except OSError:
        return None


def open_safe_image(path: Path, max_pixels: int = MAX_IMAGE_PIXELS):
    from PIL import Image

    validate_binary_file(path)
    Image.MAX_IMAGE_PIXELS = max_pixels
    img = Image.open(path)
    w, h = img.size
    if w * h > max_pixels:
        img.close()
        raise ValueError(f"Image exceeds pixel limit ({w}x{h} > {max_pixels})")
    return img


def extract_markdown_multimodal_chunks(
    content: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    repo_root: Path,
    max_chars: int = 3200,
) -> Tuple[List[CodeChunk], List[Dict[str, Any]]]:
    """Extract Markdown tables, block LaTeX equations, and safe local image refs."""
    lines = content.splitlines()
    chunks: List[CodeChunk] = []
    image_refs: List[Dict[str, Any]] = []
    doc_path = Path(abs_path)

    table_idx = 0
    eq_idx = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        # Block LaTeX equation: $$...$$ (single-line or multi-line)
        stripped = line.strip()
        if stripped.startswith("$$"):
            start = i
            if len(stripped) > 2 and stripped.endswith("$$"):
                end = i
                i += 1
            else:
                j = i + 1
                while j < n and not lines[j].strip().endswith("$$"):
                    j += 1
                end = j if j < n else n - 1
                i = end + 1
            eq_text = "\n".join(lines[start : end + 1]).strip()
            if eq_text:
                eq_idx += 1
                truncated = len(eq_text) > max_chars
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        abs_path=abs_path,
                        start_line=start + 1,
                        end_line=end + 1,
                        content=eq_text[:max_chars],
                        file_hash=file_hash,
                        symbol=f"md_equation_{eq_idx}",
                        truncated=truncated,
                        modality="equation",
                    )
                )
            continue

        # Markdown pipe table: header row + separator row + body rows
        if "|" in line and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            start = i
            j = i + 2
            while j < n and "|" in lines[j] and lines[j].strip():
                j += 1
            end = j - 1
            table_text = "\n".join(lines[start : end + 1]).strip()
            table_idx += 1
            truncated = len(table_text) > max_chars
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    abs_path=abs_path,
                    start_line=start + 1,
                    end_line=end + 1,
                    content=table_text[:max_chars],
                    file_hash=file_hash,
                    symbol=f"md_table_{table_idx}",
                    truncated=truncated,
                    modality="table",
                )
            )
            i = j
            continue

        # Safe local Markdown image links
        for match in _MD_IMAGE_RE.finditer(line):
            alt_text, target = match.group(1).strip(), match.group(2).strip()
            resolved = resolve_safe_repo_path(repo_root, doc_path, target)
            if resolved is not None:
                ctx_start = max(0, i - 2)
                ctx_end = min(n, i + 3)
                context = "\n".join(lines[ctx_start:ctx_end]).strip()
                image_refs.append(
                    {
                        "alt": alt_text,
                        "image_path": resolved,
                        "line": i + 1,
                        "context": context[:500],
                    }
                )
        i += 1

    return chunks, image_refs


_LATEX_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


def _format_rows_as_markdown_table(rows: List[List[Any]]) -> str:
    cleaned: List[List[str]] = []
    for row in rows:
        cells = [
            " ".join(str(cell).split()).replace("|", "\\|") if cell is not None else ""
            for cell in row
        ]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep] + body)


def _split_text_chunks(
    text: str,
    rel_path: str,
    abs_path: str,
    file_hash: str,
    symbol: str,
    modality: str = "doc",
    page: Optional[int] = None,
    max_chars: int = 3200,
) -> List[CodeChunk]:
    clean = text.strip()
    if not clean:
        return []
    chunks: List[CodeChunk] = []
    step = max(256, max_chars - 200)
    idx = 0
    part = 0
    while idx < len(clean):
        part += 1
        piece = clean[idx : idx + max_chars].strip()
        if piece:
            sym = symbol if part == 1 else f"{symbol}_part{part}"
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    abs_path=abs_path,
                    start_line=1,
                    end_line=max(1, len(piece.splitlines())),
                    content=piece,
                    file_hash=file_hash,
                    symbol=sym,
                    modality=modality,
                    page=page,
                )
            )
        if idx + max_chars >= len(clean):
            break
        idx += step
    return chunks


def parse_pdf_file(
    path: Path,
    rel_path: str,
    file_hash: str,
    max_pages: int = 200,
    max_images: int = 20,
    max_chars: int = 3200,
) -> Tuple[List[CodeChunk], List[Dict[str, Any]]]:
    """Parse PDF text, tables, LaTeX blocks, and embedded image references."""
    import pymupdf

    validate_binary_file(path)
    abs_path = str(path.resolve())
    chunks: List[CodeChunk] = []
    image_refs: List[Dict[str, Any]] = []

    doc = pymupdf.open(abs_path)
    try:
        total_pages = min(len(doc), max_pages)
        for p_idx in range(total_pages):
            page = doc[p_idx]
            page_num = p_idx + 1
            page_text = (page.get_text("text") or "").strip()

            if page_text:
                chunks.extend(
                    _split_text_chunks(
                        page_text,
                        rel_path=rel_path,
                        abs_path=abs_path,
                        file_hash=file_hash,
                        symbol=f"page_{page_num}",
                        modality="doc",
                        page=page_num,
                        max_chars=max_chars,
                    )
                )
                for eq_idx, m in enumerate(_LATEX_BLOCK_RE.finditer(page_text), 1):
                    eq = f"$$\n{m.group(1).strip()}\n$$"
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            abs_path=abs_path,
                            start_line=1,
                            end_line=max(1, len(eq.splitlines())),
                            content=eq[:max_chars],
                            file_hash=file_hash,
                            symbol=f"page_{page_num}_equation_{eq_idx}",
                            truncated=len(eq) > max_chars,
                            modality="equation",
                            page=page_num,
                        )
                    )

            # Extract structured tables if supported by PyMuPDF version
            if hasattr(page, "find_tables"):
                try:
                    finder = page.find_tables()
                    for t_idx, tbl in enumerate(getattr(finder, "tables", []), 1):
                        md_tbl = _format_rows_as_markdown_table(tbl.extract())
                        if md_tbl:
                            chunks.append(
                                CodeChunk(
                                    file_path=rel_path,
                                    abs_path=abs_path,
                                    start_line=1,
                                    end_line=max(1, len(md_tbl.splitlines())),
                                    content=md_tbl[:max_chars],
                                    file_hash=file_hash,
                                    symbol=f"page_{page_num}_table_{t_idx}",
                                    truncated=len(md_tbl) > max_chars,
                                    modality="table",
                                    page=page_num,
                                )
                            )
                except Exception:
                    pass

            # Collect embedded image refs (bytes extracted lazily during VLM captioning)
            if len(image_refs) < max_images:
                seen_xrefs = set()
                for img_info in page.get_images(full=True):
                    xref = int(img_info[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    image_refs.append(
                        {
                            "pdf_path": path.resolve(),
                            "xref": xref,
                            "page": page_num,
                            "context": page_text[:400],
                        }
                    )
                    if len(image_refs) >= max_images:
                        break
    finally:
        doc.close()

    return chunks, image_refs
