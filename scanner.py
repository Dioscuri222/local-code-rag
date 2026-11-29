import hashlib
import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DEFAULT_IGNORE_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "bower_components",
    ".venv",
    "venv",
    "env",
    ".env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "out",
    "target",
    "bin",
    "obj",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".astro",
    ".vercel",
    ".netlify",
    ".cache",
    ".parcel-cache",
    ".turbo",
    ".idea",
    ".vscode",
    "coverage",
    "htmlcov",
    "site-packages",
    ".local_rag",
    "data",
    ".system_generated",
}

DEFAULT_IGNORE_FILES: Set[str] = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lockb",
    "bun.lock",
    "Cargo.lock",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "composer.lock",
    ".DS_Store",
    "Thumbs.db",
}

DEFAULT_IGNORE_GLOBS: List[str] = [
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.map",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.so",
    "*.dll",
    "*.exe",
    "*.bin",
    "*.gguf",
    "*.safetensors",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.gif",
    "*.webp",
    "*.ico",
    "*.svg",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.7z",
    "*.mp3",
    "*.mp4",
    "*.wav",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.eot",
]

CODE_EXTENSIONS: Set[str] = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".html",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".vue",
    ".svelte",
    ".astro",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".kts",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".cs",
    ".php",
    ".rb",
    ".swift",
    ".dart",
    ".lua",
    ".r",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".sql",
    ".graphql",
    ".gql",
    ".proto",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".md",
    ".mdx",
    ".txt",
    ".dockerfile",
}

ENTRY_POINT_NAMES: Set[str] = {
    "main.py",
    "app.py",
    "cli.py",
    "server.py",
    "index.py",
    "manage.py",
    "index.ts",
    "index.tsx",
    "index.js",
    "main.ts",
    "main.tsx",
    "main.js",
    "app.ts",
    "app.tsx",
    "app.js",
    "server.ts",
    "server.js",
    "main.go",
    "main.rs",
    "lib.rs",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "Cargo.toml",
    "go.mod",
    "Dockerfile",
    "docker-compose.yml",
    "README.md",
    "INSTRUCTIONS.md",
}


@dataclass
class CodeChunk:
    file_path: str          # Relative path from repo root (POSIX style)
    abs_path: str           # Absolute filesystem path
    start_line: int         # 1-based inclusive start line
    end_line: int           # 1-based inclusive end line
    content: str            # Raw code snippet
    file_hash: str          # SHA-256 of the entire file


@dataclass
class ScannedFile:
    rel_path: str
    abs_path: str
    ext: str
    size_bytes: int
    line_count: int
    file_hash: str
    content: str
    is_entry_point: bool


@dataclass
class RepoScanResult:
    repo_root: str
    files: List[ScannedFile] = field(default_factory=list)
    chunks: List[CodeChunk] = field(default_factory=list)
    language_counts: Dict[str, int] = field(default_factory=dict)
    skipped_count: int = 0


def load_gitignore_patterns(repo_root: Path) -> List[str]:
    gitignore_path = repo_root / ".gitignore"
    patterns: List[str] = []
    if gitignore_path.is_file():
        try:
            for raw_line in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("!"):
                    continue
                patterns.append(line.rstrip("/"))
        except OSError:
            pass
    return patterns


def is_ignored(rel_posix: str, name: str, gitignore_patterns: List[str]) -> bool:
    if name in DEFAULT_IGNORE_FILES:
        return True
    lower_name = name.lower()
    for pat in DEFAULT_IGNORE_GLOBS:
        if fnmatch.fnmatch(lower_name, pat):
            return True
    for pat in gitignore_patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(rel_posix, f"*/{pat}"):
            return True
    return False


def is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def chunk_file_content(
    rel_path: str,
    abs_path: str,
    content: str,
    file_hash: str,
    max_lines: int = 65,
    overlap_lines: int = 15,
    max_chars: int = 2400,
) -> List[CodeChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    chunks: List[CodeChunk] = []
    n = len(lines)
    start = 0

    while start < n:
        end = min(start + max_lines, n)
        snippet_lines = lines[start:end]
        snippet = "\n".join(snippet_lines)

        # If a single chunk exceeds max_chars (e.g., long lines), trim end line
        while len(snippet) > max_chars and (end - start) > 10:
            end -= 5
            snippet_lines = lines[start:end]
            snippet = "\n".join(snippet_lines)

        if len(snippet) > max_chars:
            snippet = snippet[:max_chars]

        if snippet.strip():
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    abs_path=abs_path,
                    start_line=start + 1,
                    end_line=end,
                    content=snippet,
                    file_hash=file_hash,
                )
            )

        if end >= n:
            break
        step = max(1, (end - start) - overlap_lines)
        start += step

    return chunks


def scan_repository(
    repo_path: str,
    max_file_size_bytes: int = 350 * 1024,
    max_lines_per_chunk: int = 65,
    overlap_lines: int = 15,
) -> RepoScanResult:
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {root}")

    gitignore_patterns = load_gitignore_patterns(root)
    result = RepoScanResult(repo_root=str(root))

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in-place
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in DEFAULT_IGNORE_DIRS
            and not d.startswith(".venv")
            and not is_ignored(f"{rel_dir}/{d}".lstrip("./"), d, gitignore_patterns)
        ]

        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel_posix = fpath.relative_to(root).as_posix()

            if is_ignored(rel_posix, fname, gitignore_patterns):
                result.skipped_count += 1
                continue

            ext = fpath.suffix.lower()
            if ext not in CODE_EXTENSIONS and fname.lower() not in {"dockerfile", "makefile", "procfile"}:
                result.skipped_count += 1
                continue

            try:
                stat = fpath.stat()
                if stat.st_size == 0 or stat.st_size > max_file_size_bytes:
                    result.skipped_count += 1
                    continue

                raw_bytes = fpath.read_bytes()
                if is_binary_bytes(raw_bytes[:2048]):
                    result.skipped_count += 1
                    continue

                text = raw_bytes.decode("utf-8", errors="replace")
            except OSError:
                result.skipped_count += 1
                continue

            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            line_count = len(text.splitlines())
            is_entry = fname in ENTRY_POINT_NAMES or fname.lower() in {n.lower() for n in ENTRY_POINT_NAMES}

            scanned = ScannedFile(
                rel_path=rel_posix,
                abs_path=str(fpath),
                ext=ext or fname.lower(),
                size_bytes=stat.st_size,
                line_count=line_count,
                file_hash=file_hash,
                content=text,
                is_entry_point=is_entry,
            )
            result.files.append(scanned)
            result.language_counts[scanned.ext] = result.language_counts.get(scanned.ext, 0) + 1

            file_chunks = chunk_file_content(
                rel_path=rel_posix,
                abs_path=str(fpath),
                content=text,
                file_hash=file_hash,
                max_lines=max_lines_per_chunk,
                overlap_lines=overlap_lines,
            )
            result.chunks.extend(file_chunks)

    return result
