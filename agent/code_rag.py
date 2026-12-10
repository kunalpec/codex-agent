"""Selective project-code indexing and semantic retrieval with Chroma/Ollama."""

import hashlib
import os
from pathlib import Path


IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "dist", "build",
    "target", "vendor", "third_party", "external", "site-packages", ".tox",
    ".pytest_cache", ".pytest-tmp", ".mypy_cache", ".ruff_cache", "coverage",
    ".chroma",
}
IGNORED_FILES = {
    "uv.lock", "poetry.lock", "pdm.lock", "pipfile.lock", "package-lock.json",
    "pnpm-lock.yaml", "yarn.lock", "cargo.lock", "go.sum", "composer.lock",
}
TEXT_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts",
    ".cts", ".java", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx",
    ".hpp", ".cs", ".php", ".rb", ".swift", ".kt", ".scala", ".sh",
    ".ps1", ".sql", ".html", ".css", ".scss", ".vue", ".svelte", ".md",
    ".rst", ".txt", ".toml", ".yaml", ".yml", ".json", ".xml", ".ini",
    ".cfg", ".properties",
}
MAX_INDEX_FILES = 12
MAX_FILE_BYTES = 1_000_000
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 200
MAX_DISTANCE = 0.65
MAX_CHUNKS_PER_FILE = 2


def _chunks(text: str) -> list[str]:
    """Split one selected file into overlapping chunks near line boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            line_end = text.rfind("\n", start + CHUNK_SIZE // 2, end)
            if line_end > start:
                end = line_end
        content = text[start:end].strip()
        if content:
            chunks.append(content)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def _read_selected_files(root: Path, paths: list[str]) -> dict[str, list[str]]:
    unique_paths = list(dict.fromkeys(path for path in paths if path.strip()))
    if len(unique_paths) > MAX_INDEX_FILES:
        raise ValueError(f"Index at most {MAX_INDEX_FILES} relevant files per search.")

    selected: dict[str, list[str]] = {}
    for raw_path in unique_paths:
        candidate = Path(raw_path.replace("\\", "/"))
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"RAG paths must be workspace-relative: {raw_path}")
        target = (root / candidate).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"RAG path leaves the workspace: {raw_path}")
        relative = target.relative_to(root)
        if any(part in IGNORED_DIRS for part in relative.parts):
            raise ValueError(f"Generated or vendor files cannot be indexed: {raw_path}")
        if relative.parts[:2] == (".codex", "chroma"):
            raise ValueError("The Chroma index cannot be indexed as source code.")
        if target.name.casefold().startswith(".env"):
            raise ValueError("Environment files cannot be indexed.")
        if target.name.casefold() in IGNORED_FILES:
            raise ValueError(f"Dependency lockfiles are not indexed: {raw_path}")
        if target.suffix.casefold() not in TEXT_SUFFIXES:
            raise ValueError(f"Unsupported source or documentation file: {raw_path}")
        if not target.is_file():
            raise FileNotFoundError(f"RAG source file not found: {raw_path}")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File is too large to index: {raw_path}")
        try:
            selected[relative.as_posix()] = _chunks(target.read_text(encoding="utf-8"))
        except UnicodeError as error:
            raise ValueError(f"File is not UTF-8 text: {raw_path}") from error

    if not selected:
        raise ValueError("Select one or more relevant workspace files to index.")
    return selected


def search_codebase(
    workspace: str | Path,
    query: str,
    paths: list[str],
    limit: int = 6,
) -> list[dict[str, object]]:
    """Index only selected files, then return a small set of relevant chunks."""
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    import chromadb
    from langchain_ollama import OllamaEmbeddings
    from ollama_config import ollama_base_url

    root = Path(workspace).resolve()
    selected = _read_selected_files(root, paths)
    selected_paths = list(selected)
    store = root / ".codex" / "chroma"
    store.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(store))
    model = (
        os.environ.get("OLLAMA_EMBEDDING_MODEL", "").strip()
        or "embeddinggemma-2:740m"
    )
    model_key = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    collection = client.get_or_create_collection(
        name=f"workspace_code_selected_{model_key}",
        metadata={"hnsw:space": "cosine"},
    )
    embeddings = OllamaEmbeddings(model=model, base_url=ollama_base_url())

    existing = collection.get(
        where={"path": {"$in": selected_paths}},
        include=["metadatas"],
    )
    known = {
        doc_id: metadata
        for doc_id, metadata in zip(existing["ids"], existing["metadatas"] or [])
    }
    wanted_ids = set()
    pending = []
    for path, chunks in selected.items():
        for index, chunk in enumerate(chunks):
            digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            doc_id = hashlib.sha256(f"{path}\0{index}".encode()).hexdigest()
            wanted_ids.add(doc_id)
            if known.get(doc_id, {}).get("hash") == digest:
                continue
            pending.append((doc_id, path, index, digest, f"File: {path}\n\n{chunk}"))

    stale = set(known) - wanted_ids
    for offset in range(0, len(pending), 32):
        batch = pending[offset : offset + 32]
        texts = [item[4] for item in batch]
        collection.upsert(
            ids=[item[0] for item in batch],
            documents=texts,
            embeddings=embeddings.embed_documents(texts),
            metadatas=[
                {"path": item[1], "chunk": item[2], "hash": item[3]}
                for item in batch
            ],
        )
    if stale:
        collection.delete(ids=list(stale))

    if not wanted_ids:
        return []
    result = collection.query(
        query_embeddings=[embeddings.embed_query(query)],
        n_results=min(max(1, int(limit)) * 3, len(wanted_ids)),
        where={"path": {"$in": selected_paths}},
        include=["documents", "metadatas", "distances"],
    )
    matches = []
    per_file: dict[str, int] = {}
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        path = metadata.get("path", "")
        if distance > MAX_DISTANCE or per_file.get(path, 0) >= MAX_CHUNKS_PER_FILE:
            continue
        per_file[path] = per_file.get(path, 0) + 1
        matches.append(
            {
                "path": path,
                "chunk": metadata.get("chunk", 0),
                "distance": distance,
                "content": document,
            }
        )
        if len(matches) >= max(1, min(int(limit), 12)):
            break
    return matches
