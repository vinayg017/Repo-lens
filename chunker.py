from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjavascript
import tree_sitter_python as tspython
import tree_sitter_typescript as tstypescript

from ingest import clone_repo, read_code_files

MAX_CHUNK_LINES = 100
FALLBACK_CHUNK_LINES = 60
FALLBACK_OVERLAP = 10

# Map file extensions to (Language, node types that represent logical code blocks)
PARSERS_BY_EXT: dict[str, tuple[Language, set[str]]] = {
    ".py": (
        Language(tspython.language()),
        {"function_definition", "class_definition", "decorated_definition"},
    ),
    ".js": (
        Language(tsjavascript.language()),
        {"function_declaration", "class_declaration", "export_statement"},
    ),
    ".jsx": (
        Language(tsjavascript.language()),
        {"function_declaration", "class_declaration", "export_statement"},
    ),
    ".ts": (
        Language(tstypescript.language_typescript()),
        {"function_declaration", "class_declaration", "interface_declaration", "export_statement"},
    ),
    ".tsx": (
        Language(tstypescript.language_tsx()),
        {"function_declaration", "class_declaration", "interface_declaration", "export_statement"},
    ),
}


def _extract_symbol_name(node) -> str:
    """Best-effort extraction of a function/class/interface name from an AST node."""
    # Unwrap Python @decorator or JS/TS `export ...` wrappers
    if node.type in {"decorated_definition", "export_statement"}:
        for child in node.children:
            if child.type in {
                "function_definition",
                "class_definition",
                "function_declaration",
                "class_declaration",
                "interface_declaration",
            }:
                node = child
                break

    name_node = node.child_by_field_name("name")
    if name_node is not None and name_node.text is not None:
        return name_node.text.decode("utf-8", errors="ignore")
    return node.type


def _chunk_by_lines(
    file_path: str,
    lines: list[str],
    start_line_num: int = 1,
    symbol: str = "file_section",
    window: int = FALLBACK_CHUNK_LINES,
    overlap: int = FALLBACK_OVERLAP,
) -> list[dict]:
    """Split lines into overlapping fixed-size windows with exact 1-based line numbers."""
    chunks: list[dict] = []
    if not lines:
        return chunks

    step = max(1, window - overlap)
    for idx in range(0, len(lines), step):
        slice_lines = lines[idx : idx + window]
        text = "\n".join(slice_lines).strip()
        if not text:
            continue

        s_line = start_line_num + idx
        e_line = s_line + len(slice_lines) - 1
        chunks.append(
            {
                "file_path": file_path,
                "symbol": symbol,
                "start_line": s_line,
                "end_line": e_line,
                "content": text,
            }
        )
        if idx + window >= len(lines):
            break

    return chunks


def chunk_file(file_path: str, content: str) -> list[dict]:
    """Split a source/doc file into AST-based code chunks (or line chunks for docs/configs)."""
    ext = Path(file_path).suffix.lower()
    all_lines = content.splitlines()

    if ext not in PARSERS_BY_EXT:
        return _chunk_by_lines(file_path, all_lines, symbol="doc_section")

    language, target_types = PARSERS_BY_EXT[ext]
    parser = Parser(language)
    source_bytes = content.encode("utf-8")
    tree = parser.parse(source_bytes)

    chunks: list[dict] = []
    cursor_line = 1  # 1-based line tracker for top-level code between definitions

    for node in tree.root_node.children:
        if node.type not in target_types:
            continue

        node_start = node.start_point[0] + 1
        node_end = node.end_point[0] + 1

        # Keep top-level code (imports, constants) sitting before this function/class
        if node_start > cursor_line:
            gap_lines = all_lines[cursor_line - 1 : node_start - 1]
            if any(line.strip() for line in gap_lines):
                chunks.extend(
                    _chunk_by_lines(
                        file_path,
                        gap_lines,
                        start_line_num=cursor_line,
                        symbol="module_top_level",
                    )
                )

        symbol_name = _extract_symbol_name(node)
        node_lines = all_lines[node_start - 1 : node_end]

        if len(node_lines) <= MAX_CHUNK_LINES:
            chunks.append(
                {
                    "file_path": file_path,
                    "symbol": symbol_name,
                    "start_line": node_start,
                    "end_line": node_end,
                    "content": "\n".join(node_lines),
                }
            )
        else:
            # Very large class/function: split cleanly while keeping symbol name & line numbers
            chunks.extend(
                _chunk_by_lines(
                    file_path,
                    node_lines,
                    start_line_num=node_start,
                    symbol=symbol_name,
                    window=MAX_CHUNK_LINES,
                    overlap=FALLBACK_OVERLAP,
                )
            )

        cursor_line = node_end + 1

    # Keep any trailing module-level code (e.g. `if __name__ == "__main__":`)
    if cursor_line <= len(all_lines):
        tail_lines = all_lines[cursor_line - 1 :]
        if any(line.strip() for line in tail_lines):
            chunks.extend(
                _chunk_by_lines(
                    file_path,
                    tail_lines,
                    start_line_num=cursor_line,
                    symbol="module_top_level",
                )
            )

    return chunks or _chunk_by_lines(file_path, all_lines, symbol="file_section")


def chunk_repo(files: list[dict]) -> list[dict]:
    """Chunk every file returned by ingest.read_code_files."""
    all_chunks: list[dict] = []
    for f in files:
        all_chunks.extend(chunk_file(f["path"], f["content"]))
    return all_chunks


if __name__ == "__main__":
    repo_dir = clone_repo("https://github.com/pallets/markupsafe", base_dir=Path("repos"))
    files = read_code_files(repo_dir)
    chunks = chunk_repo(files)

    print(f"Split {len(files)} files into {len(chunks)} chunks!\n")
    print("Sample Python code chunks:")
    py_chunks = [c for c in chunks if c["file_path"].endswith(".py")]
    for c in py_chunks[:6]:
        print(f"  - {c['file_path']}:{c['start_line']}-{c['end_line']}  [{c['symbol']}]")
