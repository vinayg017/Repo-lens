"""Offline checks for the file browser, citation viewer, and agent tools."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import server
from agent import RepoAgent
from chunker import chunk_repo
from ingest import MAX_FILE_BYTES, read_code_files
from search import HybridIndex


class IndexedFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "src" / "demo.py"
        self.source.parent.mkdir()
        self.source.write_bytes(b"# demo\r\nvalue = 42\r\n")
        (self.root / "notes.txt").write_text("not indexed", encoding="utf-8")
        (self.root / "empty.md").write_bytes(b"")
        chunks = chunk_repo(read_code_files(self.root))
        with (
            patch.dict(os.environ, GEMINI_API_KEY="offline-test"),
            patch("google.genai.Client"),
            patch.object(HybridIndex, "_embed_texts", return_value=np.ones((len(chunks), 2))),
        ):
            index = HybridIndex(chunks)
            agent = RepoAgent(self.root, index)
        self.tools = {tool.__name__: tool for tool in agent._build_tools()}
        entry = {"repo_dir": self.root, "index": index}
        self.enterContext(patch.dict(server.REPOS, {"demo": entry}))

    def assert_unavailable(self, path):
        with self.assertRaises(HTTPException) as error:
            server.read_cited_file("demo", path)
        self.assertEqual(error.exception.status_code, 404)
        self.assertTrue(self.tools["read_file"](path).startswith("Error:"))

    def test_readers_preserve_line_numbers_and_highlights(self):
        self.assertEqual(server.list_repo_files("demo")["files"], ["src/demo.py"])
        self.assertEqual(self.tools["list_files"](), "src/demo.py")
        result = server.read_cited_file("demo", r"src\demo.py", 2, 2)
        self.assertEqual(result["lines"], [
            {"num": 1, "text": "# demo", "highlighted": False},
            {"num": 2, "text": "value = 42", "highlighted": True},
        ])
        self.assertEqual(self.tools["read_file"]("./src/demo.py", 2, 2), "2: value = 42")

    def test_unindexed_files_are_unavailable(self):
        (self.root / "later.py").write_bytes(b"# created after indexing")
        for path in ("notes.txt", "empty.md", "later.py"):
            with self.subTest(path=path):
                self.assert_unavailable(path)

    def test_size_limit_is_rechecked_at_read_time(self):
        self.source.write_bytes(b"x" * MAX_FILE_BYTES)
        result = server.read_cited_file("demo", "src/demo.py")
        self.assertEqual(len(result["lines"][0]["text"]), MAX_FILE_BYTES)
        with self.source.open("ab") as file:
            file.write(b"x")
        self.assert_unavailable("src/demo.py")

    def test_removed_file_is_unavailable(self):
        self.source.unlink()
        self.assert_unavailable("src/demo.py")

    def test_indexed_path_replaced_by_symlink_is_unavailable(self):
        self.source.unlink()
        try:
            self.source.symlink_to(self.root / "notes.txt")
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are unavailable on this platform")
        self.assert_unavailable("src/demo.py")
