"""Offline regression tests for ingestion and repository identity."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ingest import clone_repo, github_repo_identity, read_code_files


class RepoIdentityTests(unittest.TestCase):
    def test_normalizes_url_variants(self):
        for url in ("https://github.com/Owner/Repo", "http://github.com/owner/repo.git/",
                    " https://GITHUB.COM/OWNER/REPO/ "):
            with self.subTest(url=url):
                self.assertEqual(
                    github_repo_identity(url),
                    ("https://github.com/owner/repo.git", "owner/repo"),
                )

    def test_rejects_non_repository_urls(self):
        for url in ("https://example.com/owner/repo",
                    "https://github.com.example.com/owner/repo",
                    "https://github.com/owner/repo/issues",
                    "https://github.com/owner/..",
                    "https://github.com/owner/.git",
                    "https://github.com/owner/repo?x=1",
                    "https://user@github.com/owner/repo",
                    "https://github.com/owner"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                github_repo_identity(url)

    def test_same_name_different_owners_use_separate_paths(self):
        with tempfile.TemporaryDirectory() as directory, patch("ingest.subprocess.run") as run:
            base = Path(directory)
            first = clone_repo("https://github.com/alice/demo", base)
            second = clone_repo("https://github.com/bob/demo", base)
            self.assertNotEqual(first, second)
            self.assertEqual(first, base / ".github-cache" / "alice" / "demo")
            self.assertEqual(second, base / ".github-cache" / "bob" / "demo")
            self.assertEqual(run.call_count, 2)

    def test_invalid_url_does_not_invoke_git(self):
        with patch("ingest.subprocess.run") as run:
            with self.assertRaises(ValueError):
                clone_repo("https://example.com/owner/repo")
            run.assert_not_called()


class ReadCodeFilesTests(unittest.TestCase):
    def test_skips_symlinks_and_keeps_regular_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            (repo / "real.py").write_text("print('hello')\n", encoding="utf-8")
            outside = root / "outside.py"
            outside.write_text("outside\n", encoding="utf-8")
            try:
                (repo / "linked.py").symlink_to(outside)
                (repo / "broken.py").symlink_to(root / "missing.py")
                (repo / "linked_dir").symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable on this platform")
            self.assertEqual([item["path"] for item in read_code_files(repo)], ["real.py"])


if __name__ == "__main__":
    unittest.main()
