import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .local_agent import Workspace, ScopeError, MAX_FILE


class LocalAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.base = Path(self.temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        (self.root / "docs").mkdir()
        (self.root / "docs" / "notes.md").write_text("Project: launch in January.", encoding="utf-8")
        (self.root / ".env").write_text("private", encoding="utf-8")
        (self.root / "passwords.txt").write_text("private", encoding="utf-8")
        (self.root / "binary.txt").write_bytes(b"a\x00b")
        (self.root / "large.txt").write_bytes(b"a" * (MAX_FILE + 1))
        (self.base / "outside.txt").write_text("outside", encoding="utf-8")
        self.ws = Workspace(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_explicit_read_search(self):
        with self.assertRaises(ScopeError):
            self.ws.search("notes")
        with self.assertRaises(ScopeError):
            self.ws.read("docs/notes.md")
        self.assertEqual(self.ws.search("NOTE", allow_read=True)["files"], ["docs/notes.md"])
        self.assertEqual(self.ws.read("docs/notes.md", allow_read=True), "Project: launch in January.")

    def test_excluded_files_and_paths(self):
        for path in ("../outside.txt", str(self.base / "outside.txt"), ".env", "passwords.txt",
                     "docs/../passwords.txt", "docs/notes.md:stream", "binary.txt", "large.txt", "CON.txt"):
            with self.subTest(path=path), self.assertRaises(ScopeError):
                self.ws.read(path, allow_read=True)

    def test_hardlink_rejected(self):
        try:
            os.link(self.base / "outside.txt", self.root / "alias.txt")
        except OSError:
            self.skipTest("Sandbox or filesystem forbids creating hardlinks")
        self.assertEqual(self.ws.search("alias", allow_read=True)["files"], [])
        with self.assertRaises(ScopeError):
            self.ws.read("alias.txt", allow_read=True)

    def test_link_or_junction_rejected(self):
        outside = self.base / "outsidefolder"
        outside.mkdir()
        (outside / "external.md").write_text("outside", encoding="utf-8")
        alias = self.root / "junction"
        if sys.platform == "win32":
            result = subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(alias), str(outside)], capture_output=True)
            if result.returncode:
                self.skipTest("Sandbox or filesystem forbids creating junctions")
        else:
            alias.symlink_to(outside, target_is_directory=True)
        self.assertEqual(self.ws.search("external", allow_read=True)["files"], [])
        with self.assertRaises(ScopeError):
            self.ws.read("junction/external.md", allow_read=True)
        with self.assertRaises(ScopeError):
            Workspace(alias)
        if sys.platform == "win32":
            alias.rmdir()
        else:
            alias.unlink()

    def test_reparse_attribute_rejected(self):
        from types import SimpleNamespace
        from .local_agent import _safe_info
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=0, st_file_attributes=0x400)):
            with self.assertRaises(ScopeError):
                _safe_info(self.root / "alias")

    def test_hardlink_policy_rejected(self):
        from types import SimpleNamespace
        import stat
        from . import local_agent
        real = local_agent._safe_info
        def fake(path):
            if path.name == "notes.md":
                return SimpleNamespace(st_mode=stat.S_IFREG, st_nlink=2, st_size=2)
            return real(path)
        with patch("inference_engine.local_agent._safe_info", side_effect=fake):
            with self.assertRaises(ScopeError):
                self.ws.read("docs/notes.md", allow_read=True)

    def test_root_rejected(self):
        for path in (Path.home(), Path(self.root.anchor)):
            with self.assertRaises(ScopeError):
                Workspace(path)

    def test_local_model_only_after_both_explicit_permissions(self):
        with patch("inference_engine.desktop_launcher.local_api", return_value={"text": "January launch."}) as api:
            with self.assertRaises(ScopeError):
                self.ws.summarize(["docs/notes.md"], "When?", 8765, "token", allow_read=True)
            api.assert_not_called()
            result = self.ws.summarize(["docs/notes.md"], "When?", 8765, "token", allow_read=True, allow_local_model=True)
            self.assertEqual(result["executed_actions"], [])
            self.assertEqual(result["sources"], ["docs/notes.md"])
            args, kwargs = api.call_args
            self.assertEqual(args[:3], (8765, "token", "/v1/generate-text"))
            self.assertIn("Project: launch in January.", args[3]["text"])
            self.assertTrue(kwargs["private"])
            self.assertEqual(result["answer"], "January launch.")

    def test_prompt_budget(self):
        (self.root / "long.md").write_text("a" * 8000, encoding="utf-8")
        with patch("inference_engine.desktop_launcher.local_api") as api:
            with self.assertRaises(ScopeError):
                self.ws.summarize(["long.md"], "When?", 8765, "token", allow_read=True, allow_local_model=True)
            api.assert_not_called()

    def test_cli_entry_point(self):
        cmd = [sys.executable, "-m", "inference_engine.local_agent", "--workspace", str(self.root)]
        denied = subprocess.run([*cmd, "read", "docs/notes.md"], capture_output=True, text=True)
        self.assertEqual(denied.returncode, 2)
        self.assertEqual(denied.stdout, "")
        allowed = subprocess.run([*cmd, "--allow-read", "search", "notes"], capture_output=True, text=True)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(json.loads(allowed.stdout)["files"], ["docs/notes.md"])


if __name__ == "__main__":
    unittest.main()
