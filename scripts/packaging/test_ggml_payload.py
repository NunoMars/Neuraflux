"""Integrity checks for the candidate optional GGML CPU installer payload."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import build_desktop_packages as build

class GGMLStageTests(unittest.TestCase):
    def make_archive(self,root,*,duplicate=False):
        archive=root/"fixture.zip"
        data={"ggml-base.dll":b"base","ggml-cpu-haswell.dll":b"cpu","libomp.dll":b"omp","LICENSE-LLVM-OpenMP":b"notice"}
        with ZipFile(archive,"w") as z:
            for name,raw in data.items():z.writestr(name,raw)
            z.writestr("not-allowed.exe",b"irrelevant")
            if duplicate:z.writestr("ggml-base.dll",data["ggml-base.dll"])
        pins={name:(hashlib.sha256(raw).hexdigest(),len(raw)) for name,raw in data.items()}
        return archive,pins,hashlib.sha256(archive.read_bytes()).hexdigest()
    def test_exact_selected_entries_and_default_no_binaries(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive,pins,digest=self.make_archive(root);stage=root/"stage";stage.mkdir()
            with patch.object(build,"GGML_FILES",pins),patch.object(build,"GGML_ARCHIVE_SHA",digest),patch.object(build,"GGML_ARCHIVE_BYTES",archive.stat().st_size):
                folder=build.stage_ggml_cpu(stage,archive)
                self.assertEqual(set(p.name for p in folder.iterdir()),set(pins)|{"LICENSE-GGML-MIT","PROVENANCE.json"})
                self.assertFalse((folder/"not-allowed.exe").exists())
                build.verify_windows_binaries(stage,approved_cpu=True)
                with self.assertRaises(RuntimeError):build.verify_windows_binaries(stage)
                (folder/"ggml-base.dll").write_bytes(b"evil")
                with self.assertRaises(RuntimeError):build.verify_windows_binaries(stage,approved_cpu=True)
    def test_changed_archive_refused_without_staging(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);archive,pins,digest=self.make_archive(root);stage=root/"stage";stage.mkdir()
            with patch.object(build,"GGML_FILES",pins),patch.object(build,"GGML_ARCHIVE_SHA","0"*64),patch.object(build,"GGML_ARCHIVE_BYTES",archive.stat().st_size):
                with self.assertRaises(ValueError):build.stage_ggml_cpu(stage,archive)
                self.assertFalse((stage/"ggml-cpu").exists())
    def test_duplicate_selected_entry_refused(self):
        import warnings
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                archive,pins,digest=self.make_archive(root,duplicate=True)
            stage=root/"stage";stage.mkdir()
            with patch.object(build,"GGML_FILES",pins),patch.object(build,"GGML_ARCHIVE_SHA",digest),patch.object(build,"GGML_ARCHIVE_BYTES",archive.stat().st_size):
                with self.assertRaises(ValueError):build.stage_ggml_cpu(stage,archive)
                self.assertFalse((stage/"ggml-cpu").exists())
