"""Transaction and retry tests for Linux portable user installation."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import shutil


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="neuraflux-install-test-")
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.source=self.base/"bundle"
        self.source.mkdir()
        (self.source/"VERSION").write_text("0.9.5\n",encoding="ascii")
        (self.source/"neuraflux-launch").write_text("sample launch",encoding="utf-8")
        (self.source/"owned.txt").write_text("owned",encoding="utf-8")
        shutil.copy2(Path(__file__).with_name("desktop_install.py"),self.source/"desktop_install.py")
        spec=importlib.util.spec_from_file_location("desktop_install_fixture",self.source/"desktop_install.py")
        self.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.module)
        self.root=self.base/"app"
        self.xdg=self.base/"first-xdg"
        self.link=self.xdg/"applications/neuraflux-0.9.5.desktop"
        self.environ=patch.dict(os.environ,{"XDG_DATA_HOME":str(self.xdg)})
        self.environ.start()
        self.addCleanup(self.environ.stop)

    def test_existing_shortcut_preserved(self):
        self.link.parent.mkdir(parents=True)
        self.link.write_text("someone else's link",encoding="utf-8")
        with self.assertRaises(FileExistsError):self.module.install(self.root,True)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.link.read_text(encoding="utf-8"),"someone else's link")
        self.assertFalse(list(self.base.glob(".neuraflux-staging-*")))

    def test_partial_copy_rollback_and_retry(self):
        original=self.module.shutil.copy2
        def fail(source,destination,*args,**kwargs):
            if Path(source).name=="owned.txt":
                Path(destination).write_text("partial",encoding="utf-8")
                raise OSError("injected partial copy")
            return original(source,destination,*args,**kwargs)
        with patch.object(self.module.shutil,"copy2",side_effect=fail):
            with self.assertRaises(OSError):self.module.install(self.root,True)
        self.assertFalse(self.root.exists())
        self.assertFalse(self.link.exists())
        self.assertFalse(list(self.base.glob(".neuraflux-staging-*")))
        self.module.install(self.root,True)
        self.module.uninstall(self.root,True)
        self.assertFalse(self.root.exists())

    def test_after_publish_shortcut_failure_rolls_back(self):
        with patch.object(self.module,"write_shortcut",side_effect=OSError("injected shortcut failure")):
            with self.assertRaises(OSError):self.module.install(self.root,True)
        self.assertFalse(self.root.exists())
        self.assertFalse(self.link.exists())
        self.module.install(self.root,True)
        self.module.uninstall(self.root,True)

    def test_after_publish_unknown_file_survives(self):
        def fail(*args):
            (self.root/"user.txt").write_text("keep",encoding="utf-8")
            raise OSError("injected shortcut error")
        with patch.object(self.module,"write_shortcut",side_effect=fail):
            with self.assertRaises(OSError):self.module.install(self.root,True)
        self.assertEqual([p.name for p in self.root.iterdir()],["user.txt"])
        self.assertEqual((self.root/"user.txt").read_text(encoding="utf-8"),"keep")

    def test_competing_destination_is_not_replaced(self):
        original=self.module.publish_directory
        def competitor(stage,root):
            root.mkdir()
            (root/"competitor.txt").write_text("not ours",encoding="utf-8")
            original(stage,root)
        with patch.object(self.module,"publish_directory",side_effect=competitor):
            with self.assertRaises(OSError):self.module.install(self.root,False)
        self.assertEqual([p.name for p in self.root.iterdir()],["competitor.txt"])
        self.assertFalse(list(self.base.glob(".neuraflux-staging-*")))

    def test_changed_xdg_removes_only_original_entry(self):
        self.module.install(self.root,True)
        other=self.base/"second-xdg"/"applications"/self.link.name
        other.parent.mkdir(parents=True);other.write_text("unrelated",encoding="utf-8")
        (self.root/"user.txt").write_text("keep",encoding="utf-8")
        with patch.dict(os.environ,{"XDG_DATA_HOME":str(other.parent.parent)}):
            self.module.uninstall(self.root,True)
        self.assertFalse(self.link.exists())
        self.assertEqual(other.read_text(encoding="utf-8"),"unrelated")
        self.assertEqual([p.name for p in self.root.iterdir()],["user.txt"])

    def test_uninstall_failure_metadata_retained_and_retry(self):
        self.module.install(self.root,True)
        path_class=type(self.root)
        original=path_class.unlink
        def fail(path,*args,**kwargs):
            if path.name=="owned.txt" and path.parent.resolve()==self.root.resolve():raise PermissionError("locked")
            return original(path,*args,**kwargs)
        with patch.object(path_class,"unlink",new=fail):
            with self.assertRaises(PermissionError):self.module.uninstall(self.root,True)
        self.assertTrue((self.root/self.module.MARKER).exists())
        self.assertTrue(self.link.exists())
        self.module.uninstall(self.root,True)
        self.assertFalse(self.root.exists())
        self.assertFalse(self.link.exists())


if __name__=="__main__":unittest.main()
