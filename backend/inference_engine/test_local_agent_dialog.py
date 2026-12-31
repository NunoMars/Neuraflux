"""Native-widget fixture tests: no model process, network or personal data."""
import os
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile
from subprocess import run
import sys

from .native_studio import NativeStudio


class LocalAssistantDialogTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root=tk.Tk()
        except tk.TclError as exc:
            self.skipTest("Native Tk display unavailable")
        self.root.withdraw()
        self.private=patch.dict(os.environ, {"NEURAFLUX_NO_HISTORY":"1"})
        self.private.start()
        self.temp=tempfile.TemporaryDirectory()
        self.folder=Path(self.temp.name)/"project"
        self.folder.mkdir()
        (self.folder/"notes.md").write_text("Fixture: January launch.",encoding="utf-8")
        (self.folder/"other.md").write_text("Not selected.",encoding="utf-8")
        (self.folder/"passwords.txt").write_text("Do not read.",encoding="utf-8")
        self.ui=NativeStudio(self.root)
        self.ui.proc=Mock();self.ui.proc.poll.return_value=None
        self.ui.info={"context":512,"deadline_s":10,"model_sha256":"a"*64}
        self.ui.token="fixture-token";self.ui.port=8765;self.ui.last_health_check=time.monotonic()
        self.ui._buttons()
        self.ui.local_agent_button.invoke()
        self.dialog=self.ui.local_agent_window

    def tearDown(self):
        if not hasattr(self,"ui"):return
        self.ui.proc=None
        self.ui.dispose()
        self.temp.cleanup()
        self.private.stop()

    def select_fixture(self):
        with patch("tkinter.filedialog.askdirectory",return_value=str(self.folder)):
            self.dialog.choose_btn.invoke()
        self.dialog.query.set("notes")
        self.dialog.search_btn.invoke()
        self.assertEqual(self.dialog.matches,["notes.md"])
        self.dialog.files.selection_set(0)
        self.dialog.selection_changed()

    def drain(self):
        deadline=time.monotonic()+3
        while self.ui.busy and time.monotonic()<deadline:
            self.root.update()
            time.sleep(.02)
        self.assertFalse(self.ui.busy)

    def test_preview_and_confirmation_refusal(self):
        self.select_fixture()
        with patch("inference_engine.desktop_launcher.local_api") as api:
            self.dialog.preview_btn.invoke()
            self.assertIn("Fixture: January launch.",self.dialog.output.get("1.0","end"))
            with patch("tkinter.messagebox.askyesno",return_value=False):
                self.dialog.analyse_btn.invoke()
            api.assert_not_called()
        self.assertEqual(self.ui.turns,[])
        self.assertFalse(self.ui.busy)

    def test_explicit_selected_model_call_busy_isolation_and_ephemeral_result(self):
        self.select_fixture()
        called=threading.Event();release=threading.Event()
        def fake(*args,**kwargs):
            called.set()
            if not release.wait(2):raise RuntimeError("fixture barrier")
            return {"text":"January"}
        with patch("inference_engine.desktop_launcher.local_api",side_effect=fake) as api, patch("tkinter.messagebox.askyesno",return_value=True) as confirm:
            self.dialog.analyse_btn.invoke()
            self.assertTrue(called.wait(1))
            self.assertTrue(self.ui.busy and self.dialog.pending)
            self.assertEqual(str(self.ui.send_button.cget("state")),"disabled")
            self.assertEqual(str(self.ui.stop_button.cget("state")),"disabled")
            self.assertEqual(str(self.dialog.analyse_btn.cget("state")),"disabled")
            self.assertIn("notes.md",confirm.call_args.args[1])
            self.ui.send()
            self.dialog.analyse()
            self.dialog.close()
            self.assertIs(self.ui.local_agent_window,self.dialog)
            self.ui.events.put(("assistant_result",self.ui.session,object(),{"answer":"stale","sources":[]}))
            self.root.update()
            release.set()
            self.drain()
            api.assert_called_once()
            args,kwargs=api.call_args
            self.assertEqual(args[:3],(8765,"fixture-token","/v1/generate-text"))
            self.assertTrue(kwargs["private"])
            self.assertIn("Fixture: January launch.",args[3]["text"])
            self.assertNotIn("Not selected.",args[3]["text"])
            self.assertNotIn("cache_session",args[3])
            self.assertEqual(args[3]["max_new_tokens"],64)
        self.assertIn("Sources: notes.md",self.dialog.output.get("1.0","end"))
        self.assertIn("January",self.dialog.output.get("1.0","end"))
        self.assertEqual(self.ui.turns,[])
        self.assertIsNone(self.ui.journal)
        self.dialog.close_btn.invoke()
        self.assertIsNone(self.ui.local_agent_window)

    def test_unavailable_model_and_scope_refusal(self):
        self.ui.info=None;self.ui._buttons()
        self.select_fixture()
        self.assertEqual(str(self.dialog.analyse_btn.cget("state")),"disabled")
        with patch("tkinter.filedialog.askdirectory",return_value=str(Path.home())):
            self.dialog.choose_btn.invoke()
        self.assertIsNone(self.dialog.workspace)
        self.assertEqual(self.dialog.matches,[])
        self.assertEqual(str(self.dialog.search_btn.cget("state")),"disabled")

    def test_history_enabled_never_persists_assistant(self):
        from .exchange_journal import Journal
        self.ui.journal=Journal(Path(self.temp.name)/"fixture-history.sqlite")
        self.ui.remember.set(True)
        self.ui.redis_url=""
        self.select_fixture()
        with patch("inference_engine.desktop_launcher.local_api",return_value={"text":"Local result"}), patch("tkinter.messagebox.askyesno",return_value=True):
            self.dialog.analyse_btn.invoke();self.drain()
        self.assertIn("Local result",self.dialog.output.get("1.0","end"))
        self.assertEqual(self.ui.journal.conversations(),[])
        self.assertEqual(self.ui.turns,[])

    def test_scope_read_error_no_api_request(self):
        self.select_fixture()
        (self.folder/"notes.md").write_bytes(b"binary\x00")
        with patch("inference_engine.desktop_launcher.local_api") as api, patch("tkinter.messagebox.askyesno",return_value=True):
            self.dialog.analyse_btn.invoke();self.drain()
            api.assert_not_called()
        self.assertIn("Binary/control bytes",self.dialog.status.get())
        self.assertEqual(self.ui.turns,[])


class AssistantPackageTest(unittest.TestCase):
    def test_modules_in_zipapp(self):
        repo=Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"app.pyz"
            result=run([sys.executable,str(repo/"scripts/build_neuraflux_standalone.py"),str(out)],capture_output=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
            with ZipFile(out) as archive:
                self.assertIn("inference_engine/local_agent.py",archive.namelist())
                self.assertIn("inference_engine/local_agent_dialog.py",archive.namelist())


if __name__=="__main__":
    unittest.main()
