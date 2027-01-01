"""Regression tests for the chat-first native compact layout."""
import os,sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch

class CompactNativeLayout(unittest.TestCase):
    def test_idle_space_busy_controls_and_menus(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            root=tk.Tk()
        except Exception as exc:self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,{"NEURAFLUX_NO_HISTORY":"1"}), patch("inference_engine.native_studio.update_preference_path",return_value=Path(td)/"prefs.json"):
            ui=NativeStudio(root)
            try:
                root.geometry("1080x650");root.update();root.update_idletasks()
                if sys.platform=="win32" and root.winfo_height()==650:
                    self.assertGreaterEqual(ui.transcript.winfo_height(),170)
                self.assertFalse(ui.progress.winfo_ismapped())
                self.assertFalse(ui.spinner_label.winfo_ismapped())
                self.assertFalse(ui.chat_stop.winfo_ismapped())
                self.assertEqual(str(ui.prompt.cget("state")),"disabled")
                self.assertEqual(ui.chat_menu.entrycget(0,"label"),"Open transcript")
                self.assertEqual(ui.chat_menu.entrycget(1,"label"),"Save transcript")
                self.assertEqual(ui.manage_menu.entrycget(3,"label"),"Delete saved conversation")
                self.assertEqual(ui.settings_menu.entrycget(0,"label"),"Check releases at startup (GitHub)")
                ui.preparing=True;ui._buttons();root.update_idletasks()
                self.assertTrue(ui.progress.winfo_ismapped())
                self.assertTrue(ui.spinner_label.winfo_ismapped())
                self.assertTrue(ui.chat_stop.winfo_ismapped())
                ui.preparing=False;ui.busy=True;ui._buttons();root.update_idletasks()
                self.assertFalse(ui.progress.winfo_ismapped())
                self.assertTrue(ui.spinner_label.winfo_ismapped())
                self.assertTrue(ui.chat_stop.winfo_ismapped())
                self.assertEqual(str(ui.chat_actions.cget("state")),"disabled")
                ui.busy=False;ui._buttons();root.update_idletasks()
                self.assertFalse(ui.chat_stop.winfo_ismapped())
                self.assertEqual(str(ui.chat_actions.cget("state")),"normal")
                ui.toggle_theme();ui.toggle_model_panel();root.update_idletasks()
                self.assertTrue(ui.model_panel.winfo_ismapped())
                self.assertTrue(ui.telemetry.winfo_ismapped())
                ui.toggle_model_panel();root.update_idletasks()
                self.assertFalse(ui.model_panel.winfo_ismapped())
            finally:ui.dispose()

if __name__=="__main__":unittest.main()

