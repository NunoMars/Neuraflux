import os,tempfile,time,unittest,threading
from pathlib import Path
from unittest.mock import patch
from .updater import startup_updates_enabled,set_startup_updates,choose_release
from .test_updater import release,SUFFIX

class StartupUpdates(unittest.TestCase):
    def test_explicit_opt_in_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"prefs.json"
            self.assertFalse(startup_updates_enabled(p))
            set_startup_updates(True,p)
            self.assertTrue(startup_updates_enabled(p))
            set_startup_updates(False,p)
            self.assertFalse(startup_updates_enabled(p))
            p.write_bytes(b'{"check_at_startup":1}')
            self.assertFalse(startup_updates_enabled(p))
            p.write_bytes(b"x"*100)
            self.assertFalse(startup_updates_enabled(p))

    def test_native_check_has_no_download_and_is_nonblocking(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            window=tk.Tk();window.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        selected=choose_release([release()],"0.9.7",SUFFIX)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"prefs.json"
            entered=threading.Event();resume=threading.Event()
            def check():
                entered.set()
                if not resume.wait(3):raise TimeoutError()
                return selected
            with patch.dict(os.environ,{"NEURAFLUX_NO_HISTORY":"1"}),patch("inference_engine.native_studio.update_preference_path",return_value=p),patch("inference_engine.native_studio.check_update",side_effect=check) as metadata,patch("inference_engine.native_studio.download_update") as download,patch("inference_engine.native_studio.open_verified_installer") as install:
                ui=NativeStudio(window)
                try:
                    self.assertFalse(ui.startup_updates.get())
                    ui._startup_update_check();metadata.assert_not_called()
                    ui.settings_menu.invoke("Check releases at startup (GitHub)")
                    self.assertTrue(entered.wait(1))
                    self.assertTrue(ui.update_busy);self.assertTrue(startup_updates_enabled(p))
                    ui.notice.set("Live chat status")
                    resume.set()
                    deadline=time.monotonic()+3
                    while ui.update_busy and time.monotonic()<deadline:window.update();time.sleep(.02)
                    self.assertFalse(ui.update_busy)
                    self.assertEqual(ui.available_update,selected)
                    self.assertEqual(ui.update_status.get(),"v0.9.8 available")
                    self.assertEqual(ui.notice.get(),"Live chat status")
                    metadata.assert_called_once_with();download.assert_not_called();install.assert_not_called()
                    ui.settings_menu.invoke("Check releases at startup (GitHub)")
                    self.assertFalse(startup_updates_enabled(p))
                finally:resume.set();ui.dispose()

    def test_saved_opt_in_checks_once_on_startup(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            window=tk.Tk();window.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"prefs.json";set_startup_updates(True,p)
            with patch.dict(os.environ,{"NEURAFLUX_NO_HISTORY":"1"}),patch("inference_engine.native_studio.update_preference_path",return_value=p),patch("inference_engine.native_studio.check_update",return_value=None) as metadata,patch("inference_engine.native_studio.download_update") as download:
                ui=NativeStudio(window)
                try:
                    deadline=time.monotonic()+2
                    while not metadata.called and time.monotonic()<deadline:window.update();time.sleep(.02)
                    metadata.assert_called_once_with()
                    deadline=time.monotonic()+2
                    while ui.update_busy and time.monotonic()<deadline:window.update();time.sleep(.02)
                    self.assertFalse(ui.update_busy);download.assert_not_called()
                    self.assertEqual(ui.update_status.get(),"Updates")
                finally:ui.dispose()

if __name__=="__main__":unittest.main()
