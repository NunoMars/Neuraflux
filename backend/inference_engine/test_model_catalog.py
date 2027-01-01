import tempfile,unittest
from pathlib import Path
from .model_catalog import scan_folder
from .standalone import MIB
from .test_standalone import make_gguf

class ModelCatalogTests(unittest.TestCase):
    def test_only_selected_folder_and_compatibility(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);good=root/'a.gguf';make_gguf(good);(root/'b.gguf').write_bytes(b'bad');(root/'ignored.txt').write_text('x');sub=root/'nested';sub.mkdir();make_gguf(sub/'not-scanned.gguf')
            args=dict(available_bytes=10000*MIB,gpu_info=(0,'CPU'),nvrtc_path='')
            rows,truncated=scan_folder(root,**args)
            self.assertFalse(truncated);self.assertEqual([r.path.name for r in rows],['a.gguf','b.gguf'])
            self.assertEqual(rows[0].status,'Estimated fit');self.assertEqual(rows[0].architecture,'llama');self.assertEqual(rows[0].disk_mib,0);self.assertGreater(rows[0].ram_mib,0)
            self.assertEqual(rows[1].status,'Unsupported or invalid')
            limited,more=scan_folder(root,limit=1,**args);self.assertTrue(more);self.assertEqual(len(limited),1)
    def test_low_memory_is_not_invalid_model(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.gguf';make_gguf(p)
            rows,_=scan_folder(Path(d),available_bytes=4096*MIB,gpu_info=(0,'CPU'),nvrtc_path='')
            self.assertEqual(rows[0].status,'Not enough memory');self.assertEqual(rows[0].architecture,'llama')
import os,time
from unittest.mock import patch

class ModelCatalogDialogTests(unittest.TestCase):
    def test_native_model_library_entry_point(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            root=tk.Tk();root.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'NEURAFLUX_NO_HISTORY':'1'}),patch('inference_engine.model_catalog.probe_gpu',return_value=(0,'CPU fixture')),patch('inference_engine.model_catalog.installed_nvrtc',return_value=''),patch('inference_engine.model_catalog.available_ram',return_value=10000*MIB),patch('tkinter.filedialog.askdirectory',return_value=d):
            good=Path(d)/'a.gguf';make_gguf(good);(Path(d)/'b.gguf').write_bytes(b'bad')
            ui=NativeStudio(root)
            try:
                ui.library_button.invoke();dialog=ui.catalog_dialog;self.assertIsNotNone(dialog)
                dialog.browse.invoke();limit=time.monotonic()+8
                while dialog.busy and time.monotonic()<limit:root.update();time.sleep(.02)
                self.assertFalse(dialog.busy);self.assertEqual(len(dialog.tree.get_children()),2)
                dialog.tree.selection_set('1');dialog.selection();self.assertEqual(str(dialog.load['state']),'disabled')
                dialog.tree.selection_set('0');dialog.selection();self.assertEqual(str(dialog.load['state']),'normal')
                with patch.object(ui,'_load_model_file') as load:
                    dialog.load.invoke();load.assert_called_once_with(str(good.resolve()))
                self.assertIsNone(ui.catalog_dialog)
            finally:ui.dispose()

