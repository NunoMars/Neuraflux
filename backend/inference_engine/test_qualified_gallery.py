import hashlib,io,os,tempfile,threading,time,unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
from .qualified_models import QUALIFIED_MODELS,download_qualified,_allowed_url,DISK_RESERVE,cleanup_stale_transfers,_LEASE_MAGIC,_lock_lease

class Reply(io.BytesIO):
    status=200
    def __init__(self,data,length=None):super().__init__(data);self.headers={'Content-Length':str(len(data) if length is None else length)}
    def geturl(self):return 'https://cas-bridge.xethub.hf.co/pinned'

class QualifiedDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
        self.raw=b'invented GGUF bytes, not a real model';self.model=replace(QUALIFIED_MODELS[0],filename='fixture.gguf',size=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())
        self.p=patch('inference_engine.qualified_models.QUALIFIED_MODELS',(self.model,));self.p.start();self.addCleanup(self.p.stop)
        self.disk=patch('inference_engine.qualified_models.shutil.disk_usage',return_value=SimpleNamespace(free=DISK_RESERVE+10**8));self.disk.start();self.addCleanup(self.disk.stop)
    def test_exact_download_and_verified_reuse(self):
        opener=Mock(return_value=Reply(self.raw));path=download_qualified(self.model,self.folder,opener=opener)
        self.assertEqual(path.read_bytes(),self.raw);self.assertEqual(list(self.folder.iterdir()),[path]);opener.assert_called_once_with(self.model.url)
        other=Mock(side_effect=AssertionError('network not needed'));self.assertEqual(download_qualified(self.model,self.folder,opener=other),path);other.assert_not_called()
        path.write_bytes(b'X'*len(self.raw));self.assertRaises(ValueError,download_qualified,self.model,self.folder,opener=other);self.assertEqual(path.read_bytes(),b'X'*len(self.raw))
    def test_no_overwrite_even_when_destination_appears(self):
        dest=self.folder/self.model.filename
        def progress(done,total,label):
            if done==total:dest.write_bytes(b"other file")
        with self.assertRaises(ValueError):download_qualified(self.model,self.folder,progress=progress,opener=lambda _:Reply(self.raw))
        self.assertEqual(dest.read_bytes(),b"other file");self.assertEqual(list(self.folder.iterdir()),[dest])
    def test_concurrent_verified_destination_reused(self):
        dest=self.folder/self.model.filename
        def progress(done,total,label):
            if done==total:dest.write_bytes(self.raw)
        self.assertEqual(download_qualified(self.model,self.folder,progress=progress,opener=lambda _:Reply(self.raw)),dest)
        self.assertEqual(list(self.folder.iterdir()),[dest]);self.assertEqual(dest.read_bytes(),self.raw)
    def test_cleanup_only_stale_unlocked_marked_partials(self):
        stale=self.folder/'.neuraflux-model-abcdefgh.part';lease=stale.with_suffix('.lease')
        stale.write_bytes(b'old');lease.write_bytes(_LEASE_MAGIC);old=time.time()-90000;os.utime(stale,(old,old));os.utime(lease,(old,old))
        unknown=self.folder/'.neuraflux-model-ijklmnop.part';unknown.write_bytes(b'user');os.utime(unknown,(old,old))
        active=self.folder/'.neuraflux-model-qrstuvwx.part';active.write_bytes(b'partial');active_lease=active.with_suffix('.lease');active_lease.write_bytes(_LEASE_MAGIC);os.utime(active,(old,old));os.utime(active_lease,(old,old))
        with active_lease.open('r+b') as handle:
            _lock_lease(handle);self.assertEqual(cleanup_stale_transfers(self.folder),1);self.assertTrue(active.exists())
        self.assertFalse(stale.exists());self.assertFalse(lease.exists());self.assertEqual(unknown.read_bytes(),b'user')
    def test_bad_reply_no_publication(self):
        for data,length in ((b'X'*len(self.raw),None),(self.raw[:-1],len(self.raw)),(self.raw+b'X',len(self.raw)),(self.raw,len(self.raw)+1)):
            with self.assertRaises(ValueError):download_qualified(self.model,self.folder,opener=lambda _:Reply(data,length))
            self.assertEqual(list(self.folder.iterdir()),[])
    def test_cancel_and_disk_reserve(self):
        flag=threading.Event()
        def progress(*args):flag.set()
        with self.assertRaises(InterruptedError):download_qualified(self.model,self.folder,cancel=flag,progress=progress,opener=lambda _:Reply(self.raw))
        self.assertEqual(list(self.folder.iterdir()),[])
        with patch('inference_engine.qualified_models.shutil.disk_usage',return_value=SimpleNamespace(free=DISK_RESERVE)):
            opener=Mock()
            with self.assertRaises(MemoryError):download_qualified(self.model,self.folder,opener=opener)
            opener.assert_not_called()
    def test_origin_gate(self):
        self.assertEqual(_allowed_url(self.model.url),self.model.url)
        for url in ('http://huggingface.co/path','https://huggingface.co.evil.example/a','https://user@huggingface.co/path','https://huggingface.co:444/a','https://127.0.0.1/a'):
            with self.assertRaises(ValueError):_allowed_url(url)

class GalleryWidgetTests(unittest.TestCase):
    def test_explicit_download_and_expected_sha(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            root=tk.Tk();root.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'NEURAFLUX_NO_HISTORY':'1','LOCALAPPDATA':d}),patch('tkinter.filedialog.askdirectory',return_value=d),patch('tkinter.messagebox.askyesno',side_effect=[False,True]) as consent,patch('inference_engine.auto_profile.probe_gpu',return_value=(0,'CPU fixture')):
            ui=NativeStudio(root)
            try:
                ui.qualified_button.invoke();dialog=ui.gallery_dialog;self.assertIsNotNone(dialog);self.assertEqual(len(dialog.tree.get_children()),5)
                self.assertEqual(str(dialog.download_button['state']),'disabled');dialog.tree.selection_set('0');dialog.selection();self.assertEqual(str(dialog.download_button['state']),'normal');m=QUALIFIED_MODELS[0]
                with patch('inference_engine.qualified_gallery.download_qualified',return_value=Path(d)/m.filename) as download,patch.object(ui,'prepare_load') as prepare:
                    download.assert_not_called();dialog.download_button.invoke();consent.assert_called_once();download.assert_not_called();dialog.download_button.invoke();self.assertEqual(consent.call_count,2);end=time.monotonic()+8
                    while ui.gallery_dialog is not None and time.monotonic()<end:root.update();time.sleep(.02)
                    self.assertIsNone(ui.gallery_dialog);download.assert_called_once();prepare.assert_called_once();self.assertEqual(ui.sha.get(),m.sha256);self.assertEqual(ui.model.get(),str(Path(d)/m.filename));self.assertFalse(ui.manual.get())
            finally:ui.dispose()

    def test_real_loader_refuses_tampered_expected_sha(self):
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            from .test_standalone import make_gguf
            root=tk.Tk();root.withdraw()
        except Exception as exc:self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'NEURAFLUX_NO_HISTORY':'1','LOCALAPPDATA':d}),patch('inference_engine.auto_profile.probe_gpu',return_value=(0,'CPU fixture')),patch('inference_engine.auto_profile.installed_nvrtc',return_value=''):
            path=Path(d)/'fixture.gguf';make_gguf(path);ui=NativeStudio(root)
            try:
                ui._load_verified_model_file(str(path),'0'*64);end=time.monotonic()+8
                while ui.preparing and time.monotonic()<end:root.update();time.sleep(.02)
                self.assertFalse(ui.preparing);self.assertIsNone(ui.proc);self.assertIsNone(ui.info);self.assertIn('checksum',ui.notice.get().lower())
            finally:ui.dispose()
