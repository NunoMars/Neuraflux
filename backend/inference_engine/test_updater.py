import hashlib,io,json,os,tempfile,unittest,tomllib
from unittest.mock import patch
from pathlib import Path
from inference_engine import __version__
from inference_engine.updater import API,REPO,check_update,choose_release,download_update,verify_file,open_verified_installer,Update,ReleaseRedirect,platform_suffix

ASSET=b'synthetic package bytes only';SHA=hashlib.sha256(ASSET).hexdigest();TAG='v0.9.8';SUFFIX='windows-x64-Setup.exe';NAME='Neuraflux-0.9.8-'+SUFFIX;URL=f'https://github.com/{REPO}/releases/download/{TAG}/{NAME}'
def release(tag=TAG,draft=False):
    n=f'Neuraflux-{tag[1:]}-{SUFFIX}';u=f'https://github.com/{REPO}/releases/download/{tag}/{n}'
    return {'tag_name':tag,'draft':draft,'prerelease':True,'assets':[{'name':n,'state':'uploaded','browser_download_url':u,'size':len(ASSET),'digest':'sha256:'+SHA},{'name':n+'.sha256','state':'uploaded','browser_download_url':u+'.sha256','size':len(SHA+'  '+n+'\n')}]}
class FakeResponse(io.BytesIO):
    def __init__(self,data,url):super().__init__(data);self.url=url
    def geturl(self):return self.url

def fake(mapping):
    def opener(url):
        data=mapping[url]
        if isinstance(data,tuple):return FakeResponse(*data)
        return FakeResponse(data,url)
    return opener

class UpdaterTest(unittest.TestCase):
    def test_version_selection_no_downgrade(self):
        selected=choose_release([release('v0.9.6'),release('v0.9.99',True),release()], '0.9.7', SUFFIX)
        self.assertEqual(selected.tag,TAG);self.assertEqual(selected.sha256,SHA);self.assertTrue(selected.prerelease)
        self.assertIsNone(choose_release([release('v0.9.6')],'0.9.7',SUFFIX))
        self.assertEqual(__version__,tomllib.loads((Path(__file__).resolve().parents[2]/'pyproject.toml').read_text(encoding='utf-8'))['project']['version'])
    def test_verified_download_and_existing_file(self):
        u=check_update(current='0.9.7',suffix=SUFFIX,opener=fake({API:json.dumps([release()]).encode()}))
        opener=fake({URL+'.sha256':(SHA+'  '+NAME+'\n').encode(),URL:(ASSET,'https://release-assets.githubusercontent.com/fixture')})
        with tempfile.TemporaryDirectory() as td:
            path=download_update(u,td,opener=opener);self.assertEqual(path.read_bytes(),ASSET);self.assertEqual(verify_file(path,u),path)
            self.assertEqual(download_update(u,td,opener=opener),path)
            path.write_bytes(b'wrong existing file');before=path.read_bytes()
            with self.assertRaises(ValueError):download_update(u,td,opener=opener)
            self.assertEqual(path.read_bytes(),before)
    def test_wrong_digest_or_length_never_commits(self):
        u=choose_release([release()],'0.9.7',SUFFIX)
        for side,data in [(b'0'*64+b'  '+NAME.encode(),ASSET),((SHA+'  '+NAME).encode(),b'x'*len(ASSET)),((SHA+'  '+NAME).encode(),ASSET+b'x')]:
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):download_update(u,td,opener=fake({URL+'.sha256':side,URL:data}))
                self.assertEqual(list(Path(td).iterdir()),[])
    def test_reject_untrusted_redirect_and_forged_asset(self):
        u=choose_release([release()],'0.9.7',SUFFIX)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):download_update(u,td,opener=fake({URL+'.sha256':(SHA+'  '+NAME).encode(),URL:(ASSET,'https://example.com/fixture')}))
            self.assertEqual(list(Path(td).iterdir()),[])
        bad=release();bad['assets'][0]['browser_download_url']='https://example.com/evil.exe'
        with self.assertRaises(ValueError):choose_release([bad],'0.9.7',SUFFIX)
        bad=release();bad['assets'][0]['digest']=None
        with self.assertRaises(ValueError):choose_release([bad],'0.9.7',SUFFIX)
    @unittest.skipUnless(os.name=="nt","Windows native installer handoff")
    def test_installer_handoff_exact_hash_and_no_shell(self):
        u=choose_release([release()],'0.9.7',SUFFIX)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/NAME;p.write_bytes(ASSET)
            with patch("inference_engine.updater.os.startfile") as launch:
                open_verified_installer(p,u);launch.assert_called_once_with(str(p.absolute()),"open")
                p.write_bytes(b"x"*len(ASSET))
                with self.assertRaises(ValueError):open_verified_installer(p,u)
                self.assertEqual(launch.call_count,1)
    def test_metadata_limit(self):
        with self.assertRaises(ValueError):check_update(current='0.9.7',suffix=SUFFIX,opener=fake({API:b'a'*(2*1024**2+1)}))

if __name__=='__main__':unittest.main()
