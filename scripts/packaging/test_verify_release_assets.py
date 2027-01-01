import hashlib,tempfile,unittest
from pathlib import Path
from verify_release_assets import validate

class ReleaseAssets(unittest.TestCase):
    def fixtures(self,root):
        for suffix in ("windows-x64-Setup.exe","linux-x64.tar.gz","ubuntu24.04-amd64.deb"):
            name="Neuraflux-0.9.8-"+suffix
            (root/name).write_bytes(suffix.encode())
            (root/(name+".sha256")).write_bytes((hashlib.sha256(suffix.encode()).hexdigest()+"  "+name+"\r\n").encode())
    def test_exact_package_set_and_windows_checksum_line_endings(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixtures(root)
            self.assertEqual(len(validate(root,"0.9.8")),6)
            (root/"unexpected.txt").touch()
            with self.assertRaises(ValueError):validate(root,"0.9.8")
    def test_corruption_and_wrong_filename(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixtures(root)
            binary=root/"Neuraflux-0.9.8-linux-x64.tar.gz"
            binary.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):validate(root,"0.9.8")
            self.fixtures(root)
            proof=root/(binary.name+".sha256")
            proof.write_text("0"*64+"  ../wrong")
            with self.assertRaises(ValueError):validate(root,"0.9.8")
