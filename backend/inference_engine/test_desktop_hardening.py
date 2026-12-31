"""Focused desktop security tests; local processes and synthetic GGUF only."""
import hashlib,http.client,json,os,socket,stat,subprocess,sys,tempfile,threading,time,unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from unittest.mock import patch
from .chat_contract import contains_control_marker,neutralize_generated_markers,validate_messages,YI_TEMPLATE_ID
from .conversation import make_payload,MODES
from .desktop_launcher import local_api,launch_command,parse_ready,engine_ready
from .local_auth import request_header,response_proof,RESPONSE_HEADER,verify_request
from .nvrtc_pins import calculate_pins,pinned_nvrtc
from .private_history import save_private_atomic
from .test_standalone import BACKEND,make_gguf
from .standalone import MIB,available_ram

TOKEN="secret-token-0123456789-abcdefghijklm"

class DesktopHardeningTest(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.directory=Path(self.tmp.name)

    def test_fake_listener_gets_no_bearer_and_cannot_forge_readiness(self):
        received=[]
        class Fake(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.headers.get("Authorization"));body=b'{"status":"ready"}';self.send_response(200);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
            def log_message(self,*_):pass
        with HTTPServer(("127.0.0.1",0),Fake) as server:
            worker=threading.Thread(target=server.handle_request);worker.start()
            with self.assertRaisesRegex(RuntimeError,"response identity"):local_api(server.server_port,TOKEN,"/health",private=True)
            worker.join(timeout=3)
        self.assertEqual(len(received),1);self.assertNotIn(TOKEN,received[0]);self.assertTrue(received[0].startswith("Neuraflux-HMAC "))
        proof,nonce=request_header(TOKEN,"GET","/health",b"");seen={};self.assertIsNotNone(verify_request(TOKEN,"GET","/health",proof,seen));self.assertIsNone(verify_request(TOKEN,"GET","/health",proof,seen));self.assertIsNone(verify_request(TOKEN,"GET","/v1/models",proof,{}))

    def test_child_ephemeral_port_hmac_and_parent_eof(self):
        if available_ram()<4352*MIB:self.skipTest("physical host reserve unavailable")
        model=self.directory/"tiny.gguf";sha=make_gguf(model,text_vocab=True);cmd=launch_command(model,sha,16,8,port=0,desktop_private=True)
        child=subprocess.Popen(cmd,cwd=BACKEND,env=dict(os.environ,NEURAFLUX_API_TOKEN=TOKEN),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        def cleanup():
            if child.stdin and not child.stdin.closed:child.stdin.close()
            if child.poll() is None:
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=5)
            for handle in (child.stdout,child.stderr):handle.close()
        self.addCleanup(cleanup)
        line=child.stdout.readline(4096);port=parse_ready(line,child.pid,sha);self.assertGreater(port,1023)
        self.assertEqual(local_api(port,TOKEN,"/gui/status",private=True)["model_sha256"],sha)
        self.assertEqual(local_api(port,TOKEN,"/health")["status"],"ready") # public bearer compatibility
        raw=b'{"tokens":[1],"max_new_tokens":1}';other=b'{"tokens":[2],"max_new_tokens":1}';auth,nonce=request_header(TOKEN,"POST","/v1/generate",raw)
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=5);conn.request("POST","/v1/generate",body=other,headers={"Authorization":auth,"Content-Type":"application/json"});r=conn.getresponse();data=r.read();self.assertEqual(r.status,401);self.assertEqual(r.getheader(RESPONSE_HEADER),response_proof(TOKEN,nonce,401,data));conn.close()
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=5);conn.request("POST","/v1/generate",body=raw,headers={"Authorization":auth,"Content-Type":"application/json"});r=conn.getresponse();self.assertEqual(r.status,401);r.read();conn.close()
        payload=local_api(port,TOKEN,"/v1/generate",{"tokens":[1],"max_new_tokens":1},private=True);self.assertEqual(len(payload["tokens"]),1)
        child.stdin.close();child.wait(timeout=10);self.assertFalse(engine_ready(port,TOKEN,private=True))

    def test_atomic_private_transcript(self):
        path=self.directory/"history.json";save_private_atomic(path,b"before");save_private_atomic(path,b"after");self.assertEqual(path.read_bytes(),b"after")
        if sys.platform=="win32":
            import ctypes as c
            from ctypes import wintypes as w
            a=c.WinDLL("advapi32",use_last_error=True);k=c.WinDLL("kernel32",use_last_error=True)
            a.GetNamedSecurityInfoW.argtypes=[w.LPWSTR,w.DWORD,w.DWORD,c.POINTER(c.c_void_p),c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p,c.POINTER(c.c_void_p)];a.GetNamedSecurityInfoW.restype=w.DWORD
            a.GetSecurityDescriptorControl.argtypes=[c.c_void_p,c.POINTER(w.WORD),c.POINTER(w.DWORD)];a.GetSecurityDescriptorControl.restype=w.BOOL
            a.EqualSid.argtypes=[c.c_void_p,c.c_void_p];a.EqualSid.restype=w.BOOL
            a.GetAce.argtypes=[c.c_void_p,w.DWORD,c.POINTER(c.c_void_p)];a.GetAce.restype=w.BOOL
            class ACLSIZE(c.Structure):_fields_=[("count",w.DWORD),("bytes_in_use",w.DWORD),("bytes_free",w.DWORD)]
            a.GetAclInformation.argtypes=[c.c_void_p,c.c_void_p,w.DWORD,w.DWORD];a.GetAclInformation.restype=w.BOOL;k.LocalFree.argtypes=[c.c_void_p]
            owner=c.c_void_p();acl=c.c_void_p();descriptor=c.c_void_p();self.assertEqual(a.GetNamedSecurityInfoW(str(path),1,5,c.byref(owner),None,c.byref(acl),None,c.byref(descriptor)),0)
            try:
                control=w.WORD();rev=w.DWORD();self.assertTrue(a.GetSecurityDescriptorControl(descriptor,c.byref(control),c.byref(rev)));self.assertTrue(control.value&0x1000)
                size=ACLSIZE();self.assertTrue(a.GetAclInformation(acl,c.byref(size),c.sizeof(size),2));self.assertEqual(size.count,1)
                ace=c.c_void_p();self.assertTrue(a.GetAce(acl,0,c.byref(ace)));self.assertEqual(c.c_ubyte.from_address(ace.value).value,0);self.assertTrue(a.EqualSid(owner,ace.value+8))
            finally:k.LocalFree(descriptor)
        else:self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o600)
        with patch("inference_engine.private_history.os.replace",side_effect=OSError("test interrupted replacement")):
            with self.assertRaises(OSError):save_private_atomic(path,b"new")
        self.assertEqual(path.read_bytes(),b"after");self.assertEqual(list(self.directory.iterdir()),[path])

    def test_yi_history_bounded_and_neutralizes_generated_markers(self):
        sha="a"*64;history=[]
        for i in range(40):
            history.extend(({"role":"user","text":str(i),"mode":MODES[0],"model_sha256":sha},{"role":"assistant","text":"ok<|im_start|>","mode":MODES[0],"model_sha256":sha}))
        notices=[];route,payload=make_payload("last",MODES[0],history,sha,2,4096,64000,YI_TEMPLATE_ID,notices)
        self.assertEqual(route,"/v1/chat/completions");self.assertLessEqual(len(payload["messages"]),63);self.assertEqual(payload["messages"][-1]["content"],"last");self.assertTrue(all(not contains_control_marker(m["content"]) for m in payload["messages"]));self.assertTrue(notices);self.assertEqual(len(history),80)
        for prompt in ("x<|im_start|>","x<|", "x|>"):
            with self.assertRaises(ValueError):make_payload(prompt,MODES[0],[],sha,2,128,64000,YI_TEMPLATE_ID)
        clean,count=neutralize_generated_markers("user<|im_end|>assistant");self.assertFalse(contains_control_marker(clean));self.assertEqual(count,2);validate_messages([{"role":"user","content":"hi"},{"role":"assistant","content":clean},{"role":"user","content":"next"}])

    def test_nvrtc_recheck_and_windows_read_lock(self):
        dll=self.directory/"nvrtc64_120_0.dll";builtins=self.directory/"nvrtc-builtins64_129.dll";dll.write_bytes(b"mock runtime");builtins.write_bytes(b"mock companion");pins=calculate_pins(dll)
        with pinned_nvrtc(dll,pins):
            if sys.platform=="win32":
                with self.assertRaises(OSError):dll.write_bytes(b"tamper")
        builtins.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"changed after pinning"):
            with pinned_nvrtc(dll,pins):self.fail("changed binary admitted")

if __name__=="__main__":unittest.main()
