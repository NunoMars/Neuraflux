import http.client,json,os,secrets,subprocess,tempfile,threading,unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from .desktop_launcher import launch_command,parse_ready,local_api,local_stream
from .local_auth import stream_frame_proof
from .test_standalone import BACKEND,make_gguf
from .standalone import MIB,available_ram

TOKEN = secrets.token_urlsafe(32)  # ephemeral loopback test fixture
class DesktopStreaming(unittest.TestCase):
    def test_private_verified_lookup(self):
        self._private_stream_parity(True)

    def test_private_adaptive_verified_lookup(self):
        self._private_stream_parity(True,adaptive=True)

    def test_real_private_stream_parity_and_public_refusal(self):
        self._private_stream_parity(False)

    def _private_stream_parity(self,lookup,adaptive=False):
        if available_ram()<4352*MIB:self.skipTest("physical reserve unavailable")
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"synthetic.gguf";sha=make_gguf(model,yi_chat=True)
            cmd=launch_command(model,sha,128,32,port=0,desktop_private=True,verified_stream_lookup=lookup,prefill_block=8 if adaptive else 4,adaptive_stream_lookup=adaptive,retain_generated_prefix=adaptive)
            child=subprocess.Popen(cmd,cwd=BACKEND,env=dict(os.environ,NEURAFLUX_API_TOKEN=TOKEN),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                port=parse_ready(child.stdout.readline(4096),child.pid,sha)
                frames=[];payload={"tokens":[1,2],"max_new_tokens":4}
                normal=local_api(port,TOKEN,"/v1/generate",payload,private=True)
                actual=local_stream(port,TOKEN,"/v1/generate",payload,lambda n,text:frames.append((n,text)))
                self.assertEqual(normal["tokens"],actual["tokens"]);self.assertEqual(normal["logits_sha256"],actual["logits_sha256"])
                self.assertEqual([x[0] for x in frames],[1,2,3,4]);self.assertEqual(json.loads(frames[-1][1]),actual["tokens"])
                seen=[];q={"messages":[{"role":"user","content":"Hello"}],"max_tokens":3,"stream":False}
                ref=local_api(port,TOKEN,"/v1/chat/completions",q,private=True)
                ans=local_stream(port,TOKEN,"/v1/chat/completions",q,lambda n,text:seen.append((n,text)))
                self.assertEqual(ref["neuraflux"]["logits_sha256"],ans["neuraflux"]["logits_sha256"]);self.assertEqual(seen[-1][1],ans["choices"][0]["message"]["content"])
                con=http.client.HTTPConnection("127.0.0.1",port,timeout=5)
                con.request("POST","/desktop/stream",body=json.dumps({"route":"/v1/generate","payload":payload}),headers={"Authorization":"Bearer "+TOKEN,"Content-Type":"application/json"})
                r=con.getresponse();self.assertEqual(r.status,403);r.read();con.close()
            finally:
                child.stdin.close()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=5)
                child.stdout.close();child.stderr.close()
    def test_tampered_and_reordered_frames_refused_before_display(self):
        for wrong_seq in (0,1):
            received=[]
            class Fake(BaseHTTPRequestHandler):
                def log_message(self,*a):pass
                def do_POST(self):
                    raw=self.rfile.read(int(self.headers["Content-Length"]))
                    auth=self.headers["Authorization"];received.append(auth)
                    nonce=auth.split(" ",1)[1].split(":")[1]
                    frame={"kind":"token","count":1,"text":"not trusted"}
                    sign=stream_frame_proof(TOKEN,nonce,wrong_seq,frame)
                    if wrong_seq==0:frame["text"]="tampered"
                    self.send_response(200);self.send_header("Content-Type","application/x-ndjson");self.end_headers()
                    self.wfile.write(json.dumps({"seq":wrong_seq,"frame":frame,"proof":sign}).encode()+b"\n")
            with HTTPServer(("127.0.0.1",0),Fake) as server:
                worker=threading.Thread(target=server.handle_request);worker.start()
                display=[]
                with self.assertRaises(RuntimeError):local_stream(server.server_port,TOKEN,"/v1/generate",{"tokens":[1],"max_new_tokens":1},lambda *args:display.append(args))
                worker.join(5)
                self.assertFalse(display);self.assertNotIn(TOKEN,received[0])
if __name__=="__main__":unittest.main()
