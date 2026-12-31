"""Real local CLI/HTTP CPU fixture plus deterministic broker contracts."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import queue
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .continuous_api import BatchRuntime,BatchServer,Broker,TEXT_PATH,CHAT_PATH
from .continuous_batch import ContinuousScheduler,batch_fault_code
from .standalone import MIB,available_ram,parser,validate_options,LocalEngine
from .test_standalone import BACKEND,make_gguf


TOKEN="fixture-batch-token-auth-0123456789"
ARGS=[([1,4,9],6),([4,7,10,3],5),([0,5,8,2],4)]


class BrokerContract(unittest.TestCase):
    def make_broker(self,deadline=.03):
        runtime=SimpleNamespace(engine=SimpleNamespace(cfg=SimpleNamespace(context=16,vocab=64)),
                                args=SimpleNamespace(sha256="b"*64,pending_limit=2,deadline_s=deadline,
                                                     batch_window_ms=0,parallel_slots=2),
                                owner=threading.get_ident())
        return Broker(runtime)

    def test_bounded_admission_and_deadline_includes_queue(self):
        broker=self.make_broker()
        with self.assertRaises(ValueError):broker.enqueue({"tokens":[True],"max_new_tokens":2})
        a=broker.enqueue({"tokens":[1],"max_new_tokens":2})
        b=broker.enqueue({"tokens":[3],"max_new_tokens":2})
        with self.assertRaises(OverflowError):broker.enqueue({"tokens":[5],"max_new_tokens":2})
        self.assertEqual(broker.wait(a),("timeout",None))
        self.assertTrue(a.cancelled)
        # Capacity is not freed by HTTP waiter; only owner releases the slot.
        self.assertEqual(broker.health()["outstanding_requests"],2)
        broker.close(faulted=True);self.assertEqual(broker.wait(b),("engine_error",None))
        self.assertEqual(broker.health()["outstanding_requests"],0)
        self.assertEqual(broker.health()["status"],"faulted")
        with self.assertRaises(RuntimeError):broker.enqueue({"tokens":[2],"max_new_tokens":1})

    def test_fault_categories_do_not_echo_inputs(self):
        self.assertEqual(batch_fault_code(MemoryError("CUDA physical reserve: fixture")), "gpu_reserve")
        self.assertEqual(batch_fault_code(MemoryError("physical host reserve violated")), "host_reserve")
        self.assertEqual(batch_fault_code(RuntimeError("CUDA driver error: private fixture")), "cuda_failure")
        self.assertEqual(batch_fault_code(RuntimeError("private arbitrary user input")), "engine_failure")

    def test_wrong_owner_refused(self):
        broker=self.make_broker();broker.runtime.owner=-1
        with self.assertRaisesRegex(RuntimeError,"owner mismatch"):broker.run()


class ContinuousAPIContract(unittest.TestCase):
    def setUp(self):
        if available_ram()<4352*MIB:self.skipTest("physical host reserve unavailable")
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.model=self.folder/"fixture.gguf";self.sha=make_gguf(self.model)
        self.entry=[sys.executable,"-m","inference_engine.standalone"]
        self.common=["--model",str(self.model),"--sha256",self.sha,"--context","32","--ram-mib","16"]
        self.env=os.environ.copy()
        self.env.update(NEURAFLUX_API_TOKEN=TOKEN,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                        NEURAFLUX_API_HISTORY_DB=str(self.folder/"must-not-persist.sqlite3"),
                        NEURAFLUX_REDIS_URL="")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));self.port=sock.getsockname()[1]
        self.proc=None;self.cwd=BACKEND

    def request(self,method,path,payload=None,*,auth=True,headers=None):
        h={}
        if auth:h["Authorization"]="Bearer "+TOKEN
        if payload is not None:h["Content-Type"]="application/json"
        h.update(headers or {})
        conn=http.client.HTTPConnection("127.0.0.1",self.port,timeout=12)
        try:
            conn.request(method,path,body=json.dumps(payload).encode() if payload is not None else None,headers=h)
            response=conn.getresponse();raw=response.read()
            return response.status,json.loads(raw) if raw else None
        finally:conn.close()

    def start(self):
        self.proc=subprocess.Popen(self.entry+["serve-batch"]+self.common+[
            "--parallel-slots","2","--pending-limit","3","--batch-window-ms","50","--port",str(self.port)],
            cwd=self.cwd,env=self.env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        self.addCleanup(self.stop)
        end=time.monotonic()+15
        while time.monotonic()<end:
            if self.proc.poll() is not None:
                raise AssertionError(self.proc.communicate()[1])
            try:
                status,body=self.request("GET","/health")
                if status==200:return
            except OSError:pass
            time.sleep(.025)
        self.fail("batch readiness not reached")

    def stop(self):
        if self.proc is None:return
        if self.proc.poll() is None:self.proc.terminate()
        try:self.proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:self.proc.kill();self.proc.communicate()

    def serial(self,prompt,count):
        r=subprocess.run(self.entry+["generate"]+self.common+["--batch-prefill","--tokens",json.dumps(prompt),
                         "--max-new-tokens",str(count)],cwd=BACKEND,env=self.env,capture_output=True,text=True,timeout=20)
        self.assertEqual(r.returncode,0,r.stderr);return json.loads(r.stdout)

    def test_real_concurrent_http_exact_isolated_results(self):
        refs=[self.serial(*args) for args in ARGS]
        self.start()
        self.assertEqual(self.request("GET","/health",auth=False)[0],401)
        self.assertEqual(self.request("GET","/health",headers={"Origin":"http://127.0.0.1"})[0],403)
        self.assertEqual(self.request("GET","/health",headers={"Host":"example.com"})[0],403)
        self.assertEqual(self.request("POST","/v1/generate",{"tokens":[1],"max_new_tokens":1})[0],404)
        self.assertEqual(self.request("POST","/v1/chat/completions",{})[0],400)
        self.assertEqual(self.request("POST","/v1/generate-text",{"text":"Hello","max_new_tokens":2})[0],400)
        model=self.request("GET","/v1/models")[1]["data"][0]
        self.assertFalse(model["text_enabled"]);self.assertIsNone(model["chat_template"])
        self.assertEqual(self.request("POST","/v1/batch/generate",{"tokens":[1],"max_new_tokens":1,"cache_session":"a"*32})[0],400)
        self.assertEqual(self.request("POST","/v1/batch/generate",{"tokens":[64],"max_new_tokens":1})[0],400)

        barrier=threading.Barrier(len(ARGS))
        def generate(args):
            barrier.wait(timeout=5);p,n=args
            return self.request("POST","/v1/batch/generate",{"tokens":p,"max_new_tokens":n})
        with ThreadPoolExecutor(max_workers=3) as pool:
            got=list(pool.map(generate,ARGS))
        for (status,result),ref in zip(got,refs):
            self.assertEqual(status,200,result)
            self.assertEqual(result["tokens"],ref["tokens"])
            self.assertEqual(result["logits_sha256"],ref["logits_sha256"])
            self.assertEqual(result["model_sha256"],self.sha)
            self.assertEqual(result["batch_mode"],"continuous")
        health=self.request("GET","/health")[1]
        self.assertEqual(health["outstanding_requests"],0)
        self.assertGreaterEqual(health["max_live_slots_observed"],2)
        self.assertGreater(health["multi_slot_steps"],0,health)
        self.assertEqual(health["scheduled_rows"],sum(len(p)+n-1 for p,n in ARGS))
        # Same request after slot reuse has identical outputs; no session cache.
        a=self.request("POST","/v1/batch/generate",{"tokens":ARGS[0][0],"max_new_tokens":ARGS[0][1]})[1]
        self.assertEqual(a["logits_sha256"],refs[0]["logits_sha256"])
        self.assertFalse((self.folder/"must-not-persist.sqlite3").exists())

    def test_http_overload_and_deadline_do_not_poison_peer(self):
        # Real CPU fixture with deterministic kernel-boundary delay; the
        # first request times out while the later request still has time.
        prompt_a,n_a=ARGS[0];prompt_b,n_b=ARGS[1]
        ref=self.serial(prompt_b,n_b)
        args=parser().parse_args(["serve-batch"]+self.common+[
            "--parallel-slots","2","--pending-limit","2","--batch-window-ms","0","--deadline-s","3"])
        validate_options(args)
        started=threading.Event();release=threading.Event();ready=queue.Queue()
        errors=[];original=ContinuousScheduler.tick
        def delayed(scheduler):
            if not started.is_set():
                started.set()
                if not release.wait(8):raise RuntimeError("fixture gate timeout")
            return original(scheduler)
        def owner():
            try:
                with BatchRuntime(args) as runtime:
                    broker=Broker(runtime)
                    with BatchServer(0,broker,TOKEN) as server:
                        listener=threading.Thread(target=server.serve_forever,daemon=True)
                        listener.start()
                        ready.put((broker,server.server_address[1]))
                        try:broker.run()
                        finally:broker.close();server.shutdown();listener.join()
            except BaseException as exc:errors.append(exc)
        with patch.object(ContinuousScheduler,"tick",delayed):
            t=threading.Thread(target=owner);t.start()
            broker=None
            try:
                broker,self.port=ready.get(timeout=8)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    a=pool.submit(self.request,"POST","/v1/batch/generate",{"tokens":prompt_a,"max_new_tokens":n_a})
                    self.assertTrue(started.wait(5))
                    time.sleep(1.25)
                    b=pool.submit(self.request,"POST","/v1/batch/generate",{"tokens":prompt_b,"max_new_tokens":n_b})
                    until=time.monotonic()+1
                    while broker.health()["outstanding_requests"]<2 and time.monotonic()<until:time.sleep(.01)
                    self.assertEqual(self.request("POST","/v1/batch/generate",{"tokens":[3],"max_new_tokens":1})[0],429)
                    self.assertEqual(a.result(timeout=5)[0],408)
                    release.set()
                    status,result=b.result(timeout=5)
                    self.assertEqual(status,200,result)
                    self.assertEqual(result["logits_sha256"],ref["logits_sha256"])
                    self.assertEqual(result["tokens"],ref["tokens"])
                    self.assertEqual(self.request("GET","/health")[1]["outstanding_requests"],0)
                    self.assertEqual(self.request("GET","/health")[0],200)
            finally:
                release.set()
                if broker:broker.close()
                t.join(timeout=8)
                self.assertFalse(t.is_alive())
                self.assertEqual(errors,[])

    def test_zipapp_contains_live_batch_endpoint(self):
        self.select_fixture(yi=True)
        chat={"model":self.sha,"messages":[{"role":"user","content":"Hello"}],"max_tokens":2}
        chat_ref=self.reference(CHAT_PATH,chat)
        ref=self.serial(*ARGS[0])
        entry=BACKEND.parent/"scripts"/"build_neuraflux_standalone.py"
        archive=self.folder/"neuraflux.pyz"
        built=subprocess.run([sys.executable,str(entry),str(archive)],cwd=self.folder,
                             capture_output=True,text=True,timeout=10)
        self.assertEqual(built.returncode,0,built.stderr)
        with ZipFile(archive) as z:
            self.assertTrue({'inference_engine/continuous_api.py','inference_engine/continuous_batch.py','inference_engine/independent_batch.py'}<=set(z.namelist()))
        self.entry=[sys.executable,str(archive)]
        self.env.pop('PYTHONPATH',None);self.cwd=self.folder
        self.start()
        p,n=ARGS[0]
        status,result=self.request("POST","/v1/batch/generate",{"tokens":p,"max_new_tokens":n})
        self.assertEqual(status,200,result)
        self.assertEqual(result["logits_sha256"],ref["logits_sha256"])
        self.assertEqual(result["tokens"],ref["tokens"])
        status,result=self.request("POST",CHAT_PATH,chat)
        self.assertEqual(status,200,result)
        self.assertEqual(result["choices"],chat_ref["choices"])
        self.assertEqual(result["neuraflux"]["logits_sha256"],chat_ref["neuraflux"]["logits_sha256"])

    def select_fixture(self,*,yi=False):
        self.model=self.folder/("yi.gguf" if yi else "plain.gguf")
        self.sha=make_gguf(self.model,text_vocab=True,yi_chat=yi)
        self.common=["--model",str(self.model),"--sha256",self.sha,
                     "--context","128" if yi else "32","--ram-mib","16"]

    def reference(self,route,payload):
        args=parser().parse_args(["serve"]+self.common+["--batch-prefill"])
        validate_options(args)
        with LocalEngine(args) as runtime:
            return runtime.chat_completions(payload) if route==CHAT_PATH else runtime.generate_text(payload)

    def test_plain_text_supported_chat_template_unrecognized(self):
        self.select_fixture()
        payload={"text":"Hello","max_new_tokens":3}
        ref=self.reference(TEXT_PATH,payload)
        self.start()
        self.assertEqual(self.request("GET","/v1/models",auth=False)[0],401)
        model=self.request("GET","/v1/models")[1]["data"][0]
        self.assertEqual(model["id"],self.sha);self.assertTrue(model["text_enabled"])
        self.assertIsNone(model["chat_template"])
        status,result=self.request("POST",TEXT_PATH,payload)
        self.assertEqual(status,200,result)
        for key in ("tokens","logits_sha256","text","stop_reason","prompt_token_count"):
            self.assertEqual(result[key],ref[key])
        self.assertEqual(self.request("POST",CHAT_PATH,{"messages":[{"role":"user","content":"Hello"}],"max_tokens":2})[0],400)
        for bad in ({"text":"","max_new_tokens":2},{"text":"Hello","max_new_tokens":0},
                    {"text":"Hello","max_new_tokens":2,"cache_session":"a"*32},
                    {"text":"x"*8193,"max_new_tokens":1},
                    {"text":"x"*100,"max_new_tokens":1}):
            self.assertEqual(self.request("POST",TEXT_PATH,bad)[0],400)
        self.assertGreater(self.request("GET","/health")[1]["tokenizer_reserved_bytes"],0)

    def test_recognized_yi_mixed_concurrent_http_exact(self):
        self.select_fixture(yi=True)
        a=(CHAT_PATH,{"model":self.sha,"messages":[{"role":"user","content":"Hello"}],"max_tokens":3,
                     "stream":False,"temperature":0,"top_p":1,"n":1})
        b=(TEXT_PATH,{"text":"Goodbye","max_new_tokens":4})
        c=(CHAT_PATH,{"model":self.sha,"messages":[{"role":"system","content":"Be brief."},
                     {"role":"user","content":"Hello"},{"role":"assistant","content":"Hi."},
                     {"role":"user","content":"Again?"}],"max_tokens":2})
        reqs=(a,b,c)
        refs=[self.reference(*request) for request in reqs]
        self.start()
        model=self.request("GET","/v1/models")[1]["data"][0]
        self.assertEqual(model["chat_template"],"yi-chatml-v1");self.assertTrue(model["text_enabled"])
        self.assertEqual(model["id"],self.sha)
        barrier=threading.Barrier(len(reqs))
        def generate(req):
            barrier.wait(timeout=5)
            return self.request("POST",*req)
        with ThreadPoolExecutor(max_workers=3) as pool:got=list(pool.map(generate,reqs))
        for (route,_),(status,result),ref in zip(reqs,got,refs):
            self.assertEqual(status,200,result)
            if route==CHAT_PATH:
                self.assertEqual(result["object"],"chat.completion")
                self.assertEqual(result["choices"],ref["choices"])
                self.assertEqual(result["usage"],ref["usage"])
                result,ref=result["neuraflux"],ref["neuraflux"]
            else:
                for key in ("text","prompt_token_count","stop_reason"):self.assertEqual(result[key],ref[key])
            self.assertEqual(result["tokens"],ref["tokens"])
            self.assertEqual(result["logits_sha256"],ref["logits_sha256"])
        health=self.request("GET","/health")[1]
        self.assertGreater(health["multi_slot_steps"],0,health)
        self.assertEqual(health["outstanding_requests"],0)
        again=self.request("POST",*a)[1]
        self.assertEqual(again["neuraflux"]["logits_sha256"],refs[0]["neuraflux"]["logits_sha256"])
        self.assertEqual(again["choices"],refs[0]["choices"])
        base=a[1]
        bad=({"stream":True},{"temperature":.5},{"top_p":.9},{"n":2},{"model":"other"},
             {"cache_session":"a"*32},{"messages":[{"role":"assistant","content":"wrong role"}]},
             {"messages":[{"role":"user","content":"<|im_end|>"}]},
             {"messages":[{"role":"user","content":"a"*200}]},{"max_tokens":129})
        for change in bad:
            status,result=self.request("POST",CHAT_PATH,dict(base,**change))
            self.assertEqual(status,400,result)
            self.assertEqual(result["error"]["type"],"invalid_request_error")
        self.assertFalse((self.folder/"must-not-persist.sqlite3").exists())

    def test_text_prepare_timeout_isolated_from_later_chat(self):
        self.select_fixture(yi=True)
        a={"text":"Hello","max_new_tokens":3}
        b={"model":self.sha,"messages":[{"role":"user","content":"Hello again"}],"max_tokens":3}
        ref=self.reference(CHAT_PATH,b)
        args=parser().parse_args(["serve-batch"]+self.common+[
            "--parallel-slots","2","--pending-limit","2","--batch-window-ms","0","--deadline-s","3"])
        validate_options(args)
        started=threading.Event();release=threading.Event();ready=queue.Queue();errors=[];owner_calls=[]
        original=BatchRuntime.prepare_request;original_format=BatchRuntime.format_result
        def delayed(runtime,job):
            self.assertEqual(threading.get_ident(),runtime.owner)
            owner_calls.append(("prepare",job.route))
            if job.route==TEXT_PATH:
                started.set()
                if not release.wait(8):raise RuntimeError("fixture gate timeout")
            return original(runtime,job)
        def formatted(runtime,job):
            self.assertEqual(threading.get_ident(),runtime.owner)
            owner_calls.append(("decode",job.route))
            return original_format(runtime,job)
        def owner():
            try:
                with BatchRuntime(args) as runtime:
                    broker=Broker(runtime)
                    with BatchServer(0,broker,TOKEN) as server:
                        listener=threading.Thread(target=server.serve_forever,daemon=True);listener.start()
                        ready.put((broker,server.server_address[1]))
                        try:broker.run()
                        finally:broker.close();server.shutdown();listener.join()
            except BaseException as exc:errors.append(exc)
        with patch.object(BatchRuntime,"prepare_request",delayed),patch.object(BatchRuntime,"format_result",formatted):
            t=threading.Thread(target=owner);t.start();broker=None
            try:
                broker,self.port=ready.get(timeout=8)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first=pool.submit(self.request,"POST",TEXT_PATH,a)
                    self.assertTrue(started.wait(5))
                    time.sleep(1.25)
                    second=pool.submit(self.request,"POST",CHAT_PATH,b)
                    until=time.monotonic()+1
                    while broker.health()["outstanding_requests"]<2 and time.monotonic()<until:time.sleep(.01)
                    self.assertEqual(broker.health()["outstanding_requests"],2)
                    self.assertEqual(first.result(timeout=5)[0],408)
                    release.set()
                    status,result=second.result(timeout=5)
                    self.assertEqual(status,200,result)
                    self.assertEqual(result["choices"],ref["choices"])
                    self.assertEqual(result["neuraflux"]["logits_sha256"],ref["neuraflux"]["logits_sha256"])
                    self.assertEqual(owner_calls,[("prepare",TEXT_PATH),("prepare",CHAT_PATH),("decode",CHAT_PATH)])
                    health=self.request("GET","/health")[1]
                    self.assertEqual(health["scheduled_rows"],result["usage"]["prompt_tokens"]+result["usage"]["completion_tokens"]-1)
                    self.assertEqual(health["outstanding_requests"],0)
            finally:
                release.set()
                if broker:broker.close()
                t.join(timeout=8);self.assertFalse(t.is_alive());self.assertEqual(errors,[])

    def test_invalid_cli_limits_and_unsupported_options(self):
        for flags in (["--parallel-slots","1"],["--pending-limit","1"],
                      ["--batch-window-ms","51"],["--batch-prefill","--prefix-cache"],["--prefer-pinned-io"],["--pinned-io"]):
            result=subprocess.run(self.entry+["serve-batch"]+self.common+flags,cwd=BACKEND,env=self.env,
                                  capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stderr)


if __name__=="__main__":unittest.main()
