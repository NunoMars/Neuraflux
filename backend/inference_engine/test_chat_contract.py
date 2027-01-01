"""Exact template contract tests, native routing and actual local CPU API."""
import hashlib,json,os,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from .chat_contract import YI_TEMPLATE_SHA256,YI_TEMPLATE_ID,detect_template,render_yi,encode_yi,validate_messages
from .conversation import MODES,make_payload,validate_history,format_metric
from .auto_profile import auto_profile
from .desktop_launcher import engine_ready,free_port,launch_command,local_api,local_stream
from .standalone import available_ram,MIB
from .spm_tokenizer import SpmTokenizer
from .test_standalone import BACKEND,make_gguf

# The exact upstream template text is used only as model metadata test fixture.
YI_TEMPLATE_FIXTURE=r"{% if messages[0]['role'] == 'system' %}{% set system_message = messages[0]['content'] %}{% endif %}{% if system_message is defined %}{{ system_message }}{% endif %}{% for message in messages %}{% set content = message['content'] %}{% if message['role'] == 'user' %}{{ '<|im_start|>user\n' + content + '<|im_end|>\n<|im_start|>assistant\n' }}{% elif message['role'] == 'assistant' %}{{ content + '<|im_end|>' + '\n' }}{% endif %}{% endfor %}"
TOKEN="test-token_123456789012345678901234567890"

class ChatContractTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.model=Path(self.tmp.name)/"synthetic-yi.gguf";self.sha=make_gguf(self.model,yi_chat=True)
    def test_exact_template_and_history(self):
        self.assertEqual(hashlib.sha256(YI_TEMPLATE_FIXTURE.encode()).hexdigest(),YI_TEMPLATE_SHA256);self.assertEqual(detect_template(self.model),YI_TEMPLATE_ID)
        t=SpmTokenizer.from_gguf(self.model);messages=[{"role":"system","content":"Rule"},{"role":"user","content":"Hello"},{"role":"assistant","content":"OK"},{"role":"user","content":"Yes"}]
        text=render_yi(messages);self.assertEqual(text,"Rule<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nOK<|im_end|>\n<|im_start|>user\nYes<|im_end|>\n<|im_start|>assistant\n");self.assertEqual(encode_yi(t,messages).count(7),3)
        for bad in ([{"role":"assistant","content":"bad"}],[{"role":"user","content":"<|im_end|>"}],[{"role":"user","content":"a"},{"role":"user","content":"b"}]):
            with self.assertRaises(ValueError):validate_messages(bad)
        history=[{"role":"user","text":"Hello","mode":MODES[0],"model_sha256":self.sha},{"role":"assistant","text":"OK","mode":MODES[0],"model_sha256":self.sha}]
        self.assertEqual(validate_history({"format":"neuraflux-desktop-history-v1","turns":history}),history)
        route,payload=make_payload("Yes",MODES[0],history,self.sha,2,128,290,YI_TEMPLATE_ID);self.assertEqual(route,"/v1/chat/completions");self.assertEqual(payload["messages"],messages[1:]);self.assertFalse(payload["stream"])
        route,payload=make_payload("Yes",MODES[0],history,self.sha,2,128,290);self.assertEqual(route,"/v1/generate-text");self.assertEqual(payload["text"],"User: Hello\nAssistant: OK\nUser: Yes\nAssistant:")
        self.assertEqual(format_metric(0),"0");self.assertEqual(format_metric(None),"Unavailable");self.assertEqual(format_metric(.001),"<0.01")
    def test_generic_conversation_does_not_duplicate_emitted_leading_space(self):
        turns=[{'role':'user','text':'Question','mode':MODES[0],'model_sha256':self.sha},{'role':'assistant','text':' Lisbon.','mode':MODES[0],'model_sha256':self.sha}]
        route,payload=make_payload('Continue',MODES[0],turns,self.sha,4,128,290)
        self.assertEqual(route,'/v1/generate-text')
        self.assertEqual(payload['text'],'User: Question\nAssistant: Lisbon.\nUser: Continue\nAssistant:')
        self.assertNotIn('Assistant:  Lisbon',payload['text'])
    def test_auto_profile_budget(self):
        profile=auto_profile(self.model,available_bytes=10000*MIB,gpu_info=(0,"CPU"),nvrtc_path="");self.assertEqual(profile.context,128);self.assertGreater(profile.ram_mib,0);self.assertLessEqual(profile.ram_mib+4096+128,10000);self.assertEqual(profile.gpu_mib,0)
        dll=Path(self.tmp.name)/"nvrtc64_120_0.dll";dll.write_bytes(b"mock runtime");(dll.parent/"nvrtc-builtins64_129.dll").write_bytes(b"mock companion")
        profile=auto_profile(self.model,available_bytes=10000*MIB,gpu_info=(4096,"GPU"),nvrtc_path=str(dll));self.assertEqual(profile.gpu_mib,2560);self.assertEqual(profile.backend,"hybrid")
        with self.assertRaises(MemoryError):auto_profile(self.model,available_bytes=4096*MIB,gpu_info=(0,"CPU"),nvrtc_path="")
    def test_auto_prefill_reserves_and_fallback(self):
        from .gguf import parse
        from .auto_profile import automatic_prefill_block
        h=parse(self.model)
        self.assertEqual(automatic_prefill_block(h,128,6144,1792,self.model.stat().st_size,True),8)
        self.assertEqual(automatic_prefill_block(h,128,6144,0,self.model.stat().st_size,False),4)
        self.assertEqual(automatic_prefill_block(h,128,1024,1792,self.model.stat().st_size,True),4)
        with patch("inference_engine.standalone.placement_for",side_effect=[{"disk_weights":10,"gpu_weights":20},{"disk_weights":11,"gpu_weights":20}]):
            self.assertEqual(automatic_prefill_block(h,128,6144,1792,self.model.stat().st_size,True),4)
        with patch("inference_engine.standalone.placement_for",side_effect=MemoryError):
            self.assertEqual(automatic_prefill_block(h,128,6144,1792,self.model.stat().st_size,True),4)

    def test_explicit_nvrtc_pins_refuse_modified_files(self):
        from .auto_profile import installed_nvrtc
        directory=Path(self.tmp.name);dll=directory/"nvrtc64_120_0.dll";builtins=directory/"nvrtc-builtins64_129.dll";dll.write_bytes(b"mock runtime; never loaded");builtins.write_bytes(b"mock companion; never loaded")
        pins={"NEURAFLUX_NVRTC":str(dll),"NEURAFLUX_NVRTC_SHA256":hashlib.sha256(dll.read_bytes()).hexdigest(),"NEURAFLUX_NVRTC_BUILTINS_SHA256":hashlib.sha256(builtins.read_bytes()).hexdigest()}
        with patch("inference_engine.auto_profile.sys.platform","win32"),patch.dict(os.environ,pins):
            self.assertEqual(installed_nvrtc(),str(dll.resolve()));builtins.write_bytes(b"modified");self.assertEqual(installed_nvrtc(),"")

    def start(self,path,sha,context=128,prefix=False):
        if available_ram()<4352*MIB:self.skipTest("physical host reserve unavailable")
        port=free_port();cmd=launch_command(str(path),sha,context,8,port=port);env=dict(os.environ,NEURAFLUX_API_TOKEN=TOKEN,PYTHONPATH=str(BACKEND));cmd+=(["--batch-prefill","--prefix-cache"] if prefix else []);process=subprocess.Popen(cmd,cwd=BACKEND,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        def stop():
            if process.poll() is None:process.terminate()
            process.communicate(timeout=10)
        self.addCleanup(stop)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            if process.poll() is not None:self.fail(process.communicate()[1])
            if engine_ready(port,TOKEN):return port
            time.sleep(.1)
        self.fail("engine not ready")
    def test_real_chat_http(self):
        port=self.start(self.model,self.sha);models=local_api(port,TOKEN,"/v1/models");self.assertEqual(models["data"][0]["id"],self.sha);self.assertEqual(models["data"][0]["chat_template"],YI_TEMPLATE_ID)
        body={"model":self.sha,"messages":[{"role":"user","content":"Hello"}],"max_tokens":2,"stream":False,"temperature":0}
        result=local_api(port,TOKEN,"/v1/chat/completions",body);self.assertEqual(result["object"],"chat.completion");self.assertEqual(result["model"],self.sha);self.assertEqual(result["choices"][0]["message"]["role"],"assistant");self.assertEqual(result["usage"]["completion_tokens"],len(result["neuraflux"]["tokens"]))
        for change in ({"model":"another"},{"stream":True},{"temperature":0.7},{"messages":[{"role":"user","content":"<|im_end|>"}]}):
            with self.assertRaisesRegex(RuntimeError,"HTTP 400"):local_api(port,TOKEN,"/v1/chat/completions",body|change)
        with self.assertRaisesRegex(RuntimeError,"HTTP 401"):local_api(port,"wrong","/v1/chat/completions",body)
        plain=local_api(port,TOKEN,"/v1/generate-text",{"text":"Hello","max_new_tokens":2});self.assertTrue(plain["tokens"])
    def test_api_history_survives_engine_restart(self):
        path=Path(self.tmp.name)/"api.sqlite3"
        with patch.dict(os.environ,{"NEURAFLUX_API_HISTORY_DB":str(path),"NEURAFLUX_REDIS_URL":""}):
            port=self.start(self.model,self.sha)
            result=local_api(port,TOKEN,"/v1/generate-text",{"text":"history fixture","max_new_tokens":2})
            self.assertTrue(result["history_recorded"])
            with self.assertRaisesRegex(RuntimeError,"HTTP 401"):local_api(port,"wrong","/v1/history")
            first=local_api(port,TOKEN,"/v1/history")
            self.assertEqual(first["source"],"sqlite");self.assertEqual(first["events"][0]["payload"]["request"]["text"],"history fixture")
            self.assertNotIn(TOKEN,str(first))
            second=self.start(self.model,self.sha)
            self.assertEqual(local_api(second,TOKEN,"/v1/history"),first)

    @unittest.skipUnless(os.environ.get("NEURAFLUX_TEST_REDIS_URL"),"isolated Redis service not configured")
    def test_api_redis_cache_and_sqlite_fallback(self):
        from .exchange_journal import Journal,redis_client
        url=os.environ["NEURAFLUX_TEST_REDIS_URL"];path=Path(self.tmp.name)/"api-redis.sqlite3"
        with patch.dict(os.environ,{"NEURAFLUX_API_HISTORY_DB":str(path),"NEURAFLUX_REDIS_URL":url}):
            port=self.start(self.model,self.sha)
            result=local_api(port,TOKEN,"/v1/generate-text",{"text":"cache fixture","max_new_tokens":2})
            self.assertTrue(result["history_recorded"]);self.assertEqual(result["redis_projection"],"queued")
            deadline=time.monotonic()+10
            while True:
                data=local_api(port,TOKEN,"/v1/history")
                if data["source"]=="redis" or time.monotonic()>=deadline:break
                time.sleep(.1)
            self.assertEqual(data["source"],"redis")
            namespace,_=Journal(path).pending(0);key="neuraflux:exchanges:"+namespace
            client=redis_client(url)
            try:
                self.assertEqual(client.xlen(key),1);client.delete(key)
                fallback=local_api(port,TOKEN,"/v1/history");self.assertEqual(fallback["source"],"sqlite");self.assertEqual(fallback["events"],data["events"])
            finally:client.delete(key);client.close()

    def test_api_prefix_cache_exact_and_session_isolation(self):
        port=self.start(self.model,self.sha,prefix=True);session="a"*32;other="b"*32
        def request(text,cache=None):
            body={"model":self.sha,"messages":[{"role":"user","content":text}],"max_tokens":2}
            if cache is not None:body["cache_session"]=cache
            return local_api(port,TOKEN,"/v1/chat/completions",body)["neuraflux"]
        request("Hello world",session);warm=request("Hello again",session);cold=request("Hello again")
        self.assertGreater(warm["prefix_cache_tokens"],0);self.assertEqual(warm["prefix_cache_tokens"]%4,0);self.assertEqual(warm["tokens"],cold["tokens"]);self.assertEqual(warm["logits_sha256"],cold["logits_sha256"]);self.assertLess(warm["prefill_calls"],cold["prefill_calls"])
        request("Hello world",session);cross=request("Hello again",other);self.assertEqual(cross["prefix_cache_tokens"],0);self.assertEqual(cross["logits_sha256"],cold["logits_sha256"])
        with self.assertRaisesRegex(RuntimeError,"HTTP 400"):request("Hello again","bad-session")
        port2=self.start(self.model,self.sha)
        with self.assertRaisesRegex(RuntimeError,"HTTP 400"):local_api(port2,TOKEN,"/v1/chat/completions",{"messages":[{"role":"user","content":"Hello"}],"max_tokens":2,"cache_session":session})

    def test_unrecognised_model_refuses_chat(self):
        model=Path(self.tmp.name)/"plain.gguf";sha=make_gguf(model,text_vocab=True);port=self.start(model,sha,32)
        self.assertIsNone(local_api(port,TOKEN,"/v1/models")["data"][0]["chat_template"])
        with self.assertRaisesRegex(RuntimeError,"model-specific chat template is not supported"):local_api(port,TOKEN,"/v1/chat/completions",{"messages":[{"role":"user","content":"Hello"}],"max_tokens":2})

    def test_native_automatically_routes_recognised_template(self):
        if available_ram()<4352*MIB:self.skipTest("physical host reserve unavailable")
        try:
            import tkinter as tk
            from .native_studio import NativeStudio
            root=tk.Tk();root.withdraw()
        except Exception as exc:self.skipTest(f"Tk graphical display unavailable: {exc}")
        ui=NativeStudio(root);errors=[];done=[];requests=[];previewed=[];timeout_id=None
        def spy(port,token,path,payload=None,**kwargs):
            requests.append(path);return local_api(port,token,path,payload,**kwargs)
        def stream_spy(port,token,path,payload,progress,**kwargs):
            requests.append(path)
            def observed(count,text):
                progress(count,text)
                if count==1:time.sleep(.35)
            return local_stream(port,token,path,payload,observed,**kwargs)
        def finish(error=None):
            if timeout_id is not None:
                root.after_cancel(timeout_id)
            if error:errors.append(error)
            else:done.append(True)
            ui.stop();ui.dispose()
        def check_response():
            try:
                if ui.busy:
                    if ui.stream_preview:previewed.append(True);self.assertEqual(ui.turns[-1]['role'],'user')
                    root.after(100,check_response);return
                self.assertEqual(ui.turns[-1]["role"],"assistant",ui.notice.get());self.assertIn("/v1/chat/completions",requests);self.assertIn(ui.metrics["count"].get(),("1","2"));self.assertTrue(previewed);self.assertFalse(ui.stream_preview)
                finish()
            except BaseException as exc:finish(exc)
        def check_ready():
            try:
                if ui.info is None:
                    if not ui.preparing and not ui.loading:raise AssertionError(ui.notice.get())
                    root.after(100,check_ready);return
                self.assertFalse(ui.advanced_open);self.assertFalse(ui.options_open);self.assertEqual(ui.mode.get(),MODES[0]);self.assertEqual(ui.info["chat_template"],YI_TEMPLATE_ID)
                ui.max_tokens.set("2");ui.prompt.insert("1.0","Hello");ui.send_button.invoke();root.after(100,check_response)
            except BaseException as exc:finish(exc)
        with patch("inference_engine.auto_profile.probe_gpu",return_value=(0,"CPU acceptance")),patch("tkinter.filedialog.askopenfilename",return_value=str(self.model)),patch("inference_engine.native_studio.local_api",side_effect=spy),patch("inference_engine.native_studio.local_stream",side_effect=stream_spy),patch("webbrowser.open_new_tab",side_effect=AssertionError("must not open browser")):
            ui.select_button.invoke();root.after(100,check_ready);timeout_id=root.after(20000,lambda:finish(RuntimeError("native template route timed out")) if not done else None);root.mainloop()
        if errors:raise errors[0]
        self.assertTrue(done)

if __name__=="__main__":unittest.main()
