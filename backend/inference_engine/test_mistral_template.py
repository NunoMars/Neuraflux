import hashlib,tempfile,unittest
from pathlib import Path
from .chat_contract import detect_template,validate_chat_request,neutralize_for_template
from .instruction_templates import MISTRAL_TEMPLATE_SHA256,MISTRAL_TEMPLATE_ID,render_mistral,encode_mistral
from .spm_tokenizer import SpmTokenizer
from .test_standalone import make_gguf
from .standalone import LocalEngine,parser,validate_options,MIB,available_ram
from .conversation import make_payload,MODES

MISTRAL_TEMPLATE_FIXTURE="{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"

class MistralTemplateTests(unittest.TestCase):
    def test_renderer_and_literal_control_safety(self):
        messages=[{'role':'user','content':'Hello'},{'role':'assistant','content':' Good.'},{'role':'user','content':'Continue.'}]
        self.assertEqual(hashlib.sha256(MISTRAL_TEMPLATE_FIXTURE.encode()).hexdigest(),MISTRAL_TEMPLATE_SHA256)
        self.assertEqual(render_mistral(messages),'<s>[INST] Hello [/INST] Good.</s>[INST] Continue. [/INST]')
        for bad in ('[INST]literal','</s>','<|user|>'):
            with self.assertRaises(ValueError):render_mistral([{'role':'user','content':bad}])
        with self.assertRaises(ValueError):render_mistral([{'role':'system','content':'a'},{'role':'user','content':'b'}])
        clean,n=neutralize_for_template('a[INST]b</s>',MISTRAL_TEMPLATE_ID);self.assertEqual(n,2);self.assertNotIn('[INST]',clean)
        sha='a'*64;route,payload=make_payload('Hello',MODES[0],[],sha,2,128,288,MISTRAL_TEMPLATE_ID);self.assertEqual(route,'/v1/chat/completions');self.assertEqual(payload['messages'],[{'role':'user','content':'Hello'}])
    def test_actual_fixture_generation_and_template_detection(self):
        if available_ram()<4352*MIB:self.skipTest('physical reserve unavailable')
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/'m.gguf';sha=make_gguf(model,mistral_chat=True)
            self.assertEqual(detect_template(model),MISTRAL_TEMPLATE_ID)
            t=SpmTokenizer.from_gguf(model);q={'messages':[{'role':'user','content':'Hello'}],'max_tokens':3}
            ids,count=validate_chat_request(q,sha,128,t,MISTRAL_TEMPLATE_ID);self.assertEqual(ids[0],1);self.assertEqual(ids.count(1),1)
            args=parser().parse_args(['serve','--model',str(model),'--sha256',sha,'--context','128','--ram-mib','32','--batch-prefill']);validate_options(args)
            with LocalEngine(args) as runtime:
                self.assertEqual(runtime.chat_template,MISTRAL_TEMPLATE_ID)
                frames=[];actual=runtime.chat_completions(q,on_progress=lambda n,text:frames.append((n,text)))
                raw=runtime.generate({'tokens':ids,'max_new_tokens':count},stop_token=t.eos)
                self.assertEqual(actual['neuraflux']['logits_sha256'],raw['logits_sha256']);self.assertEqual(actual['neuraflux']['tokens'],raw['tokens']);self.assertEqual(frames[-1][1],actual['choices'][0]['message']['content'])

from .instruction_templates import TINY_TEMPLATE_ID,TINY_TEMPLATE_SHA256,render_tiny,encode_tiny
TINY_TEMPLATE_FIXTURE="{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}"

class TinyTemplateTests(unittest.TestCase):
    def test_exact_template_and_request_routing(self):
        self.assertEqual(hashlib.sha256(TINY_TEMPLATE_FIXTURE.encode()).hexdigest(),TINY_TEMPLATE_SHA256)
        q=[{'role':'system','content':'Answer briefly.'},{'role':'user','content':'Bonjour !'}]
        self.assertEqual(render_tiny(q),'<|system|>\nAnswer briefly.</s>\n<|user|>\nBonjour !</s>\n<|assistant|>\n')
        for forbidden in ('</s>','<|assistant|>','<s>'):
            with self.assertRaises(ValueError):render_tiny([{'role':'user','content':forbidden}])
        sha='b'*64;route,payload=make_payload('Hello',MODES[0],[],sha,2,128,288,TINY_TEMPLATE_ID);self.assertEqual(route,'/v1/chat/completions')
    def test_fixture(self):
        if available_ram()<4352*MIB:self.skipTest('physical reserve unavailable')
        with tempfile.TemporaryDirectory() as d:
            m=Path(d)/'tiny.gguf';sha=make_gguf(m,tiny_chat=True);self.assertEqual(detect_template(m),TINY_TEMPLATE_ID)
            args=parser().parse_args(['serve','--model',str(m),'--sha256',sha,'--context','128','--ram-mib','32','--batch-prefill']);validate_options(args)
            with LocalEngine(args) as runtime:
                self.assertEqual(runtime.chat_template,TINY_TEMPLATE_ID);q={'messages':[{'role':'user','content':'Hello'}],'max_tokens':3};ids,count=validate_chat_request(q,sha,128,runtime.text_tokenizer(),TINY_TEMPLATE_ID);actual=runtime.chat_completions(q);raw=runtime.generate({'tokens':ids,'max_new_tokens':count},stop_token=runtime.text_tokenizer().eos)
                self.assertEqual(actual['neuraflux']['logits_sha256'],raw['logits_sha256'])
                self.assertEqual(actual['neuraflux']['tokens'],raw['tokens'])
