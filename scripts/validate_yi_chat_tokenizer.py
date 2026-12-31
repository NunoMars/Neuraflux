"""Optional reference tokenizer check; uses only existing local GGUF + executable."""
import argparse,json,subprocess
from inference_engine.chat_contract import detect_template,encode_yi,render_yi,YI_TEMPLATE_ID
from inference_engine.spm_tokenizer import SpmTokenizer

p=argparse.ArgumentParser(description=__doc__);p.add_argument("model");p.add_argument("llama_tokenize");a=p.parse_args()
assert detect_template(a.model)==YI_TEMPLATE_ID
cases=[[{"role":"user","content":"Hello"}], [{"role":"user","content":"Bonjour"},{"role":"assistant","content":"Salut"},{"role":"user","content":"Merci"}], [{"role":"system","content":"Answer briefly."},{"role":"user","content":"Olá"}]]
t=SpmTokenizer.from_gguf(a.model);results=[]
for messages in cases:
    ref=json.loads(subprocess.run([a.llama_tokenize,"-m",a.model,"-p",render_yi(messages),"--ids","--offline","--no-escape"],capture_output=True,encoding="utf-8",timeout=30,check=True).stdout)
    actual=encode_yi(t,messages);results.append({"messages":len(messages),"token_count":len(actual),"exact":actual==ref})
print(json.dumps({"template":YI_TEMPLATE_ID,"cases":results,"all_match":all(row["exact"] for row in results),"scope":"tokenization only; no model generation"},indent=2));assert all(row["exact"] for row in results)
