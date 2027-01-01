"""One verified Yi ChatML-style template; exact metadata allowlist, no Jinja execution.

Token contract is matched against the reference llama-tokenize on the admitted
Yi-1.5-34B-Chat GGUF. Only ordinary text and one explicit EOS separator are allowed.
"""
import hashlib,re
from .gguf import parse
from .spm_tokenizer import MAX_INPUT_BYTES
from .instruction_templates import (MISTRAL_TEMPLATE_SHA256,MISTRAL_TEMPLATE_ID,encode_mistral,render_mistral,mistral_forbidden,neutralize_mistral,TINY_TEMPLATE_SHA256,TINY_TEMPLATE_ID,encode_tiny,render_tiny,tiny_forbidden,neutralize_tiny)

YI_TEMPLATE_SHA256="91aa728ae59c8e30443382f44f48d594b5f7afe91a449c0e5ed0e920a71d60a2"
YI_TEMPLATE_ID="yi-chatml-v1"
SUPPORTED_CHAT_TEMPLATES={YI_TEMPLATE_SHA256:YI_TEMPLATE_ID,MISTRAL_TEMPLATE_SHA256:MISTRAL_TEMPLATE_ID,TINY_TEMPLATE_SHA256:TINY_TEMPLATE_ID}


def detect_template(path):
    value=parse(path,include_chat_template=True)["metadata"].get("tokenizer.chat_template")
    if isinstance(value,str):return SUPPORTED_CHAT_TEMPLATES.get(hashlib.sha256(value.encode("utf-8")).hexdigest())
    return None


def contains_control_marker(text):
    return "<|" in text or "|>" in text


def neutralize_generated_markers(text):
    """Keep generated text readable without feeding marker delimiters back as controls."""
    count=text.count("<|")+text.count("|>")
    return text.replace("<|","‹|").replace("|>","|›"),count


def validate_messages(messages):
    if not isinstance(messages,list) or not 1<=len(messages)<=64:raise ValueError("messages must contain 1–64 text messages")
    expected="user"
    for i,message in enumerate(messages):
        if not isinstance(message,dict) or set(message)!={"role","content"}:raise ValueError("only role and text content are supported")
        role,content=message["role"],message["content"]
        if not isinstance(content,str) or len(content.encode("utf-8"))>MAX_INPUT_BYTES or contains_control_marker(content):raise ValueError("message content must be bounded ordinary text without template control markers")
        if role=="system" and i==0:continue
        if role!=expected:raise ValueError("messages must alternate user and assistant, ending in user")
        if role=="user" and not content.strip():raise ValueError("user content must not be empty")
        expected="assistant" if role=="user" else "user"
    if expected!="assistant":raise ValueError("last message must be from the user")
    return messages


def render_yi(messages):
    messages=validate_messages(messages);out=[]
    for message in messages:
        role,content=message["role"],message["content"]
        if role=="system":out.append(content)
        elif role=="user":out.append("<|im_start|>user\n"+content+"<|im_end|>\n<|im_start|>assistant\n")
        else:out.append(content+"<|im_end|>\n")
    text="".join(out)
    if len(text.encode("utf-8"))>MAX_INPUT_BYTES:raise ValueError("rendered conversation exceeds the input limit")
    return text


def encode_yi(tokenizer,messages):
    # This particular GGUF has BOS disabled and im_end ID 7 as normal type,
    # but the reference recognises it as the declared EOS and adds a new
    # SentencePiece prefix after it. im_start remains ordinary text in ref.
    if (tokenizer.add_bos or tokenizer.add_eos or not tokenizer.add_prefix or tokenizer.eos!=7 or len(tokenizer.pieces)<8 or tokenizer.pieces[6]!="<|im_start|>" or tokenizer.pieces[7]!="<|im_end|>" or tokenizer.types[6]!=1 or tokenizer.types[7]!=1):
        raise ValueError("recognised Yi template but tokenizer control-token contract differs")
    parts=render_yi(messages).split("<|im_end|>");ids=[]
    for index,part in enumerate(parts):
        if index:ids.append(tokenizer.eos)
        if part:ids.extend(tokenizer.encode(part,add_bos=False,add_eos=False))
    return ids


def contains_template_marker(text,template):
    return contains_control_marker(text) or (template==MISTRAL_TEMPLATE_ID and mistral_forbidden(text)) or (template==TINY_TEMPLATE_ID and tiny_forbidden(text))


def neutralize_for_template(text,template):
    clean,n=neutralize_generated_markers(text)
    if template==MISTRAL_TEMPLATE_ID:
        clean,extra=neutralize_mistral(clean);n+=extra
    elif template==TINY_TEMPLATE_ID:clean,extra=neutralize_tiny(clean);n+=extra
    return clean,n


def render_chat(messages,template):
    if template==YI_TEMPLATE_ID:return render_yi(messages)
    if template==MISTRAL_TEMPLATE_ID:return render_mistral(messages)
    if template==TINY_TEMPLATE_ID:return render_tiny(messages)
    raise ValueError('unsupported chat template')


def encode_chat(tokenizer,messages,template):
    if template==YI_TEMPLATE_ID:return encode_yi(tokenizer,messages)
    if template==MISTRAL_TEMPLATE_ID:return encode_mistral(tokenizer,messages)
    if template==TINY_TEMPLATE_ID:return encode_tiny(tokenizer,messages)
    raise ValueError('unsupported chat template')


def validate_chat_request(payload,model_id,context,tokenizer,template=YI_TEMPLATE_ID):
    allowed={"model","messages","max_tokens","stream","temperature","top_p","n","cache_session"}
    if not isinstance(payload,dict) or not set(payload)<=allowed or "messages" not in payload:raise ValueError("unsupported chat completion fields")
    if payload.get("model",model_id)!=model_id:raise ValueError("model must match GET /v1/models")
    if payload.get("stream",False) is not False:raise ValueError("streaming is not supported; use stream=false")
    for key,value in (("temperature",0),("top_p",1),("n",1)):
        if key in payload and (type(payload[key]) not in (int,float) or payload[key]!=value):raise ValueError(f"only {key}={value} is supported")
    ids=encode_chat(tokenizer,payload["messages"],template)
    if len(ids)>context:raise ValueError("conversation exceeds model context")
    count=payload.get("max_tokens",min(64,context-len(ids)+1))
    if type(count) is not int or not 1<=count<=128 or len(ids)+count-1>context:raise ValueError("max_tokens or conversation exceeds context")
    return ids,count
