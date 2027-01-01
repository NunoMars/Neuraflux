"""Reviewed built-in instruction renderers; never execute embedded Jinja."""
from .spm_tokenizer import MAX_INPUT_BYTES

MISTRAL_TEMPLATE_SHA256='26a59556925c987317ce5291811ba3b7f32ec4c647c400c6cc7e3a9993007ba7'
MISTRAL_TEMPLATE_ID='mistral-inst-v02'
TINY_TEMPLATE_SHA256='66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362'
MISTRAL_MARKERS=('[INST]','[/INST]','<s>','</s>')


def mistral_forbidden(text):
    return any(s in text for s in MISTRAL_MARKERS)


def neutralize_mistral(text):
    n=0
    for marker in MISTRAL_MARKERS:
        n+=text.count(marker)
        escaped=marker.replace('[','［').replace(']','］').replace('<','＜').replace('>','＞')
        text=text.replace(marker,escaped)
    return text,n


def render_mistral(messages):
    from .chat_contract import validate_messages
    messages=validate_messages(messages)
    out=['<s>']
    for m in messages:
        content=m['content']
        if m['role']=='system':raise ValueError('This Mistral template supports only alternating user and assistant roles.')
        if mistral_forbidden(content):raise ValueError('Mistral control markers are not allowed in conversation content.')
        if m['role']=='user':out.append('[INST] '+content+' [/INST]')
        else:out.append(content+'</s>')
    result=''.join(out)
    if len(result.encode('utf-8'))>MAX_INPUT_BYTES:raise ValueError('rendered conversation exceeds the input limit')
    return result


def encode_mistral(tokenizer,messages):
    if tokenizer.bos!=1 or tokenizer.eos!=2 or not tokenizer.add_bos or tokenizer.add_eos or not tokenizer.add_prefix or tokenizer.pieces[1]!='<s>' or tokenizer.pieces[2]!='</s>' or tokenizer.types[1]!=3 or tokenizer.types[2]!=3:
        raise ValueError('Mistral tokenizer control-token contract differs')
    rendered=render_mistral(messages);parts=rendered[len('<s>'):].split('</s>');ids=[tokenizer.bos]
    for i,part in enumerate(parts):
        if i:ids.append(tokenizer.eos)
        if part:ids.extend(tokenizer.encode(part,add_bos=False,add_eos=False))
    return ids
TINY_TEMPLATE_ID='tinyllama-chat-v1'
TINY_MARKERS=('<s>','</s>')


def tiny_forbidden(text):return any(s in text for s in TINY_MARKERS)


def neutralize_tiny(text):
    n=0
    for marker in TINY_MARKERS:
        n+=text.count(marker);text=text.replace(marker,marker.replace('<','＜').replace('>','＞'))
    return text,n


def render_tiny(messages):
    from .chat_contract import validate_messages
    messages=validate_messages(messages);out=[]
    for m in messages:
        content=m['content']
        if tiny_forbidden(content):raise ValueError('TinyLlama control markers are not allowed in conversation content.')
        out.append('<|'+m['role']+'|>\n'+content+'</s>\n')
    out.append('<|assistant|>\n');result=''.join(out)
    if len(result.encode('utf-8'))>MAX_INPUT_BYTES:raise ValueError('rendered conversation exceeds the input limit')
    return result


def encode_tiny(tokenizer,messages):
    if tokenizer.bos!=1 or tokenizer.eos!=2 or not tokenizer.add_bos or tokenizer.add_eos or not tokenizer.add_prefix or tokenizer.pieces[1]!='<s>' or tokenizer.pieces[2]!='</s>' or tokenizer.types[1]!=3 or tokenizer.types[2]!=3:
        raise ValueError('TinyLlama tokenizer control-token contract differs')
    parts=render_tiny(messages).split('</s>');ids=[tokenizer.bos]
    for i,part in enumerate(parts):
        if i:ids.append(tokenizer.eos)
        if part:ids.extend(tokenizer.encode(part,add_bos=False,add_eos=False))
    return ids
