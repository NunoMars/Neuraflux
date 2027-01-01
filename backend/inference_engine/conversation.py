"""Bounded local transcript and explicit generic text context (not a model template)."""
import json,re
from .spm_tokenizer import MAX_INPUT_BYTES
from .standalone import MAX_BODY,MAX_OUTPUT
from .chat_contract import contains_template_marker,neutralize_for_template,render_chat,SUPPORTED_CHAT_TEMPLATES

MODES=("Conversation · auto template","Plain text continuation","Token IDs (JSON)")
HISTORY_LIMIT=200
HISTORY_BYTES=2*1024*1024


def format_metric(value):
    if type(value) not in (int,float) or value<0:return "Unavailable"
    if 0<value<.01:return "<0.01"
    return f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value,float) else str(value)


def make_payload(prompt,mode,turns,model_sha,max_tokens,context,vocab,chat_template=None,notices=None,history_model_sha=None):
    if not isinstance(prompt,str) or not prompt.strip():raise ValueError("Enter a prompt first.")
    if type(max_tokens) is not int or not 1<=max_tokens<=min(MAX_OUTPUT,context):raise ValueError("Output limit must fit the loaded context (1–128 tokens).")
    if mode==MODES[2]:
        ids=json.loads(prompt)
        if not isinstance(ids,list) or not ids or any(type(v) is not int or not 0<=v<vocab for v in ids) or len(ids)+max_tokens-1>context:raise ValueError("Invalid token IDs or prompt + output exceeds context.")
        payload={"tokens":ids,"max_new_tokens":max_tokens};route="/v1/generate"
    else:
        text=prompt
        if mode==MODES[0]:
            paired=[]
            for i in range(len(turns)-1):
                user,answer=turns[i],turns[i+1]
                if user["role"]=="user" and answer["role"]=="assistant" and user["mode"]!=MODES[2] and answer["mode"]!=MODES[2] and user["model_sha256"]==answer["model_sha256"]==(history_model_sha or model_sha):
                    paired.extend(({"role":"user","content":user["text"]},{"role":"assistant","content":answer["text"]}))
            if chat_template in SUPPORTED_CHAT_TEMPLATES.values():
                if contains_template_marker(prompt,chat_template):raise ValueError("Template control delimiters are not allowed in user messages; use plain text mode for literal examples.")
                original_pairs=len(paired)//2;safe=[];neutralized=0
                for i in range(0,len(paired),2):
                    user,answer=paired[i:i+2]
                    if contains_template_marker(user["content"],chat_template):continue
                    clean,n=neutralize_for_template(answer["content"],chat_template);neutralized+=n
                    safe.extend((user,{"role":"assistant","content":clean}))
                # 31 complete pairs plus the current user fit the 64-message API.
                safe=safe[-62:]
                while True:
                    messages=[*safe,{"role":"user","content":prompt}]
                    try:render_chat(messages,chat_template)
                    except ValueError:
                        if not safe:raise
                        safe=safe[2:];continue
                    payload={"model":model_sha,"messages":messages,"max_tokens":max_tokens,"stream":False}
                    if len(json.dumps(payload,ensure_ascii=False).encode("utf-8"))<=MAX_BODY:break
                    if not safe:raise ValueError("Request exceeds the local API body limit.")
                    safe=safe[2:]
                omitted=original_pairs-len(safe)//2
                if notices is not None:
                    if omitted:notices.append(f"Context window omitted {omitted} earlier pair(s); full transcript retained.")
                    if neutralized:notices.append("Generated control delimiters were neutralized in history.")
                route="/v1/chat/completions"
            else:
                # Preserve the assistant's emitted leading whitespace. The prior
                # prompt ended with "Assistant:"; adding another space before
                # an already space-prefixed answer changes its token boundary.
                def line(m):
                    body=m['content'];separator='' if m['role']=='assistant' and body and body[0].isspace() else ' '
                    return m['role'].title()+':'+separator+body
                text="\n".join([*(line(m) for m in paired),"User: "+prompt,"Assistant:"])
        if mode!=MODES[0] or chat_template not in SUPPORTED_CHAT_TEMPLATES.values():
            if len(text.encode("utf-8"))>MAX_INPUT_BYTES:raise ValueError("Text history exceeds input limit. Start a new conversation or use plain text mode.")
            payload={"text":text,"max_new_tokens":max_tokens};route="/v1/generate-text"
    if len(json.dumps(payload,ensure_ascii=False).encode("utf-8"))>MAX_BODY:raise ValueError("Request exceeds the local API body limit.")
    return route,payload


def validate_history(document):
    if not isinstance(document,dict) or set(document)!={"format","turns"} or document["format"]!="neuraflux-desktop-history-v1":raise ValueError("Unsupported transcript format.")
    turns=document["turns"]
    if not isinstance(turns,list) or len(turns)>HISTORY_LIMIT:raise ValueError("Too many transcript entries.")
    for turn in turns:
        if not isinstance(turn,dict) or set(turn)!={"role","text","mode","model_sha256"}:raise ValueError("Malformed transcript entry.")
        if turn["role"] not in ("user","assistant","error") or turn["mode"] not in MODES or type(turn["text"]) is not str or len(turn["text"].encode("utf-8"))>MAX_BODY or not isinstance(turn["model_sha256"],str) or not re.fullmatch(r"[0-9a-f]{64}",turn["model_sha256"]):raise ValueError("Invalid transcript entry.")
    return turns
