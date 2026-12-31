"""Native desktop chat over the authenticated loopback API; no browser required.
Final-only generation, generic text history rather than a model chat template.
"""
import hashlib,json,os,queue,re,secrets,subprocess,sys,threading,time,webbrowser
from dataclasses import replace
from pathlib import Path
import tkinter as tk
from tkinter import filedialog,messagebox,ttk,simpledialog
from .auto_profile import AutoProfile,auto_profile
from .desktop_launcher import LocalAPIError,parse_ready,launch_command,local_api

from .conversation import MODES,HISTORY_LIMIT,HISTORY_BYTES,format_metric,make_payload,validate_history
from .private_history import save_private_atomic
from .exchange_journal import Journal, default_path, session_id, redis_client, flush
from .updater import check_update,download_update,open_verified_installer,update_directory
from . import __version__
BG="#101720"; PANEL="#18232f"; INK="#edf3fa"; MUTED="#a5b4c6"; ACCENT="#7ce6ce"; BORDER="#33475b"; ERROR="#ffb0ac"
LIGHT=("#fbfbfc","#f0f3f5","#18252e","#51616c","#087c6d","#d6dfe4","#a12727")

class NativeStudio:
    def __init__(self,root):
        self.root=root;self.events=queue.Queue();self.proc=None;self.token=None;self.port=None;self.info=None;self.profile=None
        self.session=0;self.loading=False;self.preparing=False;self.busy=False;self.cancel_prepare=None;self.started_at=None;self.turns=[];self.last_error="";self.closed=False;self.auto_retry=False;self.health_inflight=False;self.last_health_check=0.0
        self.request_mode=MODES[0];self.request_sha=""
        self.local_agent_window=None;self.local_agent_request=None
        self.update_busy=False;self.available_update=None;self.downloaded_update=None;self.update_status=tk.StringVar(root,value="Updates")
        self.project_filter=tk.StringVar(root,value="All chats");self.project_ids={"All chats":None,"Unassigned":None};self.chat_rows=[];self.sidebar_refreshing=False;self.model_panel_open=False;self.light_theme=True;self.spinner_frame=0
        self.history_id=session_id();self.cache_session=session_id();self.journal=None;self.redis_url=os.environ.get("NEURAFLUX_REDIS_URL","");self.relay_busy=False
        self.remember=tk.BooleanVar(root,value=os.environ.get("NEURAFLUX_NO_HISTORY")!="1");self.history_status=tk.StringVar(root,value="Local history off")
        if self.remember.get():
            try:self.journal=Journal(os.environ.get("NEURAFLUX_DESKTOP_HISTORY_DB") or default_path());self.history_status.set("Local history on" + (" / Redis configured" if self.redis_url else ""))
            except (OSError,ValueError):self.remember.set(False);self.history_status.set("Local history unavailable")
        root.title(f"Neuraflux {__version__} · Native Studio");root.geometry("1360x820");root.minsize(1080,650);root.configure(bg=BG)
        self.model=tk.StringVar(root);self.sha=tk.StringVar(root);self.context=tk.StringVar(root,value="512");self.ram=tk.StringVar(root,value="2048");self.gpu=tk.StringVar(root,value="0");self.nvrtc=tk.StringVar(root);self.backend=tk.StringVar(root,value="hybrid");self.deadline=tk.StringVar(root,value="120");self.manual=tk.BooleanVar(root,value=False)
        self.mode=tk.StringVar(root,value=MODES[0]);self.max_tokens=tk.StringVar(root,value="64");self.connection=tk.StringVar(root,value="● No model loaded");self.notice=tk.StringVar(root,value="Select a local GGUF. Hardware and safe defaults are chosen automatically.");self.config_text=tk.StringVar(root,value="Automatic · awaiting model");self.endpoint=tk.StringVar(root,value="Start a model to enable the local API");self.progress_text=tk.StringVar(root,value="Idle");self.model_title=tk.StringVar(root,value="No model selected")
        self.metrics={key:tk.StringVar(root,value="—") for key in ("rate","count","elapsed","ram","gpu")}
        self._style();self._layout();self._apply_theme();self.refresh_sidebar();self._buttons();root.protocol("WM_DELETE_WINDOW",self.close);self.after_id=root.after(100,self.poll)

    def _style(self):
        BG,PANEL,INK,MUTED,ACCENT,BORDER,ERROR=LIGHT if self.light_theme else (globals()["BG"],globals()["PANEL"],globals()["INK"],globals()["MUTED"],globals()["ACCENT"],globals()["BORDER"],globals()["ERROR"])
        self.palette=(BG,PANEL,INK,MUTED,ACCENT,BORDER,ERROR)
        s=ttk.Style(self.root);s.theme_use("clam")
        s.configure("TFrame",background=BG);s.configure("Panel.TFrame",background=PANEL)
        s.configure("TLabel",background=BG,foreground=INK,font=("TkDefaultFont",10));s.configure("Panel.TLabel",background=PANEL,foreground=INK)
        s.configure("Muted.TLabel",background=PANEL,foreground=MUTED,font=("TkDefaultFont",9));s.configure("Accent.TLabel",background=PANEL,foreground=ACCENT,font=("TkDefaultFont",10,"bold"));s.configure("Title.TLabel",background=BG,foreground=INK,font=("TkDefaultFont",22,"bold"));s.configure("Card.TLabel",background=PANEL,foreground=ACCENT,font=("TkDefaultFont",20,"bold"));s.configure("Status.TLabel",background=BG,foreground=ACCENT,font=("TkDefaultFont",10,"bold"))
        s.configure("TButton",background=BORDER,foreground=INK,borderwidth=0,padding=(10,8),font=("TkDefaultFont",10,"bold"));s.map("TButton",background=[("active","#c2d4d8" if self.light_theme else "#405970"),("disabled","#edf0f2" if self.light_theme else "#253541")],foreground=[("disabled","#72818a" if self.light_theme else "#8093a7")]);s.configure("Primary.TButton",background=ACCENT,foreground="#ffffff" if self.light_theme else "#102a24",padding=(12,8));s.map("Primary.TButton",background=[("active","#096659" if self.light_theme else "#9df4df"),("disabled","#d7dedf" if self.light_theme else "#334b48")],foreground=[("disabled","#50616b" if self.light_theme else "#829d99")])
        s.configure("Caption.TLabel",background=BG,foreground=MUTED,font=("TkDefaultFont",10));s.configure("TEntry",fieldbackground=BG,foreground=INK,insertcolor=INK,bordercolor=BORDER,padding=6);s.configure("TCombobox",fieldbackground=BG,foreground=INK,background=BORDER,arrowcolor=INK,padding=5);s.map("TCombobox",fieldbackground=[("readonly",BG)],foreground=[("readonly",INK)]);s.configure("TCheckbutton",background=PANEL,foreground=INK);s.map("TCheckbutton",background=[("active",PANEL)],foreground=[("active",ACCENT)]);s.configure("Horizontal.TProgressbar",troughcolor=BORDER,background=ACCENT,bordercolor=BORDER,lightcolor=ACCENT,darkcolor=ACCENT)

    def _apply_theme(self):
        self._style()
        bg,panel,ink,muted,accent,border,error=self.palette
        self.root.configure(bg=bg)
        self.logo_label.configure(bg=bg)
        self.chat_list.configure(bg=panel,fg=ink,selectbackground=border,selectforeground=ink)
        self.transcript.configure(bg=bg,fg=ink,selectbackground=border,insertbackground=ink)
        self.prompt.configure(bg=bg,fg=ink,insertbackground=ink,highlightbackground=border)
        for role,color in (("user",accent),("assistant",ink),("error",error),("system",muted)):
            self.transcript.tag_configure(role,foreground=color)
        self.transcript.tag_configure("body",foreground=ink)
        self.theme_button.configure(text="Dark mode" if self.light_theme else "Light mode")

    def toggle_theme(self):
        self.light_theme=not self.light_theme;self._apply_theme()

    def _layout(self):
        r=self.root;shell=ttk.Frame(r,padding=18);shell.pack(fill="both",expand=True);shell.columnconfigure(1,weight=1);shell.rowconfigure(1,weight=1)
        header=ttk.Frame(shell);header.grid(row=0,column=0,columnspan=3,sticky="ew",pady=(0,15));header.columnconfigure(1,weight=1)
        try:
            import base64
            from importlib.resources import files
            raw=files("inference_engine").joinpath("gui","neuraflux-logo.png").read_bytes()
            self.logo_image=tk.PhotoImage(data=base64.b64encode(raw).decode("ascii"));self.root.iconphoto(True,self.logo_image)
            self.logo_small=self.logo_image.subsample(max(1,self.logo_image.width()//42),max(1,self.logo_image.height()//42))
            self.logo_label=tk.Label(header,image=self.logo_small,bg=BG,borderwidth=0);self.logo_label.grid(row=0,column=0,rowspan=2,padx=(0,10))
        except (OSError,tk.TclError):
            self.logo_label=tk.Label(header,text="N",bg=ACCENT,fg="#102a24",font=("TkDefaultFont",23,"bold"),width=2,padx=3,pady=2);self.logo_label.grid(row=0,column=0,rowspan=2,padx=(0,10))
        ttk.Label(header,text="Neuraflux / Local Studio",style="Title.TLabel").grid(row=0,column=1,sticky="w");ttk.Label(header,text="Native application · private local inference",style="Caption.TLabel").grid(row=1,column=1,sticky="w");ttk.Label(header,textvariable=self.connection,style="Status.TLabel").grid(row=0,column=2,rowspan=2,sticky="e")
        self.update_button=ttk.Button(header,textvariable=self.update_status,command=self.update_action);self.update_button.grid(row=0,column=3,rowspan=2,padx=(8,0))
        self.model_toggle=ttk.Button(header,text="Model / API",command=self.toggle_model_panel);self.model_toggle.grid(row=0,column=4,rowspan=2,padx=(8,0));self.theme_button=ttk.Button(header,text="Dark mode",command=self.toggle_theme);self.theme_button.grid(row=0,column=5,rowspan=2,padx=(8,0))
        nav=ttk.Frame(shell,style="Panel.TFrame",padding=10);nav.grid(row=1,column=0,sticky="ns",padx=(0,10));nav.columnconfigure(0,weight=1);nav.rowconfigure(4,weight=1)
        ttk.Label(nav,text="CONVERSATIONS",style="Accent.TLabel").grid(row=0,column=0,sticky="w")
        self.sidebar_new=ttk.Button(nav,text="+ New chat",style="Primary.TButton",command=self.new_history);self.sidebar_new.grid(row=1,column=0,sticky="ew",pady=(8,4))
        self.project_new=ttk.Button(nav,text="+ New project",command=self.new_project);self.project_new.grid(row=2,column=0,sticky="ew",pady=4)
        self.project_box=ttk.Combobox(nav,textvariable=self.project_filter,values=tuple(self.project_ids),state="readonly",width=23);self.project_box.grid(row=3,column=0,sticky="ew",pady=(4,6));self.project_box.bind("<<ComboboxSelected>>",lambda _:self.refresh_sidebar())
        self.chat_list=tk.Listbox(nav,bg=BG,fg=INK,selectbackground=BORDER,highlightthickness=0,relief="flat",width=25,exportselection=False,activestyle="none");self.chat_list.grid(row=4,column=0,sticky="nsew");self.chat_list.bind("<<ListboxSelect>>",self.select_sidebar_chat)
        self.chat_rename=ttk.Button(nav,text="Rename selected chat",command=self.rename_current);self.chat_rename.grid(row=5,column=0,sticky="ew",pady=(6,3))
        self.chat_move=ttk.Button(nav,text="Move to project filter",command=self.move_current);self.chat_move.grid(row=6,column=0,sticky="ew",pady=3)
        self.chat_delete=ttk.Button(nav,text="Delete saved chat",command=self.delete_current);self.chat_delete.grid(row=7,column=0,sticky="ew",pady=3)
        ttk.Label(nav,text="Projects organize chats; no shared context.",style="Muted.TLabel",wraplength=180).grid(row=8,column=0,sticky="w",pady=(8,0))
        self.local_agent_button=ttk.Button(nav,text="Local assistant (preview)",command=self.open_local_agent);self.local_agent_button.grid(row=9,column=0,sticky="ew",pady=(8,0))
        side=ttk.Frame(shell,style="Panel.TFrame",padding=15);self.model_panel=side;side.grid(row=1,column=2,sticky="nse",padx=(10,0));side.columnconfigure(0,weight=1)
        def label(row,text=None,var=None,style="Muted.TLabel",**kw):ttk.Label(side,text=text,textvariable=var,style=style,wraplength=275,**kw).grid(row=row,column=0,sticky="ew",pady=3)
        label(0,"01 / LOCAL MODEL",style="Accent.TLabel");label(1,var=self.model_title,style="Panel.TLabel",font=("TkDefaultFont",13,"bold"))
        self.select_button=ttk.Button(side,text="Choose & load GGUF…",style="Primary.TButton",command=self.choose_model);self.select_button.grid(row=2,column=0,sticky="ew")
        action=ttk.Frame(side,style="Panel.TFrame");action.grid(row=3,column=0,sticky="ew",pady=6);action.columnconfigure((0,1),weight=1)
        self.start_button=ttk.Button(action,text="Start",command=self.prepare_load);self.start_button.grid(row=0,column=0,sticky="ew",padx=(0,4));self.stop_button=ttk.Button(action,text="Stop",command=self.stop);self.stop_button.grid(row=0,column=1,sticky="ew")
        label(4,var=self.config_text,justify="left");label(5,"Checksum pins the local file; verify publisher provenance in Advanced.")
        self.advanced_button=ttk.Button(side,text="Advanced settings ▸",command=self.toggle_advanced);self.advanced_button.grid(row=6,column=0,sticky="ew",pady=(10,7))
        self.advanced=ttk.Frame(side,style="Panel.TFrame");self.advanced.grid(row=7,column=0,sticky="ew");self.advanced.columnconfigure(1,weight=1);self.advanced.grid_remove();self.advanced_open=False;self.adv_fields=[]
        self.manual_check=ttk.Checkbutton(self.advanced,text="Override automatic hardware settings",variable=self.manual,command=self._buttons);self.manual_check.grid(row=0,column=0,columnspan=2,sticky="w",pady=(0,5))
        for row,(name,var) in enumerate((("Expected SHA-256",self.sha),("Context tokens",self.context),("RAM MiB",self.ram),("GPU MiB",self.gpu),("Deadline seconds",self.deadline),("NVRTC DLL",self.nvrtc)),1):
            ttk.Label(self.advanced,text=name,style="Muted.TLabel").grid(row=row,column=0,sticky="w");entry=ttk.Entry(self.advanced,textvariable=var,width=15);entry.grid(row=row,column=1,sticky="ew",pady=2);self.adv_fields.append(entry)
        ttk.Label(self.advanced,text="Backend",style="Muted.TLabel").grid(row=7,column=0,sticky="w");self.backend_box=ttk.Combobox(self.advanced,textvariable=self.backend,values=("hybrid","resident","graph","native-half","aligned-q4","token-graph","bundle-graph") if sys.platform=="win32" else ("hybrid",),state="readonly",width=14);self.backend_box.grid(row=7,column=1,sticky="ew")
        self.nvrtc_btn=ttk.Button(self.advanced,text="Browse NVRTC DLL",command=self.choose_nvrtc);self.nvrtc_btn.grid(row=8,column=0,columnspan=2,sticky="ew",pady=3)
        ttk.Separator(side).grid(row=8,column=0,sticky="ew",pady=10);label(9,"02 / LOCAL API",style="Accent.TLabel");label(10,var=self.endpoint,style="Panel.TLabel")
        apirow=ttk.Frame(side,style="Panel.TFrame");apirow.grid(row=11,column=0,sticky="ew");apirow.columnconfigure((0,1),weight=1)
        self.copy_url=ttk.Button(apirow,text="Copy endpoint",command=self.copy_endpoint);self.copy_url.grid(row=0,column=0,sticky="ew",padx=(0,4));self.copy_token=ttk.Button(apirow,text="Copy API token",command=self.copy_bearer);self.copy_token.grid(row=0,column=1,sticky="ew")
        label(12,"Bearer auth · /v1/models, /v1/generate-text, /v1/generate. /v1/chat/completions only on a recognised template. One request at a time.")
        self.browser_button=ttk.Button(side,text="Optional browser interface",command=self.open_browser);self.browser_button.grid(row=13,column=0,sticky="ew");label(14,"No cloud. No token in URL or transcript.")
        workspace=ttk.Frame(shell);workspace.grid(row=1,column=1,sticky="nsew");workspace.columnconfigure(0,weight=1);workspace.rowconfigure(3,weight=1)
        self.model_gate_text=tk.StringVar(r,value="Choose a local model to start a conversation")
        self.model_gate=ttk.Frame(workspace,style="Panel.TFrame",padding=(12,10));self.model_gate.grid(row=0,column=0,sticky="ew",pady=(0,8));self.model_gate.columnconfigure(0,weight=1)
        ttk.Label(self.model_gate,textvariable=self.model_gate_text,style="Panel.TLabel",font=("TkDefaultFont",12,"bold"),wraplength=550).grid(row=0,column=0,sticky="w")
        self.gate_button=ttk.Button(self.model_gate,text="Choose model",style="Primary.TButton",command=self._model_gate_action);self.gate_button.grid(row=0,column=1,sticky="e",padx=(8,0))
        telemetry=ttk.Frame(workspace);self.telemetry=telemetry;telemetry.grid(row=1,column=0,sticky="ew",pady=(0,10));telemetry.grid_remove()
        self.model_panel.grid_remove()
        for idx,(key,title) in enumerate((("rate","Tokens / s"),("count","Output tokens"),("elapsed","Seconds"),("ram","Free RAM MiB"),("gpu","GPU peak MiB"))):
            telemetry.columnconfigure(idx,weight=1);card=ttk.Frame(telemetry,style="Panel.TFrame",padding=10);card.grid(row=0,column=idx,sticky="nsew",padx=(0 if idx==0 else 4,0));ttk.Label(card,text=title,style="Muted.TLabel").pack(anchor="w");ttk.Label(card,textvariable=self.metrics[key],style="Card.TLabel").pack(anchor="w")
        toolbar=ttk.Frame(workspace);toolbar.grid(row=2,column=0,sticky="ew",pady=(0,6));toolbar.columnconfigure(0,weight=1);ttk.Label(toolbar,text="03 / CONVERSATION",style="Status.TLabel").grid(row=0,column=0,sticky="w")
        self.new_button=ttk.Button(toolbar,text="New chat",command=self.new_history);self.new_button.grid(row=0,column=1,padx=3);self.open_button=ttk.Button(toolbar,text="Open transcript",command=self.open_history);self.open_button.grid(row=0,column=2,padx=3);self.save_button=ttk.Button(toolbar,text="Save transcript",command=self.save_history);self.save_button.grid(row=0,column=3,padx=3)
        self.history_button=ttk.Button(toolbar,text="History",command=self.show_history);self.history_button.grid(row=0,column=4,padx=3)
        self.history_check=ttk.Checkbutton(toolbar,text="Save locally",variable=self.remember,command=self.toggle_history);self.history_check.grid(row=1,column=1,columnspan=2,sticky="w");ttk.Label(toolbar,textvariable=self.history_status,style="Caption.TLabel").grid(row=1,column=3,columnspan=2,sticky="e")
        chat=ttk.Frame(workspace,style="Panel.TFrame",padding=10);chat.grid(row=3,column=0,sticky="nsew");chat.rowconfigure(0,weight=1);chat.columnconfigure(0,weight=1)
        self.transcript=tk.Text(chat,state="disabled",bg=PANEL,fg=INK,relief="flat",highlightthickness=0,wrap="word",font=("TkDefaultFont",12),padx=14,pady=12,selectbackground=BORDER,insertbackground=INK);self.transcript.grid(row=0,column=0,sticky="nsew");scroll=ttk.Scrollbar(chat,orient="vertical",command=self.transcript.yview);scroll.grid(row=0,column=1,sticky="ns");self.transcript.configure(yscrollcommand=scroll.set)
        for role,color in (("user","#bcd8ff"),("assistant",ACCENT),("error",ERROR),("system",MUTED)):self.transcript.tag_configure(role,foreground=color,font=("TkDefaultFont",10,"bold"),spacing1=9)
        self.transcript.tag_configure("body",spacing3=12,lmargin1=14,lmargin2=14,rmargin=14);self._insert("system","Choose a model to begin. Conversation mode includes earlier successful turns from this model. A recognised model chat template is selected automatically; otherwise generic roles are used. Responses appear when generation completes.")
        composer=ttk.Frame(workspace,style="Panel.TFrame",padding=10);composer.grid(row=4,column=0,sticky="ew",pady=(10,0));composer.columnconfigure(0,weight=1)
        opts=ttk.Frame(composer,style="Panel.TFrame");self.conversation_options=opts;self.options_open=False;opts.grid(row=0,column=0,columnspan=2,sticky="ew");opts.columnconfigure(1,weight=1);opts.grid_remove()
        ttk.Label(opts,text="Mode",style="Muted.TLabel").grid(row=0,column=0,padx=(0,6));self.mode_box=ttk.Combobox(opts,textvariable=self.mode,values=MODES,state="readonly",width=32);self.mode_box.grid(row=0,column=1,sticky="ew",padx=(0,8));ttk.Label(opts,text="Max output tokens",style="Muted.TLabel").grid(row=0,column=2,padx=(0,6));self.max_entry=ttk.Entry(opts,textvariable=self.max_tokens,width=6);self.max_entry.grid(row=0,column=3)
        self.prompt=tk.Text(composer,height=4,bg=BG,fg=INK,insertbackground=INK,highlightbackground=BORDER,relief="flat",wrap="word",font=("TkDefaultFont",12),padx=10,pady=8);self.prompt.grid(row=1,column=0,sticky="ew",pady=(8,6));self.prompt.bind("<Control-Return>",lambda event:(self.send(),"break")[1])
        self.send_button=ttk.Button(composer,text="Generate ↗",style="Primary.TButton",command=self.send);self.send_button.grid(row=1,column=1,sticky="ns",padx=(8,0),pady=(8,6))
        self.spinner_text=tk.StringVar(r,value="")
        self.spinner_label=ttk.Label(composer,textvariable=self.spinner_text,style="Accent.TLabel");self.spinner_label.grid(row=2,column=0,columnspan=2,sticky="w",pady=(3,2));self.spinner_label.grid_remove()
        self.progress=ttk.Progressbar(composer,mode="indeterminate",length=130);self.progress.grid(row=3,column=0,sticky="ew",pady=(2,0));ttk.Label(composer,textvariable=self.progress_text,style="Muted.TLabel").grid(row=3,column=1,sticky="e",padx=(8,0));ttk.Label(composer,text="Ctrl+Enter to send · final response, not streamed",style="Muted.TLabel").grid(row=4,column=0,sticky="w",pady=(5,0));self.options_button=ttk.Button(composer,text="Chat options ▸",command=self.toggle_options);self.options_button.grid(row=4,column=1,sticky="e",pady=(5,0))
        ttk.Label(shell,textvariable=self.notice,style="Caption.TLabel",wraplength=1080,justify="left").grid(row=2,column=0,columnspan=3,sticky="ew",pady=(10,0))

    def toggle_options(self):
        self.options_open=not self.options_open
        if self.options_open:self.conversation_options.grid();self.options_button.configure(text="Chat options ▾")
        else:self.conversation_options.grid_remove();self.options_button.configure(text="Chat options ▸")

    def toggle_advanced(self):
        self.advanced_open=not self.advanced_open
        if self.advanced_open:self.advanced.grid();self.advanced_button.configure(text="Advanced settings ▾")
        else:self.advanced.grid_remove();self.advanced_button.configure(text="Advanced settings ▸")
    def choose_model(self):
        if self.busy or self.preparing or self.proc is not None:return
        f=filedialog.askopenfilename(title="Choose GGUF model",filetypes=[("GGUF language model","*.gguf"),("All files","*")])
        if f:
            if self.model.get()!=f and self.model.get():self.sha.set("")
            self.model.set(f);self.model_title.set(Path(f).name);self.prepare_load()
    def choose_nvrtc(self):
        f=filedialog.askopenfilename(title="Choose NVRTC DLL",filetypes=[("Windows DLL","*.dll"),("All files","*")])
        if f:self.nvrtc.set(f)
    def _model_gate_action(self):
        if self.info is not None:
            if not self.model_panel_open:self.toggle_model_panel()
        elif not (self.busy or self.preparing or self.loading):self.choose_model()

    def _sync_model_gate(self,ready):
        self.prompt.configure(state="normal" if ready and not self.busy and self.local_agent_window is None else "disabled")
        if self.preparing or self.loading:
            self.model_gate_text.set("Preparing your local model — please wait")
            self.gate_button.configure(text="Loading model…",state="disabled")
        elif ready:
            self.model_gate_text.set("Ready · "+self.model_title.get())
            self.gate_button.configure(text="Model settings",state="disabled" if self.busy else "normal")
        else:
            self.model_gate_text.set("Choose a local GGUF model before sending a message")
            self.gate_button.configure(text="Choose model",state="normal")
        if self.preparing or self.loading or self.busy:
            self.spinner_label.grid()
        else:self.spinner_text.set("");self.spinner_label.grid_remove()

    def _buttons(self):
        running=self.proc is not None and self.proc.poll() is None;blocked=running or self.preparing or self.loading;ready=self.info is not None and running and not self.loading
        self.select_button.configure(state="disabled" if blocked else "normal");self.start_button.configure(state="disabled" if blocked or not self.model.get() else "normal");self.stop_button.configure(state="normal" if blocked and self.local_agent_request is None else "disabled")
        self.local_agent_button.configure(state="disabled" if self.busy or self.preparing or self.loading else "normal")
        self._sync_model_gate(ready)
        self.manual_check.configure(state="disabled" if blocked else "normal")
        for i,w in enumerate(self.adv_fields):w.configure(state="normal" if not blocked and (i==0 or self.manual.get()) and not (sys.platform!="win32" and i in (3,5)) else "disabled")
        self.backend_box.configure(state="readonly" if not blocked and self.manual.get() else "disabled");self.nvrtc_btn.configure(state="normal" if not blocked and self.manual.get() and sys.platform=="win32" else "disabled")
        for w in (self.copy_url,self.copy_token,self.browser_button):w.configure(state="normal" if ready else "disabled")
        self.send_button.configure(state="normal" if ready and not self.busy else "disabled");self.mode_box.configure(state="readonly" if not self.busy else "disabled");self.max_entry.configure(state="normal" if not self.busy else "disabled")
        for w in (self.new_button,self.open_button,self.save_button,self.history_button,self.history_check,self.sidebar_new,self.project_new,self.chat_rename,self.chat_move,self.chat_delete,self.chat_list,self.project_box):w.configure(state="disabled" if self.busy else ("readonly" if w is self.project_box else "normal"))
        if self.local_agent_window is not None:self.local_agent_window.buttons()

    def local_agent_ready(self):
        return not self.busy and not self.loading and not self.preparing and self.info is not None and self.proc is not None and self.proc.poll() is None and self.port is not None and self.token is not None

    def open_local_agent(self):
        if self.busy or self.preparing or self.loading:return
        if self.local_agent_window is not None:
            self.local_agent_window.window.lift();return
        from .local_agent_dialog import LocalAssistantDialog
        self.local_agent_window=LocalAssistantDialog(self)

    def start_local_agent(self,dialog,workspace,files,question):
        if dialog is not self.local_agent_window or not self.local_agent_ready():return
        from .local_agent import ScopeError
        marker=object();self.local_agent_request=marker;self.busy=True
        session=self.session;port=self.port;token=self.token;context=self.info["context"]
        timeout=self.info["deadline_s"]+30
        output_limit=8 if self.info.get("placement",{}).get("disk_weights",0)>=8*1024**3 else 64
        self._buttons();dialog.set_pending(True)
        def run():
            try:
                result=workspace.summarize(files,question,port,token,allow_read=True,allow_local_model=True,context=context,max_output=output_limit,timeout=timeout)
                self.events.put(("assistant_result",session,marker,result))
            except Exception as exc:
                message=str(exc) if isinstance(exc,ScopeError) else "Local analysis refused. Check loaded context, tokenizer and engine readiness."
                status=getattr(exc,"status",None)
                self.events.put(("assistant_error",session,marker,message,not isinstance(exc,ScopeError) and status in (None,401,403,503)))
        threading.Thread(target=run,daemon=True).start()

    def _abort_local_agent(self,message):
        if self.local_agent_request is None:return
        self.local_agent_request=None;self.busy=False
        if self.local_agent_window is not None:self.local_agent_window.finish(message=message)

    def _complete_local_agent(self,marker,result=None,message=None):
        if self.local_agent_request is None or marker is not self.local_agent_request:return
        self.local_agent_request=None;self.busy=False
        self._buttons()
        if self.local_agent_window is not None:self.local_agent_window.finish(result,message)

    def prepare_load(self):
        if self.busy or self.preparing or self.proc is not None or not self.model.get():return
        path=Path(self.model.get());expected=self.sha.get().strip().lower()
        if expected and not re.fullmatch(r"[0-9a-f]{64}",expected):self.notice.set("Expected SHA-256 must contain exactly 64 hexadecimal digits.");return
        try:manual=AutoProfile(int(self.context.get()),int(self.ram.get()),int(self.gpu.get()),self.nvrtc.get().strip(),self.backend.get(),int(self.deadline.get()),"Manual hardware override") if self.manual.get() else None
        except ValueError:self.notice.set("Advanced hardware values must be integers.");return
        self.session+=1;session=self.session;cancel=threading.Event();self.cancel_prepare=cancel;self.preparing=True;self.info=None;self.profile=None;self.last_error="";self.auto_retry=False;self.connection.set("● Inspecting model");self.notice.set("Reading GGUF header, detecting hardware and verifying file SHA-256…");self.progress.configure(mode="determinate",maximum=100,value=0);self.progress_text.set("Inspecting");self.started_at=time.perf_counter();self._buttons()
        def worker():
            try:
                profile=manual or auto_profile(path)
                if profile.gpu_mib and profile.nvrtc_pins is None:
                    from .nvrtc_pins import calculate_pins
                    profile=replace(profile,nvrtc_pins=calculate_pins(profile.nvrtc))
                digest=hashlib.sha256();size=path.stat().st_size;done=0;last=0.0
                with path.open("rb") as f:
                    while block:=f.read(4*1024*1024):
                        if cancel.is_set():return
                        digest.update(block);done+=len(block);now=time.monotonic()
                        if now-last>.15:last=now;self.events.put(("hash_progress",session,100*done/size if size else 0))
                actual=digest.hexdigest()
                if expected and actual!=expected:raise ValueError("Model checksum differs from expected publisher checksum; loading refused.")
                if not cancel.is_set():self.events.put(("prepared",session,str(path),actual,profile))
            except Exception as exc:
                if not cancel.is_set():self.events.put(("prepare_error",session,str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def _start_engine(self,path,digest,profile):
        self.session+=1;self.preparing=False;self.loading=True;self.profile=profile;self.info=None;self._clear_metrics();self.health_inflight=False;self.sha.set(digest);self.context.set(str(profile.context));self.ram.set(str(profile.ram_mib));self.gpu.set(str(profile.gpu_mib));self.nvrtc.set(profile.nvrtc);self.backend.set(profile.backend);self.deadline.set(str(profile.deadline_s));self.config_text.set(f"{profile.backend} · {profile.context} context\n{profile.ram_mib} MiB RAM budget · {profile.gpu_mib} MiB GPU\nSHA-256: {digest[:14]}…")
        self.notice.set(profile.note);self.connection.set("● Loading engine");self.progress.configure(mode="indeterminate");self.progress.start(12);self.progress_text.set("Loading model");self.started_at=time.perf_counter()
        try:
            cmd=launch_command(path,digest,profile.context,profile.ram_mib,profile.gpu_mib,profile.nvrtc,backend=profile.backend,port=0,deadline_s=profile.deadline_s,desktop_private=True,pins=getattr(profile,"nvrtc_pins",None));token=secrets.token_urlsafe(32);env=dict(os.environ,NEURAFLUX_API_TOKEN=token);flags=getattr(subprocess,"CREATE_NO_WINDOW",0) if sys.platform=="win32" else 0
            env.pop("NEURAFLUX_API_HISTORY_DB",None);env.pop("NEURAFLUX_REDIS_URL",None)
            child=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding="utf-8",errors="replace",creationflags=flags)
        except Exception as exc:self.loading=False;self._idle(f"Cannot start engine: {exc}");return
        self.proc=child;self.port=None;self.token=token;session=self.session;self._buttons()
        def read():
            with child.stderr as stream:
                for line in stream:self.events.put(("log",session,line.strip()))
            self.events.put(("exited",session,child.wait()))
        def wait_ready():
            try:
                with child.stdout as stream:line=stream.readline(4096)
                if not line or child.poll() is not None:return
                port=parse_ready(line,child.pid,digest)
                if child.poll() is not None:return
                info=local_api(port,token,"/gui/status",timeout=5,private=True)
                if info.get("status")!="ready" or info.get("model_sha256")!=digest:raise RuntimeError("Unexpected engine status")
                self.events.put(("ready",session,port,info))
            except Exception as exc:self.events.put(("startup_error",session,str(exc)))
        threading.Thread(target=read,daemon=True).start();threading.Thread(target=wait_ready,daemon=True).start()

    def _clear_metrics(self):
        for value in self.metrics.values():value.set("—")

    def _idle(self,message):
        self.progress.stop();self.progress.configure(mode="determinate",value=0);self.progress_text.set("Idle");self.started_at=None;self.connection.set("● No model loaded");self.notice.set(message);self.endpoint.set("Start a model to enable the local API");self.info=None;self.token=None;self.port=None;self.busy=False;self.health_inflight=False;self._clear_metrics();self._buttons()
    def stop(self):
        self.session+=1
        if self.cancel_prepare:self.cancel_prepare.set()
        self.preparing=False;self.loading=False
        if self.local_agent_request is not None:self._abort_local_agent("Local analysis stopped; no result retained.")
        elif self.busy:self._add("error","Generation canceled: engine stopped.",self.request_mode,self.request_sha)
        child=self.proc;self.proc=None
        if child is not None and child.poll() is None:
            # Parent-owned stdin EOF signals the real Python child even when
            # Windows venv uses an intermediate executable/redirector.
            if child.stdin and not child.stdin.closed:child.stdin.close()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc=child;self.loading=True;self._idle("Stopping engine after its current guarded step…")
                def finish_stop():
                    if self.closed:return
                    if child.poll() is None:self.root.after(200,finish_stop);return
                    if self.proc is child:self.proc=None;self.loading=False;self._idle("Engine stopped. Choose or restart a model to continue.")
                self.root.after(200,finish_stop);return
        self._idle("Engine stopped. Choose or restart a model to continue.")

    def _insert(self,role,value):
        self.transcript.configure(state="normal");head={"user":"YOU","assistant":"NEURAFLUX","error":"REQUEST REFUSED","system":"LOCAL STUDIO"}[role];self.transcript.insert("end",head+"\n",role);self.transcript.insert("end",(value or "(Empty text continuation)")+"\n\n","body");self.transcript.configure(state="disabled");self.transcript.see("end")
    def _add(self,role,value,mode,sha):
        turn={"role":role,"text":value,"mode":mode,"model_sha256":sha};self.turns.append(turn);self._insert(role,value)
        if self.remember.get():self.persist_turn(turn)
    def toggle_model_panel(self):
        self.model_panel_open=not self.model_panel_open
        if self.model_panel_open:self.model_panel.grid();self.telemetry.grid()
        else:self.model_panel.grid_remove();self.telemetry.grid_remove()

    def _current_project(self):return self.project_ids.get(self.project_filter.get())

    def refresh_sidebar(self):
        self.sidebar_refreshing=True
        old_state=str(self.chat_list.cget('state'))
        self.chat_list.configure(state='normal')
        try:
            if self.journal is None:return
            old=self.project_filter.get();self.project_ids={"All chats":None,"Unassigned":None}
            self.project_ids.update({name:ident for ident,name in self.journal.projects()})
            if old not in self.project_ids:old="All chats"
            self.project_box.configure(values=tuple(self.project_ids));self.project_filter.set(old)
            self.chat_rows=self.journal.list_chats(self._current_project(),all_chats=old=="All chats")
            self.chat_list.delete(0,"end")
            for idx,(ident,title,project,updated,name) in enumerate(self.chat_rows):
                self.chat_list.insert("end",("["+name+"] " if name and old=="All chats" else "")+title)
                if ident==self.history_id:self.chat_list.selection_set(idx);self.chat_list.see(idx)
        except Exception:self.history_status.set("Saved chat list unavailable")
        finally:self.chat_list.configure(state=old_state);self.sidebar_refreshing=False

    def select_sidebar_chat(self,event=None):
        if self.sidebar_refreshing or self.busy or self.journal is None or not self.chat_list.curselection():return
        ident=self.chat_rows[self.chat_list.curselection()[0]][0]
        if ident==self.history_id:return
        try:
            if not self.remember.get() and self.turns and not messagebox.askyesno("Switch chat?","Private unsaved turns will be lost from this view. Continue?"):self.refresh_sidebar();return
            turns=validate_history({"format":"neuraflux-desktop-history-v1","turns":self.journal.turns(ident)})
            self.history_id=ident;self._replace_history(turns);self.history_status.set("Saved chat opened");self.refresh_sidebar()
        except Exception:self.history_status.set("Saved conversation invalid")

    def new_project(self):
        if self.journal is None or self.busy:return
        name=simpledialog.askstring("New project","Project name (local only)",parent=self.root)
        if name is None:return
        try:self.journal.create_project(name);self.refresh_sidebar();self.project_filter.set(name.strip());self.refresh_sidebar()
        except Exception:self.history_status.set("Project could not be created")

    def rename_current(self):
        if self.journal is None or self.busy:return
        title=simpledialog.askstring("Rename chat","Conversation title",parent=self.root)
        if title is None:return
        try:self.journal.rename_chat(self.history_id,title);self.refresh_sidebar()
        except Exception:self.history_status.set("No saved chat selected or title invalid")

    def move_current(self):
        if self.journal is None or self.busy:return
        if self.project_filter.get()=="All chats":self.history_status.set("Select a destination project or Unassigned");return
        try:self.journal.move_chat(self.history_id,self._current_project());self.refresh_sidebar()
        except Exception:self.history_status.set("Saved chat could not be moved")

    def delete_current(self):
        if self.journal is None or self.busy:return
        if not messagebox.askyesno("Delete saved chat?","Delete this chat from local SQLite? Redis copies, if enabled, expire separately. Cannot be undone."):return
        try:self.journal.delete_conversation(self.history_id);self.history_id=session_id();self._replace_history([]);self.refresh_sidebar()
        except Exception:self.history_status.set("Local deletion failed")

    def update_action(self):
        if self.update_busy or self.local_agent_request is not None:return
        if self.downloaded_update is not None:
            if self.busy or self.loading or self.preparing or self.proc is not None:
                self.notice.set("Stop the current model before opening the verified installer.");return
            update,path=self.downloaded_update
            if not messagebox.askyesno("Install Neuraflux update?",f"Open verified {update.tag} installer? This is a new installation, not an overwrite. Windows Setup is unsigned; keep OS protections enabled. Your models and local history are outside the installation."):return
            try:
                open_verified_installer(path,update)
                self.notice.set("Verified installer opened. Complete installation in its own window.")
            except Exception:self.notice.set("Could not open verified installer; file retained in updates directory.")
            return
        self.update_busy=True;self.update_status.set("Checking…" if self.available_update is None else "Downloading…")
        candidate=self.available_update
        def work():
            try:
                if candidate is None:self.events.put(("update_checked",None,check_update()))
                else:self.events.put(("update_downloaded",None,candidate,download_update(candidate,update_directory())))
            except Exception:self.events.put(("update_failed",None))
        threading.Thread(target=work,daemon=True).start()
    def persist_turn(self,turn):
        if self.journal is None:return
        try:
            self.journal.append(self.history_id,"turn",turn,project=bool(self.redis_url),chat_project=self._current_project());self.refresh_sidebar()
            self.history_status.set("Saved locally"+(" / Redis queued" if self.redis_url else ""))
            if self.redis_url and not self.relay_busy:
                self.relay_busy=True;journal=self.journal;url=self.redis_url
                def project():
                    client=None
                    try:
                        client=redis_client(url);flush(journal,client);result="Saved locally / Redis pending" if journal.pending(1)[1] else "Saved locally / Redis cache updated"
                    except Exception:result="Saved locally / Redis pending"
                    finally:
                        if client is not None:client.close()
                        self.events.put(("history_relay",None,result))
                threading.Thread(target=project,daemon=True).start()
        except Exception:self.history_status.set("Local history NOT saved; export transcript")
    def toggle_history(self):
        if self.busy:return
        # Never backfill the private portion of a conversation automatically.
        self.history_id=session_id()
        if self.remember.get():
            try:self.journal=Journal(os.environ.get("NEURAFLUX_DESKTOP_HISTORY_DB") or default_path());self.history_status.set("Local history on (future turns only)")
            except Exception:self.remember.set(False);self.history_status.set("Local history unavailable")
        else:self.history_status.set("Local history off; existing history retained")
        self.refresh_sidebar()
    def show_history(self):
        if self.busy or self.journal is None:return
        try:rows=self.journal.conversations()
        except Exception:self.history_status.set("History unavailable");return
        if not rows:self.history_status.set("No saved conversations");return
        window=tk.Toplevel(self.root);window.title("Saved local conversations");window.geometry("550x330")
        box=tk.Listbox(window);box.pack(fill="both",expand=True,padx=12,pady=12)
        for ident,created,count in rows:box.insert("end",f"{time.strftime('%Y-%m-%d %H:%M',time.localtime(created/1000))} | {count} events | {ident[:8]}")
        def resume():
            if not box.curselection():return
            if self.busy:return
            ident=rows[box.curselection()[0]][0]
            try:
                turns=validate_history({"format":"neuraflux-desktop-history-v1","turns":self.journal.turns(ident)})
                if self.turns and not messagebox.askyesno("Open saved chat?","Replace the current view? Unsaved private turns will not be retained.",parent=window):return
                self.history_id=ident;self._replace_history(turns);window.destroy();self.history_status.set("Saved chat opened")
            except Exception:self.history_status.set("Saved conversation invalid")
        def delete():
            if self.busy or not box.curselection():return
            ident=rows[box.curselection()[0]][0]
            if not messagebox.askyesno("Delete saved chat?","Remove this conversation from SQLite? Redis copies, if enabled, expire separately. This cannot be undone.",parent=window):return
            try:
                self.journal.delete_conversation(ident)
                if self.history_id==ident:self.history_id=session_id();self._replace_history([]);self.refresh_sidebar()
                window.destroy();self.history_status.set("Saved local conversation deleted")
            except Exception:self.history_status.set("Local deletion failed")
        ttk.Button(window,text="Open selected chat",command=resume).pack(pady=5)
        ttk.Button(window,text="Delete saved local chat",command=delete).pack(pady=5)
        box.bind("<Double-Button-1>",lambda event:resume())
    def send(self):
        if self.busy or self.local_agent_window is not None or self.info is None or self.proc is None:return
        if len(self.turns)>HISTORY_LIMIT-2:self.notice.set("Conversation is full. Save it and start a new chat.");return
        value=self.prompt.get("1.0","end-1c");mode=self.mode.get();sha=self.info["model_sha256"]
        notices=[]
        try:route,payload=make_payload(value,mode,self.turns,sha,int(self.max_tokens.get()),self.info["context"],self.info["vocabulary"],self.info.get("chat_template"),notices)
        except (ValueError,TypeError,RecursionError,UnicodeError) as exc:self.notice.set(str(exc));return
        if self.info.get("prefix_cache") and mode==MODES[0]:payload["cache_session"]=self.cache_session
        self.request_mode=mode;self.request_sha=sha;self._add("user",value,mode,sha);self.prompt.delete("1.0","end");self.busy=True;self.started_at=time.perf_counter();self._clear_metrics();self.metrics["elapsed"].set("0");self.progress.configure(mode="indeterminate");self.progress.start(12);self.progress_text.set("Generating…");self.request_notice=" ".join(notices);self.notice.set("Generation in progress; complete response, not streamed tokens. "+self.request_notice);self._buttons()
        session=self.session;port=self.port;token=self.token;timeout=self.info["deadline_s"]+30
        def run():
            try:self.events.put(("result",session,local_api(port,token,route,payload,timeout=timeout,private=True)))
            except Exception as exc:self.events.put(("request_error",session,str(exc),getattr(exc,"status",None)))
        threading.Thread(target=run,daemon=True).start()
    def _generation_done(self,result):
        if result.get("object")=="chat.completion":
            output=result["choices"][0]["message"]["content"];result=result["neuraflux"]
        else:output=result.get("text") if isinstance(result.get("text"),str) else json.dumps(result["tokens"])
        self._add("assistant",output,self.request_mode,self.request_sha);self.metrics["rate"].set(format_metric(result.get("tokens_per_generation_s")));self.metrics["count"].set(str(len(result["tokens"])));self.metrics["elapsed"].set(format_metric(result.get("generation_s")));self.metrics["ram"].set(format_metric(result.get("host_available_min_mib")))
        peak=result.get("gpu_peak_payload_bytes");self.metrics["gpu"].set(format_metric(peak/1048576 if peak is not None else None));self.notice.set(f"Completed · {len(result['tokens'])} tokens. GPU metric is tracked payload; RAM is minimum physically available for this request. "+self.request_notice+(f" Reused {result['prefix_cache_tokens']} cached prompt tokens." if result.get("prefix_cache_tokens") else "")+(" Generated control delimiters neutralized." if result.get("neutralized_control_delimiters") else ""));self._finish_request()
    def _finish_request(self):
        self.busy=False;self.started_at=None;self.progress.stop();self.progress.configure(mode="determinate",value=0);self.progress_text.set("Ready");self._buttons();self.refresh_sidebar()
    def poll(self):
        if self.closed:return
        try:
            while True:
                kind,session,*data=self.events.get_nowait()
                if kind=="update_failed":
                    self.update_busy=False;self.update_status.set("Updates" if self.available_update is None else "Retry download");self.notice.set("Update check or download failed; no installer executed.");continue
                if kind=="update_checked":
                    self.update_busy=False;self.available_update=data[0]
                    self.update_status.set("Download update" if data[0] else "Updates")
                    self.notice.set(f"{data[0].tag} available ({'prerelease' if data[0].prerelease else 'release'}); click Download update to verify the installer." if data[0] else "You have the newest available version for this platform.");continue
                if kind=="update_downloaded":
                    self.update_busy=False;self.downloaded_update=(data[0],data[1]);self.update_status.set("Install update")
                    self.notice.set("Update downloaded and verified against both published SHA-256 values. Click Install update when your model is stopped.");continue
                if kind=="history_relay":
                    self.relay_busy=False;self.history_status.set(data[0]);continue
                if session!=self.session:continue
                if kind=="hash_progress":self.progress.configure(value=data[0]);self.progress_text.set(f"Hash {data[0]:.0f}%")
                elif kind=="prepared":self._start_engine(*data)
                elif kind=="prepare_error":self.preparing=False;self._idle(f"Model not loaded: {data[0]}")
                elif kind=="log":self.last_error=data[0]
                elif kind=="ready":
                    if self.proc is None or self.proc.poll() is not None or not self.loading:continue
                    self.port=data[0];self.info=data[1];self.loading=False;self.last_health_check=time.monotonic();self.started_at=None;self.progress.stop();self.progress.configure(mode="determinate",value=0);self.progress_text.set("Ready");self.connection.set("● Engine ready");self.endpoint.set(f"http://127.0.0.1:{self.port}");self.max_tokens.set(str(min(8 if self.info.get("placement",{}).get("disk_weights",0)>=8*1024**3 else 64,max(1,self.info["context"]//4))));self.metrics["ram"].set(format_metric(self.info.get("host_available_mib")));peak=self.info.get("gpu_peak_payload_bytes");self.metrics["gpu"].set(format_metric(peak/1048576 if peak is not None else None));self.notice.set(("Ready · verified Yi chat template selected automatically. " if self.info.get("chat_template") else "Ready · no supported model template; conversation uses generic text roles. ")+(self.profile.note if self.profile else ""));self._buttons()
                elif kind=="startup_error":self.stop();self.notice.set(f"Engine status unavailable: {data[0]}")
                elif kind=="exited":
                    self.session+=1;self.proc=None;self.preparing=False
                    if self.loading and self.profile and self.profile.gpu_mib and not self.manual.get() and not self.auto_retry and any(word in self.last_error.lower() for word in ("cuda","nvrtc","gpu")):
                        self.auto_retry=True;profile=replace(self.profile,gpu_mib=0,nvrtc="",nvrtc_pins=None,note=f"Automatic CUDA admission failed ({self.last_error}); retried once with CPU/RAM/file-backed mode.");self._start_engine(self.model.get(),self.sha.get(),profile);continue
                    self.loading=False
                    if self.local_agent_request is not None:self._abort_local_agent("Local engine exited; no result retained.")
                    elif self.busy:self._add("error","Engine exited before the response completed.",self.request_mode,self.request_sha)
                    self._idle(f"Engine exited (code {data[0]}). {self.last_error or 'Check RAM, model compatibility or hardware setup.'}")
                elif kind=="health":
                    self.health_inflight=False
                    if data[0]==503 and self.info is not None:
                        self.stop();self.notice.set("Local engine faulted; restart to restore readiness.")
                elif kind=="assistant_result":
                    if self.proc is not None and self.proc.poll() is None:self._complete_local_agent(data[0],result=data[1])
                elif kind=="assistant_error":
                    if data[0] is not self.local_agent_request:continue
                    self._complete_local_agent(data[0],message=data[1])
                    if data[2]:self.stop()
                elif kind=="result":
                    if self.busy and self.local_agent_request is None and self.proc is not None and self.proc.poll() is None:self._generation_done(data[0])
                elif kind=="request_error":
                    if not self.busy or self.local_agent_request is not None:continue
                    self._add("error",data[0],self.request_mode,self.request_sha);self._clear_metrics();self._finish_request()
                    if data[1] in (401,403,503,None):
                        self.stop();self.notice.set(data[0]+" · Engine stopped; restart to restore readiness.")
                    else:self.notice.set(data[0]+" · Check context, hardware, tokenizer or use token IDs.")
        except queue.Empty:pass
        if self.info is not None and not self.busy and not self.health_inflight and time.monotonic()-self.last_health_check>=5:
            self.last_health_check=time.monotonic();self.health_inflight=True;session=self.session;port=self.port;token=self.token
            def check_health():
                code=200
                try:local_api(port,token,"/health",timeout=2,private=True)
                except LocalAPIError as exc:code=exc.status
                except Exception:code=None  # external client may own serial engine; timeout is not proof of failure
                self.events.put(("health",session,code))
            threading.Thread(target=check_health,daemon=True).start()
        if self.preparing or self.loading or self.busy:
            self.spinner_frame=(self.spinner_frame+1)%3
            dots=("● · ·","· ● ·","· · ●")[self.spinner_frame]
            elapsed=time.perf_counter()-self.started_at if self.started_at is not None else 0
            phase="Analysing selected files" if self.local_agent_request is not None else ("Thinking" if self.busy else ("Checking model file" if self.preparing else "Loading model"))
            self.spinner_text.set(f"{dots}  {phase} · {elapsed:.1f}s")
            if not self.preparing:self.progress_text.set(f"{phase} · {elapsed:.1f}s")
            if self.busy:self.metrics["elapsed"].set(f"{elapsed:.1f}")
        else:self.spinner_text.set("")
        self.after_id=self.root.after(100,self.poll)
    def _replace_history(self,turns):
        self.cache_session=session_id();self.turns=turns;self.transcript.configure(state="normal");self.transcript.delete("1.0","end");self.transcript.configure(state="disabled")
        for turn in turns:self._insert(turn["role"],turn["text"])
        if not turns:self._insert("system","New conversation. Choose a model before sending a message." if self.info is None else "New conversation. No previous turns will be sent.")
    def new_history(self):
        if not self.busy and (not self.turns or messagebox.askyesno("New chat?","Start a new chat? Saved history remains available.")):
            self.history_id=session_id();self._replace_history([]);self.refresh_sidebar()
    def save_history(self):
        if self.busy:return
        path=filedialog.asksaveasfilename(title="Save local transcript",defaultextension=".json",filetypes=[("Neuraflux transcript","*.json")])
        if not path:return
        try:
            document={"format":"neuraflux-desktop-history-v1","turns":self.turns};validate_history(document);raw=json.dumps(document,ensure_ascii=False,indent=2).encode("utf-8")
            if len(raw)>HISTORY_BYTES:raise ValueError("Transcript too large.")
            save_private_atomic(path,raw);self.notice.set("Transcript saved locally with private file permissions. No credentials were included.")
        except (OSError,ValueError) as exc:self.notice.set(f"Cannot save transcript: {exc}")
    def open_history(self):
        if self.busy:return
        if self.turns and not messagebox.askyesno("Replace current chat?","Opening a transcript replaces the current view. Save the current conversation first if needed."):return
        path=filedialog.askopenfilename(title="Open local transcript",filetypes=[("Neuraflux transcript","*.json")])
        if not path:return
        try:
            with Path(path).open("rb") as f:raw=f.read(HISTORY_BYTES+1)
            if len(raw)>HISTORY_BYTES:raise ValueError("Transcript too large.")
            self.history_id=session_id();self._replace_history(validate_history(json.loads(raw)));
            if self.remember.get():
                for turn in self.turns:self.persist_turn(turn)
            self.notice.set("Transcript opened. Conversation mode sends only successful turns for the same verified model.")
        except (OSError,ValueError,TypeError,RecursionError,UnicodeError) as exc:self.notice.set(f"Transcript refused: {exc}")
    def copy_endpoint(self):
        if self.port and self.info:self.root.clipboard_clear();self.root.clipboard_append(f"http://127.0.0.1:{self.port}");self.notice.set("Local API endpoint copied.")
    def copy_bearer(self):
        if self.token and self.info:self.root.clipboard_clear();self.root.clipboard_append(self.token);self.notice.set("Bearer token copied. Clear your clipboard after use; never share externally.")
    def open_browser(self):
        if self.port and self.info:
            try:webbrowser.open_new_tab(f"http://127.0.0.1:{self.port}/gui/")
            except webbrowser.Error:self.notice.set(f"Optional browser: http://127.0.0.1:{self.port}/gui/")
    def close(self):
        if (self.proc is not None or self.preparing) and not messagebox.askyesno("Close Neuraflux?","Closing stops the local engine. Saved local history remains available; private turns are not saved."):return
        self.stop();self.dispose()
    def dispose(self):
        self.closed=True
        try:self.root.after_cancel(self.after_id)
        except tk.TclError:pass
        self.root.destroy()
