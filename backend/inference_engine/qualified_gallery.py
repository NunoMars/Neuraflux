"""Qualified model gallery; download only on explicit click and confirmation."""
import queue,threading,time,tkinter as tk,webbrowser,shutil
from tkinter import ttk,filedialog,messagebox
from .qualified_models import QUALIFIED_MODELS,download_qualified,DISK_RESERVE,GIB

class QualifiedGallery:
    def __init__(self,studio):
        self.studio=studio;self.root=studio.root;self.closed=False;self.closing=False;self.busy=False;self.cancel_flag=None;self.events=queue.Queue();self.poll_id=None
        self.window=tk.Toplevel(self.root);self.window.title('Qualified models');self.window.geometry('880x540');self.window.minsize(720,460);self.window.protocol('WM_DELETE_WINDOW',self.close)
        panel=ttk.Frame(self.window,padding=14);panel.pack(fill='both',expand=True);panel.columnconfigure(0,weight=1);panel.rowconfigure(2,weight=1)
        ttk.Label(panel,text='Select a tested model',font=('TkDefaultFont',15,'bold')).grid(row=0,column=0,sticky='w')
        self.hardware=tk.StringVar(self.window,value='Checking available hardware…');ttk.Label(panel,textvariable=self.hardware,wraplength=790).grid(row=1,column=0,columnspan=2,sticky='ew',pady=(4,8))
        self.tree=ttk.Treeview(panel,columns=('name','size','quant','licence'),show='headings',selectmode='browse',height=6)
        for name,title,width in (('name','Model',310),('size','Download (GiB)',110),('quant','Format',90),('licence','Licence',110)):
            self.tree.heading(name,text=title);self.tree.column(name,width=width,stretch=name=='name')
        for i,m in enumerate(QUALIFIED_MODELS):self.tree.insert('','end',iid=str(i),values=(f'{m.title} · {m.parameters}',f'{m.size/GIB:.2f}',m.quant,m.licence))
        self.tree.grid(row=2,column=0,columnspan=2,sticky='nsew');self.tree.bind('<<TreeviewSelect>>',lambda _:self.selection())
        self.detail=tk.StringVar(self.window,value='Choose a card to learn what has actually been tested. Nothing downloads automatically.');ttk.Label(panel,textvariable=self.detail,wraplength=790,justify='left').grid(row=3,column=0,columnspan=2,sticky='ew',pady=8)
        self.progress=ttk.Progressbar(panel,mode='determinate',maximum=100);self.progress.grid(row=4,column=0,columnspan=2,sticky='ew')
        self.status=tk.StringVar(self.window,value='Ready. Models are downloaded directly from the pinned Hugging Face repository.');ttk.Label(panel,textvariable=self.status,wraplength=790,justify='left').grid(row=5,column=0,columnspan=2,sticky='ew',pady=(4,8))
        buttons=ttk.Frame(panel);buttons.grid(row=6,column=0,columnspan=2,sticky='e');self.card_button=ttk.Button(buttons,text='Source and licence',command=self.open_card,state='disabled');self.card_button.pack(side='left',padx=4)
        self.download_button=ttk.Button(buttons,text='Download and load',command=self.begin_download,state='disabled');self.download_button.pack(side='left',padx=4);self.cancel_button=ttk.Button(buttons,text='Cancel download',command=self.cancel,state='disabled');self.cancel_button.pack(side='left',padx=4);ttk.Button(buttons,text='Close',command=self.close).pack(side='left',padx=4)
        self.poll_id=self.window.after(80,self.poll)
        def hardware():
            try:
                from .auto_profile import probe_gpu
                from .standalone import available_ram,MIB
                free,name=probe_gpu();ram=available_ram()/MIB;self.events.put(('hardware',f'Available RAM: {ram/1024:.1f} GiB · VRAM: {free/1024:.1f} GiB ({name}). Actual compatibility is verified after download.'))
            except Exception:self.events.put(('hardware','Hardware estimate unavailable. The loader independently checks compatibility and physical reserves.'))
        threading.Thread(target=hardware,daemon=True).start()
    def selected(self):
        item=self.tree.selection();return QUALIFIED_MODELS[int(item[0])] if item else None
    def selection(self):
        m=self.selected()
        self.download_button.configure(state='normal' if m and not self.busy else 'disabled');self.card_button.configure(state='normal' if m and not self.busy else 'disabled')
        if m:self.detail.set(f'{m.title} — {m.parameters} parameters · {m.quant}\nUses: {m.capability}\nMeasured evidence: {m.evidence}\nLimits: {m.limitation}\nLicence: {m.licence} · File {m.size/GIB:.2f} GiB ({m.size:,} bytes) (+ {DISK_RESERVE/GIB:.0f} GiB free-space reserve).')
    def open_card(self):
        m=self.selected()
        if m and not self.busy:webbrowser.open(m.card)
    def begin_download(self):
        m=self.selected()
        if not m or self.busy or self.closed:return
        if self.studio.busy or self.studio.preparing or self.studio.loading or self.studio.proc is not None:self.status.set('Stop the current model before selecting another.');return
        folder=filedialog.askdirectory(parent=self.window,title='Choose the local model storage directory')
        if not folder:return
        try:free=shutil.disk_usage(folder).free/GIB
        except OSError:self.status.set('Cannot read free space in this directory.');return
        if not messagebox.askyesno('Download model?',f'{m.title} · {m.size/GIB:.2f} GiB ({m.size:,} bytes) from Hugging Face.\nLicence: {m.licence}\nDestination: {folder}\nAvailable: {free:.2f} GiB. If a new transfer is needed, at least {DISK_RESERVE/GIB:.0f} GiB remains free. Old marked interrupted transfers older than 24h may be cleared, never existing models.\n\nDownload, verify SHA-256, then load locally?',parent=self.window):return
        self.busy=True;self.cancel_flag=threading.Event();flag=self.cancel_flag;self.download_button.configure(state='disabled');self.card_button.configure(state='disabled');self.cancel_button.configure(state='normal');self.tree.configure(selectmode='none');self.progress.configure(value=0);self.status.set('Checking disk space and existing file…')
        def worker():
            last=0.0
            def update(done,total,label):
                nonlocal last
                now=time.monotonic()
                if now-last>=.2 or done==total:last=now;self.events.put(('progress',(done,total,label)))
            try:path=download_qualified(m,folder,cancel=flag,progress=update);self.events.put(('success',(path,m.sha256)))
            except Exception as e:self.events.put(('error',str(e)[:250]))
        threading.Thread(target=worker,daemon=True).start()
    def cancel(self):
        if self.cancel_flag:self.cancel_flag.set();self.status.set('Cancelling; temporary download will be removed.');self.cancel_button.configure(state='disabled')
    def poll(self):
        if self.closed:return
        try:
            while True:
                kind,data=self.events.get_nowait()
                if kind=='hardware':self.hardware.set(data)
                elif kind=='progress':done,total,label=data;self.progress.configure(value=100*done/total);self.status.set(f'{label}: {done/GIB:.2f} / {total/GIB:.2f} GiB')
                elif kind=='error':
                    self.busy=False;self.tree.configure(selectmode='browse');self.cancel_button.configure(state='disabled');self.status.set(data)
                    if self.closing:self.close();return
                    self.selection()
                elif kind=='success':
                    self.busy=False;self.tree.configure(selectmode='browse');self.cancel_button.configure(state='disabled');path,sha=data
                    if self.closing:self.close();return
                    if self.cancel_flag and self.cancel_flag.is_set():self.status.set('Verified model saved; automatic loading cancelled.');self.selection();continue
                    if self.studio.busy or self.studio.preparing or self.studio.loading or self.studio.proc is not None:self.status.set(f'Verified model saved at {path}. Stop the current engine to load it.');self.selection();continue
                    self.close();self.studio._load_verified_model_file(str(path),sha);return
        except queue.Empty:pass
        self.poll_id=self.window.after(80,self.poll)
    def close(self,*,force=False):
        if self.closed:return
        if self.busy and not force:
            self.closing=True;self.cancel();return
        self.closed=True
        if self.cancel_flag:self.cancel_flag.set()
        if self.poll_id is not None:
            try:self.window.after_cancel(self.poll_id)
            except tk.TclError:pass
        if getattr(self.studio,'gallery_dialog',None) is self:self.studio.gallery_dialog=None
        self.window.destroy()
