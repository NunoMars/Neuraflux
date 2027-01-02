"""Local model library dialog. Explicit directory, read-only estimates."""
import queue,threading,tkinter as tk
from tkinter import ttk,filedialog
from .model_catalog import scan_folder


class ModelCatalogDialog:
    def __init__(self,studio):
        self.studio=studio;self.root=studio.root;self.closed=False;self.busy=False;self.entries=[];self.events=queue.Queue();self.poll_id=None
        self.window=tk.Toplevel(self.root);self.window.title('Local model library');self.window.geometry('900x480');self.window.minsize(720,350);self.window.protocol('WM_DELETE_WINDOW',self.close)
        panel=ttk.Frame(self.window,padding=12);panel.pack(fill='both',expand=True);panel.columnconfigure(0,weight=1);panel.rowconfigure(2,weight=1)
        ttk.Label(panel,text='Select a local folder to inspect GGUF compatibility and memory placement.').grid(row=0,column=0,sticky='w')
        self.browse=ttk.Button(panel,text='Choose model folder',command=self.choose_folder);self.browse.grid(row=0,column=1,sticky='e',padx=(8,0))
        self.status=tk.StringVar(self.window,value='No files inspected. No download or model loading occurs here.');ttk.Label(panel,textvariable=self.status,wraplength=790).grid(row=1,column=0,columnspan=2,sticky='ew',pady=8)
        table=ttk.Frame(panel);table.grid(row=2,column=0,columnspan=2,sticky='nsew');table.columnconfigure(0,weight=1);table.rowconfigure(0,weight=1)
        self.tree=ttk.Treeview(table,columns=('name','size','quant','plan','status'),show='headings',selectmode='browse',height=10)
        for name,title,width in (('name','Model file',275),('size','MiB',65),('quant','Format',90),('plan','Weights GPU / RAM / disk MiB',215),('status','Compatibility',150)):
            self.tree.heading(name,text=title);self.tree.column(name,width=width,minwidth=60,stretch=name in ('name','plan'))
        self.tree.grid(row=0,column=0,sticky='nsew');scroll=ttk.Scrollbar(table,orient='vertical',command=self.tree.yview);scroll.grid(row=0,column=1,sticky='ns');self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind('<<TreeviewSelect>>',lambda _:self.selection());self.tree.bind('<Double-1>',lambda _:self.load_selected())
        self.detail=tk.StringVar(self.window,value='Estimates are not guarantees; actual load checks file integrity and free memory.');ttk.Label(panel,textvariable=self.detail,wraplength=790).grid(row=3,column=0,columnspan=2,sticky='ew',pady=8)
        ttk.Button(panel,text='Qualified model downloads',command=studio.open_qualified_gallery).grid(row=5,column=0,sticky='w',pady=(6,0))
        self.load=ttk.Button(panel,text='Load selected model',command=self.load_selected,state='disabled');self.load.grid(row=4,column=0,sticky='e');ttk.Button(panel,text='Close',command=self.close).grid(row=4,column=1,sticky='e',padx=(6,0))
        self.poll_id=self.window.after(80,self.poll)
    def choose_folder(self):
        if self.busy or self.closed:return
        directory=filedialog.askdirectory(parent=self.window,title='Choose the folder containing local GGUF models')
        if not directory:return
        self.busy=True;self.browse.configure(state='disabled');self.load.configure(state='disabled');self.tree.delete(*self.tree.get_children());self.entries=[];self.status.set('Inspecting local headers and estimating resource requirements…')
        def worker():
            try:self.events.put(('success',scan_folder(directory)))
            except (OSError,ValueError,RuntimeError) as e:self.events.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        if self.closed:return
        try:
            kind,data=self.events.get_nowait();self.busy=False;self.browse.configure(state='normal')
            if kind=='error':self.status.set('Cannot inspect folder: '+data)
            else:
                self.entries,truncated=data
                for i,r in enumerate(self.entries):
                    plan=f'{r.gpu_mib:,} / {r.ram_mib:,} / {r.disk_mib:,}' if r.status=='Estimated fit' else '—'
                    self.tree.insert('', 'end', iid=str(i),values=(r.path.name,f'{r.size_mib:,}',r.quants,plan,r.status))
                self.status.set(f'{len(self.entries)} local model(s) inspected.'+(' First 64 shown; choose a smaller folder.' if truncated else ''))
        except queue.Empty:pass
        self.poll_id=self.window.after(80,self.poll)
    def selection(self):
        selected=self.tree.selection();r=self.entries[int(selected[0])] if selected else None
        self.load.configure(state='normal' if r and r.status=='Estimated fit' and not self.busy else 'disabled')
        if r:self.detail.set(f'{r.architecture} · context {r.context or "unknown"} · {r.reason}')
    def load_selected(self):
        selected=self.tree.selection()
        if not selected or self.busy or self.closed:return
        r=self.entries[int(selected[0])]
        if r.status!='Estimated fit':return
        if self.studio.busy or self.studio.preparing or self.studio.proc is not None:self.detail.set('Stop the current engine before loading another model.');return
        self.close();self.studio._load_model_file(str(r.path))
    def close(self):
        if self.closed:return
        self.closed=True
        if self.poll_id is not None:
            try:self.window.after_cancel(self.poll_id)
            except tk.TclError:pass
        if getattr(self.studio,'catalog_dialog',None) is self:self.studio.catalog_dialog=None
        self.window.destroy()
