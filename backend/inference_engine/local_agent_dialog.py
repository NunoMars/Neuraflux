"""Native, ephemeral read-only workspace assistant preview."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from .local_agent import Workspace, ScopeError


class LocalAssistantDialog:
    """One modal window; no history, no automatic tools, no cached consent."""
    def __init__(self, studio):
        self.studio = studio
        self.workspace = None
        self.matches = []
        self.pending = False
        self.window = tk.Toplevel(studio.root)
        self.window.title("Local assistant | Read-only preview")
        self.window.geometry("860x690")
        self.window.minsize(630, 520)
        self.window.transient(studio.root)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        panel = ttk.Frame(self.window, padding=16)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(5, weight=1)
        ttk.Label(panel, text="LOCAL ASSISTANT / PREVIEW", style="Status.TLabel").grid(row=0,column=0,columnspan=3,sticky="w")
        ttk.Label(panel, text="Search and analyse explicitly selected text files using your loaded local model. No edits, OS control, network tools or saved assistant history.", wraplength=790).grid(row=1,column=0,columnspan=3,sticky="ew",pady=(4,12))
        self.scope = tk.StringVar(self.window, value="No workspace selected")
        ttk.Label(panel,textvariable=self.scope,wraplength=650).grid(row=2,column=0,sticky="ew")
        self.choose_btn = ttk.Button(panel,text="Choose project folder",command=self.choose)
        self.choose_btn.grid(row=2,column=1,columnspan=2,sticky="e")
        self.query = tk.StringVar(self.window)
        self.query_entry = ttk.Entry(panel,textvariable=self.query)
        self.query_entry.grid(row=3,column=0,sticky="ew",pady=(10,4))
        self.search_btn=ttk.Button(panel,text="Search filenames",command=self.search)
        self.search_btn.grid(row=3,column=1,columnspan=2,sticky="ew",pady=(10,4))
        ttk.Label(panel,text="Select one to three exact files (Ctrl/Shift for multiple). Optional preview reads only one selected file.").grid(row=4,column=0,columnspan=3,sticky="w")
        results=ttk.Frame(panel);results.grid(row=5,column=0,columnspan=3,sticky="nsew")
        results.columnconfigure(0,weight=1);results.rowconfigure(0,weight=1)
        self.files=tk.Listbox(results,height=6,selectmode="extended",exportselection=False)
        self.files.grid(row=0,column=0,sticky="nsew")
        scroll=ttk.Scrollbar(results,orient="vertical",command=self.files.yview)
        scroll.grid(row=0,column=1,sticky="ns");self.files.configure(yscrollcommand=scroll.set)
        self.files.bind("<<ListboxSelect>>", lambda _:self.selection_changed())
        self.selection=tk.StringVar(self.window,value="No files selected")
        ttk.Label(panel,textvariable=self.selection,wraplength=790).grid(row=6,column=0,columnspan=3,sticky="w")
        self.preview_btn=ttk.Button(panel,text="Preview selected file",command=self.preview)
        self.preview_btn.grid(row=7,column=0,sticky="w",pady=4)
        self.question=tk.StringVar(self.window,value="Summarize the selected documents.")
        self.question_entry=ttk.Entry(panel,textvariable=self.question)
        self.question_entry.grid(row=8,column=0,columnspan=3,sticky="ew",pady=4)
        self.output=tk.Text(panel,height=9,wrap="word",state="disabled")
        self.output.grid(row=9,column=0,columnspan=3,sticky="nsew",pady=4)
        self.status=tk.StringVar(self.window,value="Choose a specific project folder, then search filenames.")
        ttk.Label(panel,textvariable=self.status,wraplength=790).grid(row=10,column=0,columnspan=3,sticky="ew",pady=6)
        self.analyse_btn=ttk.Button(panel,text="Analyse selected files locally",style="Primary.TButton",command=self.analyse)
        self.analyse_btn.grid(row=11,column=0,columnspan=2,sticky="w")
        self.close_btn=ttk.Button(panel,text="Close",command=self.close);self.close_btn.grid(row=11,column=2,sticky="e")
        self.window.grab_set()
        self.buttons()

    def selected(self):
        return [self.matches[i] for i in self.files.curselection() if i<len(self.matches)]

    def render(self, value):
        self.output.configure(state="normal");self.output.delete("1.0","end")
        self.output.insert("1.0",value);self.output.configure(state="disabled")

    def selection_changed(self):
        files=self.selected()
        self.selection.set("Selected: " + ", ".join(files) if files else "No files selected")
        self.render("")
        self.buttons()

    def buttons(self):
        selected=self.selected()
        for widget in (self.choose_btn,self.query_entry,self.question_entry,self.files,self.close_btn):
            widget.configure(state="disabled" if self.pending else "normal")
        self.search_btn.configure(state="normal" if not self.pending and self.workspace is not None else "disabled")
        self.preview_btn.configure(state="normal" if not self.pending and len(selected)==1 else "disabled")
        self.analyse_btn.configure(state="normal" if not self.pending and 1<=len(selected)<=3 and self.studio.local_agent_ready() else "disabled")

    def choose(self):
        if self.pending:return
        folder=filedialog.askdirectory(parent=self.window,title="Choose the specific local project folder",mustexist=True)
        if not folder:return
        self.workspace=None;self.matches=[];self.files.delete(0,"end");self.render("");self.scope.set("No workspace selected")
        try:
            self.workspace=Workspace(folder);self.scope.set(str(self.workspace.root));self.status.set("Scope selected. Search filenames (not file contents).")
        except (ScopeError,OSError) as exc:self.status.set(str(exc) if isinstance(exc,ScopeError) else "Workspace unavailable.")
        self.selection_changed()

    def search(self):
        if self.pending or self.workspace is None:return
        self.matches=[];self.files.delete(0,"end");self.render("")
        try:
            result=self.workspace.search(self.query.get(),allow_read=True)
            self.matches=result["files"]
            for filename in self.matches:self.files.insert("end",filename)
            self.status.set(f"{len(self.matches)} matches." + (" Search limit reached; narrow your query." if result["limited"] else ""))
        except (ScopeError,OSError) as exc:self.status.set(str(exc) if isinstance(exc,ScopeError) else "Search failed.")
        self.selection_changed()

    def preview(self):
        files=self.selected()
        if self.pending or self.workspace is None or len(files)!=1:return
        try:
            self.render(self.workspace.read(files[0],allow_read=True))
            self.status.set("Read-only preview; nothing sent to the model.")
        except (ScopeError,OSError) as exc:self.render("");self.status.set(str(exc) if isinstance(exc,ScopeError) else "Read refused.")

    def analyse(self):
        files=self.selected();question=self.question.get().strip()
        if self.pending or not self.studio.local_agent_ready() or self.workspace is None or not 1<=len(files)<=3:return
        if not question or len(question)>500:self.status.set("Enter a question of 1–500 characters.");return
        if not messagebox.askyesno("Analyse these files locally?", "The current contents of these exact files will be read and sent only to the loaded local engine. The answer stays in this temporary window and is not saved.\n\n"+ "\n".join(files),parent=self.window):
            self.status.set("Analysis canceled. No model request sent.");return
        self.studio.start_local_agent(self,self.workspace,tuple(files),question)

    def set_pending(self, pending):
        self.pending=pending
        if pending:self.render("");self.status.set("Local analysis in progress. Waiting for the engine.")
        self.buttons()

    def finish(self, result=None, message=None):
        self.pending=False
        if result is not None:
            self.render("Sources: " + ", ".join(result["sources"]) + "\n\n" + (result["answer"] or "(No text generated)"))
            self.status.set("Model response; verify against the sources. No actions executed or history saved.")
        else:self.render("");self.status.set(message or "Local analysis refused.")
        self.buttons()

    def close(self):
        if self.pending:return
        self.workspace=None;self.matches=[];self.render("")
        self.studio.local_agent_window=None
        self.window.grab_release();self.window.destroy()
