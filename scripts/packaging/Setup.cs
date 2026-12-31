using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Collections.Generic;
using System.Reflection;
using System.Diagnostics;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Neuraflux Setup")]
[assembly: AssemblyProduct("Neuraflux")]
[assembly: AssemblyCompany("Neuraflux Project")]
[assembly: AssemblyDescription("Per-user Neuraflux desktop installer")]
[assembly: AssemblyFileVersion("0.9.5.0")]

static class Setup
{
    const string Version = "0.9.5";
    const string Marker = ".neuraflux-install-v1";
    const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Neuraflux-"+Version;
    static readonly string DefaultRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Programs","Neuraflux-"+Version);
    static string Canonical(string path) { return Path.GetFullPath(path).TrimEnd(Path.DirectorySeparatorChar); }
    static bool Same(string a,string b){return String.Equals(Canonical(a),Canonical(b),StringComparison.OrdinalIgnoreCase);}
    static string Under(string root,string relative) {
        if(Path.IsPathRooted(relative)||relative.IndexOf(':')>=0)throw new IOException("Absolute payload path.");
        string full=Canonical(Path.Combine(root,relative.Replace('/',Path.DirectorySeparatorChar)));
        if(!full.StartsWith(Canonical(root)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))
            throw new IOException("Path outside installation.");
        return full;
    }
    static void CheckAncestors(string root,string path) {
        DirectoryInfo d=new DirectoryInfo(Directory.Exists(path)?path:Path.GetDirectoryName(path));
        while(d!=null) {
            if(d.Exists&&(d.Attributes&FileAttributes.ReparsePoint)!=0)throw new IOException("Reparse point refused: "+d.FullName);
            if(Same(d.FullName,root))return;
            d=d.Parent;
        }
        throw new IOException("Not under installation root.");
    }
    static string Shortcut(string folder) { return Path.Combine(folder,"Neuraflux "+Version+".lnk"); }
    static void WriteShortcut(string path,string root) {
        if(File.Exists(path))throw new IOException("Shortcut already exists: "+path);
        Type type=Type.GetTypeFromProgID("WScript.Shell");
        object shell=Activator.CreateInstance(type);
        object shortcut=type.InvokeMember("CreateShortcut",BindingFlags.InvokeMethod,null,shell,new object[]{path});
        Type st=shortcut.GetType();
        st.InvokeMember("TargetPath",BindingFlags.SetProperty,null,shortcut,new object[]{Path.Combine(root,"Neuraflux.exe")});
        st.InvokeMember("WorkingDirectory",BindingFlags.SetProperty,null,shortcut,new object[]{root});
        st.InvokeMember("IconLocation",BindingFlags.SetProperty,null,shortcut,new object[]{Path.Combine(root,"neuraflux-logo.ico")+",0"});
        st.InvokeMember("Description",BindingFlags.SetProperty,null,shortcut,new object[]{"Neuraflux private local AI"});
        st.InvokeMember("Save",BindingFlags.InvokeMethod,null,shortcut,null);
    }
    static bool OwnShortcut(string path,string root) {
        if(!File.Exists(path))return false;
        Type type=Type.GetTypeFromProgID("WScript.Shell");
        object shell=Activator.CreateInstance(type);
        object shortcut=type.InvokeMember("CreateShortcut",BindingFlags.InvokeMethod,null,shell,new object[]{path});
        string target=(string)shortcut.GetType().InvokeMember("TargetPath",BindingFlags.GetProperty,null,shortcut,null);
        return !String.IsNullOrEmpty(target)&&Same(target,Path.Combine(root,"Neuraflux.exe"));
    }
    static List<string> Extract(string root) {
        var list=new List<string>();
        Stream payload=Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip");
        if(payload==null)throw new IOException("Installer payload missing.");
        using(payload)
        using(var archive=new ZipArchive(payload,ZipArchiveMode.Read,false)) {
            foreach(var entry in archive.Entries) {
                if(String.IsNullOrEmpty(entry.Name))continue;
                string file=Under(root,entry.FullName);
                CheckAncestors(root,file);Directory.CreateDirectory(Path.GetDirectoryName(file));
                using(Stream input=entry.Open())
                using(var output=new FileStream(file,FileMode.CreateNew,FileAccess.Write,FileShare.None))
                    input.CopyTo(output);
                list.Add(entry.FullName);
            }
        }
        return list;
    }
    static int Install(string root,bool shortcuts,bool quiet) {
        root=Canonical(root);
        if(Directory.Exists(root)||File.Exists(root))throw new IOException("Install directory already exists. Uninstall that version first: "+root);
        string parent=Path.GetDirectoryName(root);
        if(!Directory.Exists(parent))Directory.CreateDirectory(parent);
        if((File.GetAttributes(parent)&FileAttributes.ReparsePoint)!=0)throw new IOException("Install parent must be an ordinary directory.");
        // Stage in a new sibling directory. A failed extraction cannot leave
        // a partly installed final application or overwrite a previous one.
        string staging=Path.Combine(parent,".neuraflux-staging-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(staging);
        try {
            var installed=Extract(staging);
            File.WriteAllLines(Path.Combine(staging,Marker),new string[]{"Neuraflux "+Version}.Concat(installed));
            Directory.Move(staging,root);
        } catch(Exception e) {
            throw new IOException("Setup did not install the application. Incomplete staging: "+staging,e);
        }
        if(shortcuts) {
            string programs=Environment.GetFolderPath(Environment.SpecialFolder.Programs);
            string desktop=Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            WriteShortcut(Shortcut(programs),root);WriteShortcut(Shortcut(desktop),root);
            using(var key=Registry.CurrentUser.CreateSubKey(UninstallKey)) {
                key.SetValue("DisplayName","Neuraflux "+Version);
                key.SetValue("DisplayVersion",Version);
                key.SetValue("Publisher","Neuraflux Project");
                key.SetValue("DisplayIcon",Path.Combine(root,"neuraflux-logo.ico"));
                key.SetValue("InstallLocation",root);
                key.SetValue("UninstallString","\""+Path.Combine(root,"Uninstall.exe")+"\"");
                key.SetValue("NoModify",1,RegistryValueKind.DWord);
                key.SetValue("NoRepair",1,RegistryValueKind.DWord);
            }
        }
        if(!quiet) {
            if(MessageBox.Show("Neuraflux is installed. Start the application now?","Neuraflux",MessageBoxButtons.YesNo,MessageBoxIcon.Information)==DialogResult.Yes)
                Process.Start(Path.Combine(root,"Neuraflux.exe"));
        }
        return 0;
    }
    static int Remove(string root,bool quiet) {
        root=Canonical(root);
        string manifest=Under(root,Marker);
        CheckAncestors(root,manifest);
        if(!File.Exists(manifest))throw new IOException("No owned installation manifest. Nothing removed.");
        if((File.GetAttributes(manifest)&FileAttributes.ReparsePoint)!=0)throw new IOException("Unsafe manifest.");
        string[] entries=File.ReadAllLines(manifest);
        if(entries.Length<2||entries[0]!="Neuraflux "+Version)throw new IOException("Unsupported installation manifest.");
        var files=new List<string>();
        var dirs=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach(string entry in entries.Skip(1)) {
            string file=Under(root,entry);
            CheckAncestors(root,file);
            if(File.Exists(file)&&(File.GetAttributes(file)&FileAttributes.ReparsePoint)!=0)throw new IOException("Unsafe installed file.");
            files.Add(file);
            string dir=Path.GetDirectoryName(file);
            while(!Same(dir,root)){dirs.Add(dir);dir=Path.GetDirectoryName(dir);}
        }
        if(Same(root,DefaultRoot)) {
            foreach(string folder in new string[]{Environment.GetFolderPath(Environment.SpecialFolder.Programs),Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory)}) {
                string link=Shortcut(folder);if(OwnShortcut(link,root))File.Delete(link);
            }
            using(var key=Registry.CurrentUser.OpenSubKey(UninstallKey)) {
                if(key!=null&&Same((string)key.GetValue("InstallLocation",root),root)) {
                    key.Close();Registry.CurrentUser.DeleteSubKeyTree(UninstallKey,false);
                }
            }
        }
        foreach(string file in files) {
            if(File.Exists(file)) File.Delete(file);
        }
        File.Delete(manifest);
        foreach(string path in dirs.OrderByDescending(x=>x.Length))
            if(Directory.Exists(path)&&!Directory.EnumerateFileSystemEntries(path).Any())Directory.Delete(path,false);
        if(Directory.Exists(root)&&!Directory.EnumerateFileSystemEntries(root).Any())Directory.Delete(root,false);
        if(!quiet)MessageBox.Show("Neuraflux removed. Any files that were not installed by Setup have been preserved.","Neuraflux",MessageBoxButtons.OK,MessageBoxIcon.Information);
        return 0;
    }
    [STAThread] static int Main(string[] args) {
        bool quiet=args.Contains("--quiet");
        try {
            string self=Assembly.GetExecutingAssembly().Location;
            if(args.Length>=3&&args[0]=="--remove-worker") {
                int process=int.Parse(args[2]);
                try{using(var p=Process.GetProcessById(process))p.WaitForExit(10000);}catch(ArgumentException){}
                return Remove(args[1],quiet);
            }
            if(Path.GetFileName(self).Equals("Uninstall.exe",StringComparison.OrdinalIgnoreCase)) {
                string root=Path.GetDirectoryName(self);
                if(!quiet&&MessageBox.Show("Remove Neuraflux from this computer? Please close the app first. Your models outside the installation are not affected.","Neuraflux uninstall",MessageBoxButtons.YesNo,MessageBoxIcon.Question)!=DialogResult.Yes)return 0;
                string worker=Path.Combine(Path.GetTempPath(),"Neuraflux-Uninstall-"+Guid.NewGuid().ToString("N")+".exe");
                File.Copy(self,worker);
                Process.Start(new ProcessStartInfo(worker,"--remove-worker \""+root+"\" "+Process.GetCurrentProcess().Id+(quiet?" --quiet":"")){UseShellExecute=false,CreateNoWindow=true});
                return 0;
            }
            string destination=DefaultRoot;
            bool test=false;
            if(args.Length>=2&&args[0]=="--test-install") {destination=Canonical(args[1]);test=true;}
            else if(args.Any(x=>x!="--quiet"))throw new ArgumentException("Unrecognized Setup argument.");
            if(!quiet&&MessageBox.Show("Install Neuraflux "+Version+" for this user?\n\n"+destination+"\n\nNo administrator, separate Python installation or PATH changes are needed. Models are not included.","Neuraflux Setup",MessageBoxButtons.YesNo,MessageBoxIcon.Information)!=DialogResult.Yes)return 0;
            return Install(destination,!test,quiet);
        } catch(Exception e) {
            if(quiet)Console.Error.WriteLine(e);
            else MessageBox.Show(e.Message,"Neuraflux Setup could not finish",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
