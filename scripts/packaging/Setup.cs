using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Collections.Generic;
using System.Reflection;
using System.Diagnostics;
using System.Net;
using System.Security.Cryptography;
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
    const string PythonUrl = "https://www.python.org/ftp/python/3.15.3/python-3.15.3-amd64.zip";
    const string PythonHash = "dbc2e800084e725942726e67cc8d9e65574b3c8287f3f09bb89429a8ac284307";
    const long PythonSize = 35843172;
    const string NumPyUrl = "https://files.pythonhosted.org/packages/5d/0f/5648117945a8b89ded72d2abf3a11e7911854659246d932996c332f8b4a1/numpy-2.6.0-cp315-cp315-win_amd64.whl";
    const string NumPyHash = "002ad0765dbfce4f8e3320583656825fd1c20e436d4988ee4d23a9cdf6d61a7f";
    const long NumPySize = 14278311;
    const string RedisUrl = "https://files.pythonhosted.org/packages/e4/ac/32e3a507056214c5432fd1912784d1ba69330b0eef434873531c5b467994/redis-8.2.1-py3-none-any.whl";
    const string RedisHash = "950fa56fe0e16d12f82ab793875f7516dcb3d0d42151accbdfed5a8775c971b1";
    const long RedisSize = 752147;
    static Form progressWindow;
    static Label progressLabel;
    static ProgressBar progressBar;
    static void Progress(string message,int percent) {
        if(progressWindow==null)return;
        progressLabel.Text=message;
        progressBar.Value=Math.Max(0,Math.Min(100,percent));
        Application.DoEvents();
    }
    static void OpenProgress() {
        progressWindow=new Form{Text="Installing Neuraflux "+Version,Width=480,Height=150,StartPosition=FormStartPosition.CenterScreen,ControlBox=false,FormBorderStyle=FormBorderStyle.FixedDialog};
        progressLabel=new Label{Left=20,Top=15,Width=420,Height=36,Text="Preparing setup..."};
        progressBar=new ProgressBar{Left=20,Top=52,Width=420,Height=22,Minimum=0,Maximum=100};
        progressWindow.Controls.Add(progressLabel);progressWindow.Controls.Add(progressBar);progressWindow.Show();
        Application.DoEvents();
    }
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
        if(File.Exists(path)||Directory.Exists(path))throw new IOException("Shortcut already exists: "+path);
        string temporary=path+"."+Guid.NewGuid().ToString("N")+".lnk";
        try {
            Type type=Type.GetTypeFromProgID("WScript.Shell");
            object shell=Activator.CreateInstance(type);
            object shortcut=type.InvokeMember("CreateShortcut",BindingFlags.InvokeMethod,null,shell,new object[]{temporary});
            Type st=shortcut.GetType();
            st.InvokeMember("TargetPath",BindingFlags.SetProperty,null,shortcut,new object[]{Path.Combine(root,"Neuraflux.exe")});
            st.InvokeMember("WorkingDirectory",BindingFlags.SetProperty,null,shortcut,new object[]{root});
            st.InvokeMember("IconLocation",BindingFlags.SetProperty,null,shortcut,new object[]{Path.Combine(root,"neuraflux-logo.ico")+",0"});
            st.InvokeMember("Description",BindingFlags.SetProperty,null,shortcut,new object[]{"Neuraflux private local AI"});
            st.InvokeMember("Save",BindingFlags.InvokeMethod,null,shortcut,null);
            File.Move(temporary,path); // no replace
        } finally {
            if(File.Exists(temporary))File.Delete(temporary);
        }
    }
    static bool OwnShortcut(string path,string root) {
        if(!File.Exists(path))return false;
        Type type=Type.GetTypeFromProgID("WScript.Shell");
        object shell=Activator.CreateInstance(type);
        object shortcut=type.InvokeMember("CreateShortcut",BindingFlags.InvokeMethod,null,shell,new object[]{path});
        string target=(string)shortcut.GetType().InvokeMember("TargetPath",BindingFlags.GetProperty,null,shortcut,null);
        return !String.IsNullOrEmpty(target)&&Same(target,Path.Combine(root,"Neuraflux.exe"));
    }
    static List<string> ExtractArchive(Stream payload,string root) {
        var list=new List<string>();
        using(var archive=new ZipArchive(payload,ZipArchiveMode.Read,false)) {
            foreach(var entry in archive.Entries) {
                if(String.IsNullOrEmpty(entry.Name))continue;
                if(((entry.ExternalAttributes>>16)&0xf000)==0xa000)throw new IOException("Symbolic link in archive.");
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
    static List<string> Extract(string root) {
        Stream payload=Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip");
        if(payload==null)throw new IOException("Installer payload missing.");
        return ExtractArchive(payload,root);
    }
    static string VerifiedDownload(string url,string digest,long size,string destination,string testCache) {
        Uri uri=new Uri(url);
        string file=Path.Combine(destination,Path.GetFileName(uri.AbsolutePath));
        if(testCache!=null) {
            // Only available for isolated CI/manual tests; same exact hash/size check.
            File.Copy(Path.Combine(testCache,Path.GetFileName(uri.AbsolutePath)),file,false);
        } else {
            ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
            HttpWebRequest request=(HttpWebRequest)WebRequest.Create(uri);
            request.AllowAutoRedirect=false;
            request.Timeout=30000;request.ReadWriteTimeout=30000;
            request.UserAgent="Neuraflux-Setup/"+Version;
            using(var response=(HttpWebResponse)request.GetResponse()) {
                if(response.StatusCode!=HttpStatusCode.OK || (response.ContentLength>=0&&response.ContentLength!=size))
                    throw new IOException("Unexpected upstream archive size or status.");
                using(Stream input=response.GetResponseStream())
                using(var output=new FileStream(file,FileMode.CreateNew,FileAccess.Write,FileShare.None)) {
                    byte[] buffer=new byte[128*1024];long readTotal=0;int read;
                    while((read=input.Read(buffer,0,buffer.Length))>0) {
                        readTotal+=read;if(readTotal>size)throw new IOException("Download exceeds pinned size.");
                        output.Write(buffer,0,read);
                        Progress("Downloading "+Path.GetFileName(uri.AbsolutePath), (int)(100*readTotal/size));
                    }
                }
            }
        }
        if(new FileInfo(file).Length!=size)throw new IOException("Downloaded archive has the wrong length.");
        using(var sha=SHA256.Create())
        using(var data=File.OpenRead(file)) {
            string actual=BitConverter.ToString(sha.ComputeHash(data)).Replace("-","").ToLowerInvariant();
            if(!actual.Equals(digest,StringComparison.Ordinal))throw new IOException("Downloaded archive failed SHA-256 verification. Nothing has been installed.");
        }
        return file;
    }
    static void AddOfficialRuntime(string staging,List<string> installed,string testCache) {
        var downloads=Path.Combine(staging,".downloads");Directory.CreateDirectory(downloads);
        Progress("Downloading Python 3.15.3 from python.org...",0);
        string pythonArchive=VerifiedDownload(PythonUrl,PythonHash,PythonSize,downloads,testCache);
        var runtime=Path.Combine(staging,"runtime");Directory.CreateDirectory(runtime);
        Progress("Extracting verified Python archive...",0);
        installed.AddRange(ExtractArchive(File.OpenRead(pythonArchive),runtime).Select(x=>"runtime/"+x));
        File.Delete(pythonArchive);
        Progress("Downloading NumPy 2.6.0 from PyPI...",0);
        string wheel=VerifiedDownload(NumPyUrl,NumPyHash,NumPySize,downloads,testCache);
        var packages=Path.Combine(runtime,"Lib","site-packages");Directory.CreateDirectory(packages);
        using(var stream=File.OpenRead(wheel))
        using(var archive=new ZipArchive(stream,ZipArchiveMode.Read,false))
            if(archive.Entries.Any(e=>e.FullName.Contains(".data/")))throw new IOException("Unsupported wheel data layout.");
        Progress("Extracting verified NumPy wheel...",0);
        installed.AddRange(ExtractArchive(File.OpenRead(wheel),packages).Select(x=>"runtime/Lib/site-packages/"+x));
        File.Delete(wheel);
        Progress("Downloading optional Redis client from PyPI...",0);
        string redisWheel=VerifiedDownload(RedisUrl,RedisHash,RedisSize,downloads,testCache);
        using(var stream=File.OpenRead(redisWheel))
        using(var archive=new ZipArchive(stream,ZipArchiveMode.Read,false))
            if(archive.Entries.Any(e=>e.FullName.Contains(".data/")))throw new IOException("Unsupported Redis wheel layout.");
        installed.AddRange(ExtractArchive(File.OpenRead(redisWheel),packages).Select(x=>"runtime/Lib/site-packages/"+x));
        File.Delete(redisWheel);Directory.Delete(downloads,false);
        // Verify the exact private runtime, the real native GUI and its branding
        // before any rename, shortcut, or registry entry.
        Progress("Testing private Python, NumPy, Redis client and native chat...",80);
        var info=new ProcessStartInfo(Path.Combine(staging,"Neuraflux.exe"),"--smoke-test");
        info.WorkingDirectory=staging;info.UseShellExecute=false;info.CreateNoWindow=true;
        using(var process=Process.Start(info)) {
            if(!process.WaitForExit(60000)) {process.Kill();process.WaitForExit();throw new IOException("Native desktop smoke test timed out.");}
            if(process.ExitCode!=0)throw new IOException("Native desktop smoke test failed; nothing installed.");
        }
        Progress("Verified. Finishing setup...",100);
    }
    static List<string> ShortcutPaths() {
        return new List<string>(){
            Shortcut(Environment.GetFolderPath(Environment.SpecialFolder.Programs)),
            Shortcut(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory))
        };
    }
    static void CheckRegistrationAvailable(List<string> links) {
        foreach(string link in links) {
            if(File.Exists(link)||Directory.Exists(link))throw new IOException("Shortcut already exists: "+link);
        }
        using(var key=Registry.CurrentUser.OpenSubKey(UninstallKey))
            if(key!=null)throw new IOException("An Installed Apps entry already exists for this version. Remove that installation before retrying.");
    }
    static void RemoveOwnedLinks(string root,IEnumerable<string> links) {
        foreach(string link in links)if(OwnShortcut(link,root))File.Delete(link);
    }
    static void RemoveOwnedRegistry(string root) {
        using(var key=Registry.CurrentUser.OpenSubKey(UninstallKey)) {
            string location=key==null?null:key.GetValue("InstallLocation") as string;
            if(!String.IsNullOrEmpty(location) && Same(location,root)) {
                key.Close();Registry.CurrentUser.DeleteSubKeyTree(UninstallKey,false);
            }
        }
    }
    static void CollectStage(string root,string current,List<string> files,List<string> dirs) {
        CheckAncestors(root,current);
        foreach(string path in Directory.EnumerateFileSystemEntries(current)) {
            FileAttributes attributes=File.GetAttributes(path);
            if((attributes&FileAttributes.ReparsePoint)!=0)throw new IOException("Unexpected link in installation staging: "+path);
            if((attributes&FileAttributes.Directory)!=0) {CollectStage(root,path,files,dirs);dirs.Add(path);}
            else files.Add(path);
        }
    }
    static void CleanupStage(string root) {
        if(!Directory.Exists(root))return;
        if(!Path.GetFileName(root).StartsWith(".neuraflux-staging-",StringComparison.Ordinal)
           || (File.GetAttributes(root)&FileAttributes.ReparsePoint)!=0)
            throw new IOException("Not an ordinary owned staging directory: "+root);
        var files=new List<string>();var dirs=new List<string>();
        CollectStage(root,root,files,dirs);
        foreach(string file in files)File.Delete(file);
        foreach(string dir in dirs.OrderByDescending(x=>x.Length))
            if(Directory.Exists(dir)&&!Directory.EnumerateFileSystemEntries(dir).Any())Directory.Delete(dir,false);
        if(!Directory.EnumerateFileSystemEntries(root).Any())Directory.Delete(root,false);
    }
    static void OwnedFiles(string root,IEnumerable<string> entries,out List<string> files,out HashSet<string> dirs) {
        files=new List<string>();dirs=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach(string entry in entries) {
            string file=Under(root,entry);
            CheckAncestors(root,file);
            if(Same(file,Under(root,Marker)) || !seen.Add(file))throw new IOException("Invalid installation file manifest.");
            if(Directory.Exists(file))throw new IOException("An installed file was replaced by a directory: "+file);
            if(File.Exists(file)&&(File.GetAttributes(file)&FileAttributes.ReparsePoint)!=0)throw new IOException("Unsafe installed file.");
            files.Add(file);
            string dir=Path.GetDirectoryName(file);
            while(!Same(dir,root)){dirs.Add(dir);dir=Path.GetDirectoryName(dir);}
        }
    }
    static void DeleteEmptyFolders(string root,IEnumerable<string> dirs) {
        foreach(string path in dirs.OrderByDescending(x=>x.Length))
            if(Directory.Exists(path)&&!Directory.EnumerateFileSystemEntries(path).Any())Directory.Delete(path,false);
        if(Directory.Exists(root)&&!Directory.EnumerateFileSystemEntries(root).Any())Directory.Delete(root,false);
    }
    static void PreflightFiles(IEnumerable<string> files) {
        foreach(string file in files) {
            if(!File.Exists(file))continue;
            if((File.GetAttributes(file)&FileAttributes.ReadOnly)!=0)throw new IOException("An installed file is read-only. Check permissions and retry: "+file);
            // Do not start removing an installation when its files are open.
            // If a later race still causes a failure, the manifest and
            // uninstall entry point remain available for retry.
            try {using(var handle=new FileStream(file,FileMode.Open,FileAccess.Read,FileShare.None)){}}
            catch(IOException e){throw new IOException("Close Neuraflux and other programs using its files, then retry. File: "+file,e);}
        }
    }
    static void RollbackPublished(string root,IEnumerable<string> entries) {
        List<string> files;HashSet<string> dirs;
        OwnedFiles(root,entries,out files,out dirs);
        foreach(string file in files)if(File.Exists(file))File.Delete(file);
        string manifest=Under(root,Marker);
        if(File.Exists(manifest))File.Delete(manifest);
        DeleteEmptyFolders(root,dirs);
    }
    static int Install(string root,bool shortcuts,bool quiet,string testCache) {
        root=Canonical(root);
        if(Directory.Exists(root)||File.Exists(root))throw new IOException("Install directory already exists. Uninstall that version first: "+root);
        string parent=Path.GetDirectoryName(root);
        if(!Directory.Exists(parent))Directory.CreateDirectory(parent);
        if((File.GetAttributes(parent)&FileAttributes.ReparsePoint)!=0)throw new IOException("Install parent must be an ordinary directory.");
        List<string> links=shortcuts?ShortcutPaths():new List<string>();
        if(shortcuts)CheckRegistrationAvailable(links);
        string staging=Path.Combine(parent,".neuraflux-staging-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(staging);
        List<string> installed=null;
        bool published=false,registryCreated=false;
        var createdLinks=new List<string>();
        try {
            installed=Extract(staging);
            AddOfficialRuntime(staging,installed,testCache);
            File.WriteAllLines(Path.Combine(staging,Marker),new string[]{"Neuraflux "+Version}.Concat(installed));
            Directory.Move(staging,root);published=true;
            if(shortcuts) {
                CheckRegistrationAvailable(links);
                foreach(string link in links) {
                    WriteShortcut(link,root);createdLinks.Add(link);
                }
                using(var key=Registry.CurrentUser.CreateSubKey(UninstallKey)) {
                    registryCreated=true;
                    key.SetValue("InstallLocation",root);
                    key.SetValue("DisplayName","Neuraflux "+Version);
                    key.SetValue("DisplayVersion",Version);
                    key.SetValue("Publisher","Neuraflux Project");
                    key.SetValue("DisplayIcon",Path.Combine(root,"neuraflux-logo.ico"));
                    key.SetValue("UninstallString","\""+Path.Combine(root,"Uninstall.exe")+"\"");
                    key.SetValue("NoModify",1,RegistryValueKind.DWord);
                    key.SetValue("NoRepair",1,RegistryValueKind.DWord);
                }
            }
        } catch(Exception e) {
            try {
                RemoveOwnedLinks(root,createdLinks);
                if(registryCreated)RemoveOwnedRegistry(root);
                if(published)RollbackPublished(root,installed);else CleanupStage(staging);
            } catch(Exception cleanup) {
                throw new IOException("Setup failed and cleanup needs attention at "+(published?root:staging)+": "+cleanup.Message,e);
            }
            throw new IOException("Setup did not install the application: "+e.Message,e);
        }
        if(!quiet) {
            if(MessageBox.Show("Neuraflux is installed. Start the application now?","Neuraflux",MessageBoxButtons.YesNo,MessageBoxIcon.Information)==DialogResult.Yes)
                Process.Start(new ProcessStartInfo(Path.Combine(root,"Neuraflux.exe")){UseShellExecute=false,WorkingDirectory=root});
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
        List<string> files;HashSet<string> dirs;
        OwnedFiles(root,entries.Skip(1),out files,out dirs);
        PreflightFiles(files);
        string uninstaller=Under(root,"Uninstall.exe");
        // Preserve the retry path through file deletion. If a DLL was locked
        // after preflight, Windows retains the manifest, links and registry.
        foreach(string file in files.Where(f=>!Same(f,uninstaller))) {
            if(File.Exists(file)) File.Delete(file);
        }
        if(Same(root,DefaultRoot)) {
            RemoveOwnedLinks(root,ShortcutPaths());
            RemoveOwnedRegistry(root);
        }
        if(files.Any(f=>Same(f,uninstaller))&&File.Exists(uninstaller))File.Delete(uninstaller);
        File.Delete(manifest);
        DeleteEmptyFolders(root,dirs);
        if(!quiet)MessageBox.Show("Neuraflux removed. Any files that were not installed by Setup have been preserved.","Neuraflux",MessageBoxButtons.OK,MessageBoxIcon.Information);
        return 0;
    }
    [STAThread] static int Main(string[] args) {
        bool quiet=args.Contains("--quiet");
        try {
            string self=Assembly.GetExecutingAssembly().Location;
            if(args.Length>=3&&args[0]=="--remove-worker") {
                int process=int.Parse(args[2]);
                try{using(var p=Process.GetProcessById(process))if(!p.WaitForExit(10000))throw new IOException("Close the uninstaller and retry.");}catch(ArgumentException){}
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
            if(args.Length>=2&&args[0]=="--uninstall-directory") {
                if(args.Skip(2).Any(x=>x!="--quiet"))throw new ArgumentException("Unrecognized recovery argument.");
                string root=Canonical(args[1]);
                if(!quiet&&MessageBox.Show("Remove the owned Neuraflux installation from "+root+"?","Neuraflux recovery",MessageBoxButtons.YesNo,MessageBoxIcon.Question)!=DialogResult.Yes)return 0;
                return Remove(root,quiet);
            }
            string destination=DefaultRoot;
            bool test=false;
            string testCache=null;
            if(args.Length>=2&&args[0]=="--test-install") {destination=Canonical(args[1]);test=true; int i=Array.IndexOf(args,"--test-cache"); if(i>=0){if(i+1>=args.Length)throw new ArgumentException("Missing test cache path.");testCache=Canonical(args[i+1]);}}
            else if(args.Any(x=>x!="--quiet"))throw new ArgumentException("Unrecognized Setup argument.");
            if(!quiet&&MessageBox.Show("Install Neuraflux "+Version+" for this user?\n\n"+destination+"\n\nOne-time internet download: about 51 MB from python.org and PyPI, verified by SHA-256. No administrator, separate Python installation or PATH changes are needed. Models are not included.","Neuraflux Setup",MessageBoxButtons.YesNo,MessageBoxIcon.Information)!=DialogResult.Yes)return 0;
            if(!quiet)OpenProgress();
            try{return Install(destination,!test,quiet,testCache);}finally{if(progressWindow!=null){progressWindow.Close();progressWindow.Dispose();progressWindow=null;}}
        } catch(Exception e) {
            if(quiet)Console.Error.WriteLine(e);
            else MessageBox.Show(e.Message,"Neuraflux Setup could not finish",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
