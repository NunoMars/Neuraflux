using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
using System.Reflection;

[assembly: AssemblyTitle("Neuraflux Local Studio")]
[assembly: AssemblyProduct("Neuraflux")]
[assembly: AssemblyCompany("Neuraflux Project")]
[assembly: AssemblyDescription("Launch private Neuraflux Local Studio")]
[assembly: AssemblyFileVersion("0.9.5.0")]

static class Launcher
{
    [STAThread] static int Main(string[] args)
    {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(root, "runtime", "pythonw.exe");
            bool smoke = args.Length == 1 && args[0] == "--smoke-test";
            if (args.Length != 0 && !smoke) throw new ArgumentException("Unsupported argument.");
            if (smoke) python = Path.Combine(root, "runtime", "python.exe");
            var p = new ProcessStartInfo(python,
                smoke ? "-I -B -c \"import numpy, tkinter, sqlite3, redis, os; assert redis.__version__=='8.2.1'; os.environ['NEURAFLUX_NO_HISTORY']='1'; assert hasattr(sqlite3.Connection,'serialize'); from inference_engine.native_studio import NativeStudio; r=tkinter.Tk(); r.withdraw(); app=NativeStudio(r); r.update_idletasks(); assert app.logo_image.width()==512; r.destroy(); print('NEURAFLUX_PACKAGED_OK')\"" : "-I -B -m inference_engine.desktop_launcher");
            p.WorkingDirectory = root;
            p.UseShellExecute = false;
            p.CreateNoWindow = true;
            foreach (string key in new string[] {"PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","NEURAFLUX_API_TOKEN"})
                p.EnvironmentVariables.Remove(key);
            p.EnvironmentVariables["PYTHONNOUSERSITE"]="1";
            p.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
            p.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";
            p.EnvironmentVariables["OMP_NUM_THREADS"]="1";
            using (Process child=Process.Start(p)) {
                if (smoke) {child.WaitForExit();return child.ExitCode;}
            }
            return 0;
        } catch(Exception e) {
            MessageBox.Show(e.Message,"Neuraflux could not start",MessageBoxButtons.OK,MessageBoxIcon.Error);return 1;
        }
    }
}
