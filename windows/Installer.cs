using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;

internal static class Installer
{
    [STAThread]
    private static int Main(string[] args)
    {
        bool noLaunch = Array.IndexOf(args, "--no-launch") >= 0;
        string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                     "DNS-Tunnel-Observatory-Desktop");
        try
        {
            Mutex running;
            if (Mutex.TryOpenExisting(@"Local\DnsTunnelObservatoryDesktop", out running))
            {
                running.Dispose();
                throw new InvalidOperationException("Choose Exit app from the DNS Tunnel Observatory tray icon before updating.");
            }
            Console.WriteLine("Installing DNS Tunnel Observatory in " + folder);
            Directory.CreateDirectory(folder);
            string root = Path.GetFullPath(folder) + Path.DirectorySeparatorChar;
            using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("app.zip"))
            using (var archive = new ZipArchive(payload, ZipArchiveMode.Read))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    if (entry.Name.Length == 0) continue;
                    string relativePath = entry.FullName.Replace('\\', '/');
                    string destination = Path.GetFullPath(Path.Combine(root, relativePath));
                    if (!destination.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("The installer archive contains an invalid path.");
                    // Keep models the user has already trained in this installation.
                    if (relativePath.StartsWith("models/", StringComparison.OrdinalIgnoreCase)
                        && File.Exists(destination)) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(destination));
                    entry.ExtractToFile(destination, true);
                }
            }
            var setup = new ProcessStartInfo("powershell.exe",
                "-NoProfile -ExecutionPolicy Bypass -File \"" + Path.Combine(folder, "setup.ps1") + "\" -NoLaunch");
            setup.WorkingDirectory = folder;
            setup.UseShellExecute = false;
            using (Process process = Process.Start(setup))
            {
                process.WaitForExit();
                if (process.ExitCode != 0)
                    throw new InvalidOperationException("Setup did not finish. Check the output above and run this installer again.");
            }
            string launcher = Path.Combine(folder, "DNS-Tunnel-Observatory.exe");
            CreateShortcut(launcher, folder);
            Console.WriteLine("Installed. Open DNS Tunnel Observatory from the Start menu.");
            if (!noLaunch) Process.Start(new ProcessStartInfo(launcher) { WorkingDirectory = folder });
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            if (!Console.IsInputRedirected && !noLaunch)
            {
                Console.WriteLine("Press Enter to close the installer.");
                Console.ReadLine();
            }
            return 1;
        }
    }

    private static void CreateShortcut(string launcher, string folder)
    {
        string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        Directory.CreateDirectory(programs);
        string path = Path.Combine(programs, "DNS Tunnel Observatory.lnk");
        Type shellType = Type.GetTypeFromProgID("WScript.Shell");
        object shell = Activator.CreateInstance(shellType);
        object shortcut = shellType.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod,
                                                null, shell, new object[] {path});
        Type shortcutType = shortcut.GetType();
        shortcutType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] {launcher});
        shortcutType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] {folder});
        shortcutType.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
    }
}
