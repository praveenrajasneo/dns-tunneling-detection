using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static void Main()
    {
        string folder = AppDomain.CurrentDomain.BaseDirectory;
        string portFile = Path.Combine(folder, "logs", "desktop-port.txt");
        bool first;
        using (var instance = new Mutex(true, @"Local\DnsTunnelObservatoryDesktop", out first))
        {
            try
            {
                if (!first)
                {
                    int runningPort;
                    if (File.Exists(portFile) && int.TryParse(File.ReadAllText(portFile), out runningPort)
                        && runningPort > 0 && runningPort <= 65535)
                        OpenDashboard(runningPort);
                    return;
                }
                Run(folder, portFile);
            }
            catch (Exception error)
            {
                MessageBox.Show(error.Message, "DNS Tunnel Observatory", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }

    private static void Run(string folder, string portFile)
    {
        string python = Path.Combine(folder, @".venv\Scripts\python.exe");
        if (!File.Exists(python)) throw new FileNotFoundException("Run DNS Tunnel Observatory Setup first.");
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();

        var start = new ProcessStartInfo(python, "-m streamlit run dashboard.py --server.address=127.0.0.1"
            + " --server.headless=true --server.port=" + port + " --browser.gatherUsageStats=false");
        start.WorkingDirectory = folder;
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        string logFolder = Path.GetDirectoryName(portFile);
        Directory.CreateDirectory(logFolder);
        using (var log = new StreamWriter(Path.Combine(logFolder, "desktop-server.log")) { AutoFlush = true })
        using (Process server = Process.Start(start))
        {
            DataReceivedEventHandler record = (sender, args) =>
            {
                if (args.Data != null)
                    lock (log) log.WriteLine(args.Data);
            };
            server.OutputDataReceived += record;
            server.ErrorDataReceived += record;
            server.BeginOutputReadLine();
            server.BeginErrorReadLine();
            try
            {
                WaitForDashboard(server, port);
                Directory.CreateDirectory(Path.GetDirectoryName(portFile));
                File.WriteAllText(portFile, port.ToString());
                using (var menu = new ContextMenuStrip())
                using (var tray = new NotifyIcon {Icon = SystemIcons.Application, Text = "DNS Tunnel Observatory"})
                using (var timer = new System.Windows.Forms.Timer {Interval = 1000})
                {
                    menu.Items.Add("Open dashboard", null, (sender, args) => OpenDashboard(port));
                    menu.Items.Add("Exit app", null, (sender, args) => Application.ExitThread());
                    tray.ContextMenuStrip = menu;
                    tray.DoubleClick += (sender, args) => OpenDashboard(port);
                    tray.Visible = true;
                    timer.Tick += (sender, args) => { if (server.HasExited) Application.ExitThread(); };
                    timer.Start();
                    OpenDashboard(port);
                    Application.Run();
                    tray.Visible = false;
                }
            }
            finally
            {
                if (!server.HasExited)
                {
                    server.Kill();
                }
                server.WaitForExit();
                if (File.Exists(portFile)) File.Delete(portFile);
            }
        }
    }

    private static void WaitForDashboard(Process server, int port)
    {
        DateTime deadline = DateTime.UtcNow.AddSeconds(45);
        while (!server.HasExited && DateTime.UtcNow < deadline)
        {
            try
            {
                var probe = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + port + "/_stcore/health");
                probe.Proxy = null;
                probe.Timeout = 500;
                using (var response = (HttpWebResponse)probe.GetResponse())
                {
                    if (response.StatusCode == HttpStatusCode.OK) return;
                }
            }
            catch (WebException) { }
            Thread.Sleep(250);
        }
        throw new InvalidOperationException("The local dashboard could not start. See logs\\desktop-server.log in the application folder.");
    }

    private static void OpenDashboard(int port)
    {
        Process.Start(new ProcessStartInfo("http://127.0.0.1:" + port + "/?view=live") { UseShellExecute = true });
    }
}
