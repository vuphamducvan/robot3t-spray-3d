using System;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

[Serializable]
public class UdpCommandPacket
{
    public string cmd;
    public string sample_id;
    public string ply_path;
    public string trajectory_csv;
    public string method;
    public string orientation_mode;
    public float standoff_mm;
    public bool auto_play;
    public float speed;
    public bool mesh;
    public int hole_fill_method;
}

/// <summary>
/// Cầu nối UDP hai chiều thời gian thực giữa Unity Client và Robot3T Python Web Server:
/// - Nhận lệnh JSON từ Python Server qua UDP port 9090 (LOAD_TRAJECTORY, PLAY, PAUSE, RESET, HOME, SHOWCASE, MESH...).
/// - Gửi dữ liệu Telemetry (góc khớp J1..J6, TCP XYZ, góc nghiêng súng 3D, waypoint) về Python Server qua UDP port 9091 (10 Hz).
/// </summary>
public class UnityUdpClientBridge : MonoBehaviour
{
    [Header("Cấu hình UDP Client <-> Python Web Server")]
    public int listenCommandPort = 9090;
    public string serverHost = "127.0.0.1";
    public int serverTelemetryPort = 9091;
    public float telemetryIntervalSec = 0.1f;

    public bool IsListening { get; private set; }
    public string LastCommandSummary { get; private set; } = "Sẵn sàng UDP :9090";

    private DobotCR10AIKController controller;
    private PLYDirectLoader plyLoader;
    private UdpClient rxClient;
    private UdpClient txClient;
    private IPEndPoint txEndPoint;
    private Thread rxThread;
    private volatile bool running;
    private readonly ConcurrentQueue<string> inbox = new ConcurrentQueue<string>();
    private float nextTelemetryTime;

    private void Start()
    {
        controller = GetComponent<DobotCR10AIKController>();
        if (controller == null) controller = FindAnyObjectByType<DobotCR10AIKController>();
        plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        StartUdp();
    }

    private void OnDestroy()
    {
        StopUdp();
    }

    private void OnApplicationQuit()
    {
        StopUdp();
    }

    private void StartUdp()
    {
        if (running) return;
        try
        {
            rxClient = new UdpClient();
            rxClient.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            rxClient.Client.Bind(new IPEndPoint(IPAddress.Any, listenCommandPort));
            rxClient.Client.ReceiveTimeout = 250;

            txClient = new UdpClient();
            txEndPoint = new IPEndPoint(IPAddress.Parse(serverHost), serverTelemetryPort);

            running = true;
            IsListening = true;
            rxThread = new Thread(ReceiveLoop) { IsBackground = true, Name = "Robot3T_UDP_RX" };
            rxThread.Start();
            LastCommandSummary = $"UDP Online (RX:{listenCommandPort} / TX:{serverTelemetryPort})";
            Debug.Log($"[UDP Bridge] Đang lắng nghe lệnh từ Web Server trên UDP port {listenCommandPort}.");
        }
        catch (Exception ex)
        {
            IsListening = false;
            LastCommandSummary = $"Lỗi mở UDP:{listenCommandPort} ({ex.Message})";
            Debug.LogWarning($"[UDP Bridge] Không mở được cổng UDP {listenCommandPort}: {ex.Message}");
        }
    }

    private void StopUdp()
    {
        running = false;
        IsListening = false;
        try { rxClient?.Close(); } catch { }
        try { txClient?.Close(); } catch { }
        rxClient = null;
        txClient = null;
        if (rxThread != null && rxThread.IsAlive)
        {
            try { rxThread.Join(300); } catch { }
        }
        rxThread = null;
    }

    private void ReceiveLoop()
    {
        IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
        while (running && rxClient != null)
        {
            try
            {
                byte[] data = rxClient.Receive(ref remote);
                if (data != null && data.Length > 0)
                {
                    string json = Encoding.UTF8.GetString(data);
                    inbox.Enqueue(json);
                }
            }
            catch (SocketException)
            {
                // Timeout or shutdown
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch (Exception)
            {
                // Ignore malformed datagrams
            }
        }
    }

    private void Update()
    {
        while (inbox.TryDequeue(out string json))
        {
            HandleIncomingJson(json);
        }

        if (running && txClient != null && Time.unscaledTime >= nextTelemetryTime)
        {
            nextTelemetryTime = Time.unscaledTime + Mathf.Max(0.05f, telemetryIntervalSec);
            SendTelemetry();
        }
    }

    private void HandleIncomingJson(string json)
    {
        if (controller == null) controller = FindAnyObjectByType<DobotCR10AIKController>();
        if (plyLoader == null) plyLoader = FindAnyObjectByType<PLYDirectLoader>();

        UdpCommandPacket pkt;
        try
        {
            pkt = JsonUtility.FromJson<UdpCommandPacket>(json);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[UDP Bridge] JSON không hợp lệ: {ex.Message}");
            return;
        }
        if (pkt == null || string.IsNullOrEmpty(pkt.cmd)) return;

        string cmd = pkt.cmd.ToUpperInvariant();
        LastCommandSummary = $"UDP RX: {cmd}";

        switch (cmd)
        {
            case "LOAD_TRAJECTORY":
                if (controller != null)
                {
                    controller.LoadRemoteTrajectoryFromUdp(
                        pkt.ply_path,
                        pkt.trajectory_csv,
                        pkt.sample_id,
                        pkt.method,
                        pkt.orientation_mode,
                        pkt.standoff_mm,
                        pkt.auto_play
                    );
                }
                break;
            case "PLAY":
                controller?.RemotePlay();
                break;
            case "PAUSE":
                controller?.RemotePause();
                break;
            case "RESET":
                controller?.RemoteReset();
                break;
            case "HOME":
                controller?.RemoteHome();
                break;
            case "CLEAR_PAINT":
                controller?.RemoteClearPaint();
                break;
            case "SET_SPEED":
                controller?.RemoteSetSpeed(pkt.speed);
                break;
            case "SHOWCASE":
                if (controller != null && !string.IsNullOrEmpty(pkt.method))
                    controller.LoadShowcaseMethodTrajectory(pkt.method, true);
                break;
            case "SET_MESH_MODE":
                plyLoader?.SetContinuousMeshMode(pkt.mesh);
                break;
            case "SET_HOLE_FILL":
                if (plyLoader != null)
                {
                    int idx = Mathf.Clamp(pkt.hole_fill_method, 0, 5);
                    plyLoader.SetHoleFillingMethod((PLYDirectLoader.HoleFillingMethod)idx);
                }
                break;
            case "PING":
                SendTelemetry();
                break;
        }
    }

    private void SendTelemetry()
    {
        if (controller == null || txClient == null || txEndPoint == null) return;
        try
        {
            string payload = controller.BuildTelemetryJson();
            byte[] bytes = Encoding.UTF8.GetBytes(payload);
            txClient.Send(bytes, bytes.Length, txEndPoint);
        }
        catch { }
    }
}
