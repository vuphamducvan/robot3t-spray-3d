using System;
using System.IO;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.Serialization;

/// <summary>
/// Bộ điều khiển Động học Nghịch (Inverse Kinematics) & Giao diện kiểm thử cho Dobot CR10A.
/// Giao diện phong cách Windows Ribbon UI (Dải Ruy Băng) hiện đại, thống nhất.
/// </summary>
[ExecuteAlways]
public class DobotCR10AIKController : MonoBehaviour
{
    [System.Serializable]
    public class WaypointData
    {
        public int index;
        public int segmentId;
        public bool sprayOn = true;
        public float distance_mm;
        [FormerlySerializedAs("targetPos_mm")]
        public Vector3 targetPosGlobal_mm; // Tọa độ TCP trong Global của robot (mm), nguồn dữ liệu chính
        [FormerlySerializedAs("targetPos_m")]
        public Vector3 targetPosWorld_m;   // Bản đổi sang Unity world để vẽ gizmo (m)
        public Vector3 microNormal;       // Pháp tuyến vi mô trong hệ Robot
        public float roll_deg;
        public float pitch_deg;
        public float yaw_deg;
        public float[] jointAngles_deg = new float[6];
        public float[] jointAngles_rad = new float[6];
        public float posError_mm;
        public bool isSolved;
        public int selectedSolutionIndex = -1;
        public string selectedBranchName = "";
    }

    [Header("1. Nguồn dữ liệu quỹ đạo")]
    [Tooltip("Đường dẫn file CSV quỹ đạo góc khớp hoặc tọa độ")]
    public string trajectoryCsvPath = "../landmarks_3d/runs/pants_landmarks_yolo26n_pose_250/p1_p3_test_257_to_285/unity_pipeline/04_camera_to_robot_trace.csv";
    [Tooltip("Mẫu PLY và quỹ đạo đang được đồng bộ từ latest_unity_run.json")]
    public string activeSampleId = "scene_default";
    public string sourcePlyPath = "";

    [Header("2. Kích thước hình học Dobot CR10A (mm)")]
    public float d1 = 176.5f;   // Đế -> Khớp 2
    public float a2 = 607.0f;   // Khớp 2 -> Khớp 3
    public float a3 = 568.0f;   // Khớp 3 -> Khớp 4
    public float d4 = 125.0f;   // Offset Khớp 4 -> Khớp 5
    public float d5 = 125.0f;   // Offset Khớp 5 -> Khớp 6
    public float d6 = 111.0f;   // Khớp 6 -> axis6/flange
    public float toolLength = 100.0f; // Chiều dài đầu phun TCP từ mặt bích (mm)

    [Header("3. Tham chiếu mô hình Robot")]
    [Tooltip("Script manual.cs điều khiển 6 khớp robot")]
    public manual robotManual;

    [Tooltip("Frame Global gắn với gốc robot")]
    public Transform globalReference;

    [Tooltip("TCP thực: GameObject tcp (con của axis6)")]
    public Transform tcpTransform;

    [Header("4. Trạng thái điều khiển & Kiểm thử")]
    public bool isPlaying = false;
    [Range(0, 5000)]
    public int currentWaypointIndex = 0;
    [Range(0.1f, 1.0f)]
    public float playbackSpeed = 0.5f; // Hệ số nhân tốc độ khớp
    [Range(1f, 223f)]
    public float maxJointSpeedDegPerSecond = 223f;
    [Range(1f, 1000f)]
    public float maxJointAccelerationDegPerSecond2 = 12f;
    [Tooltip("Giới hạn tốc độ riêng cho J1-J6, đơn vị độ/giây")]
    public float[] jointSpeedDegPerSecond = { 10f, 10f, 10f, 10f, 10f, 10f };

    [Header("5. Phun sơn (vệt màu đỏ)")]
    [FormerlySerializedAs("drawInkTrail")]
    public bool sprayPaintEnabled = true;
    public Color inkColor = Color.red;
    [Tooltip("Tô màu trực tiếp lên các điểm Point Cloud (nhìn rõ 360° ở mọi góc camera)")]
    public bool paintDirectlyOnPointCloud = true;
    [Tooltip("Bán kính tia phun lên bề mặt Point Cloud (mm)")]
    [Range(2f, 20f)]
    public float sprayRadiusMm = 2.5f;
    [Tooltip("Hiển thị thêm đường quỹ đạo LineRenderer nâng nổi trên bề mặt vải")]
    public bool showRaisedTrailLine = true;
    [Tooltip("Hiển thị tia nón phun 3D từ đầu súng xuống bề mặt vải khi đang bật phun")]
    public bool showSprayCone = true;
    [Tooltip("Khoảng nâng đường quỹ đạo lên trên bề mặt vải (mm) để tránh bị Point Cloud che khuất")]
    [Range(0f, 15f)]
    public float trailSurfaceOffsetMm = 2.0f;
    [Tooltip("Độ dày đường quỹ đạo nổi (mm)")]
    [Range(1f, 10f)]
    public float trailWidthMm = 4.0f;
    [Tooltip("Tham chiếu tự động tới PLYDirectLoader để phun sơn trực tiếp lên Point Cloud")]
    public PLYDirectLoader plyLoader;

    // Danh sách waypoint đã nạp
    public List<WaypointData> waypoints = new List<WaypointData>();

    // Mỗi nét bút/phân đoạn phun dùng một LineRenderer riêng. Nếu dùng chung một
    // LineRenderer, Unity sẽ tự nối điểm cuối nét trước với điểm đầu nét sau và
    // vẽ cả chuyển động đang tắt phun thành một đường đỏ.
    private LineRenderer lineRenderer;
    private readonly List<LineRenderer> spraySegmentRenderers = new List<LineRenderer>();
    private readonly List<List<Vector3>> actualTcpTrailSegments = new List<List<Vector3>>();
    private LineRenderer activeSprayRenderer;
    private List<Vector3> activeSprayTrail;
    private int activeSpraySegmentId = -1;
    private bool wasSprayingLastFrame;
    private Vector3 lastSpraySurfaceWorldPos;
    private bool hasLastSpraySurfaceWorldPos;
    private GameObject sprayConeObject;
    private Mesh sprayConeMesh;
    private Material sprayConeMaterial;
    private string activeShowcaseMethod = "";
    private Material sprayTrailMaterial;
    private bool paintingStarted;
    private bool isMovingToManualTarget;
    private bool showJointSpeedControls;
    
    // Quản lý trạng thái Windows Ribbon UI
    public int interfaceTab = 0; // 0: Trang chủ, 1: Động học, 2: Quỹ đạo & Sơn, 3: Pipeline 3D/AI, 4: Chỉ tiêu, 5: Xem (View)
    public bool ribbonExpanded = true;
    public bool showGizmos = true;
    private Vector2 dockScrollPosition;

    [Header("Quản lý hiển thị Panels (Tab View)")]
    public bool showJointsPanel = false;
    public bool showFkMonitorPanel = false;
    public bool showIkTargetPanel = false;
    public bool showTrajectoryPanel = true;
    public bool showPipelinePanel = false;
    public bool showEvaluationPanel = false;

    private string accelerationInputText = "12";
    private readonly string[] jointSpeedInputTexts = { "10", "10", "10", "10", "10", "10" };
    private readonly float[] manualTargetAnglesRad = new float[6];
    private readonly float[] jointVelocitiesRadPerSecond = new float[6];

    private readonly Dictionary<int, int> customWaypointConfigurations = new Dictionary<int, int>();
    private Vector2 waypointSolsScroll = Vector2.zero;
    private BenchmarkSummaryData loadedBenchmark;
    private string benchmarkLoadError;
    private bool benchmarkLoadAttempted;
    private int selectedBenchmarkMethodIndex = 0;

    private void Awake()
    {
        EnsureComponents();
        LoadAllSettings();
    }

    private string zividAutoMethod = "P3_P4";
    private bool zividHookRegistered = false;
    private UnityUdpClientBridge udpBridge;

    private void Start()
    {
        EnsureComponents();
        LoadAllSettings();
        UseLatestGeneratedRunIfAvailable();
        LoadTrajectoryFile();
        EnsureCameraController();
        EnsureZividEventHook();
        EnsureUdpBridge();
    }

    private void EnsureUdpBridge()
    {
        udpBridge = GetComponent<UnityUdpClientBridge>();
        if (udpBridge == null)
        {
            udpBridge = gameObject.AddComponent<UnityUdpClientBridge>();
        }
    }

    private void EnsureZividEventHook()
    {
        if (plyLoader == null) plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        if (plyLoader != null && !zividHookRegistered)
        {
            plyLoader.OnZividCaptureCompleted += HandleZividCaptureCompleted;
            zividHookRegistered = true;
        }
    }

    private void HandleZividCaptureCompleted(ZividCaptureData cap)
    {
        if (cap == null || !cap.auto_planned || string.IsNullOrEmpty(cap.trajectory_csv) || !File.Exists(cap.trajectory_csv))
            return;

        isPlaying = false;
        isMovingToManualTarget = false;
        paintingStarted = false;
        currentWaypointIndex = 0;
        ClearInkTrails();
        if (plyLoader != null) plyLoader.ResetPaintedColors();

        inkColor = Color.red;
        if (sprayTrailMaterial != null) sprayTrailMaterial.color = inkColor;
        if (sprayConeMaterial != null) sprayConeMaterial.color = new Color(inkColor.r, inkColor.g, inkColor.b, 0.35f);

        activeShowcaseMethod = $"ZIVID_{cap.planned_method}";
        sourcePlyPath = cap.ply_path;
        trajectoryCsvPath = cap.trajectory_csv;
        LoadTrajectoryFile();
        activeSampleId = $"{cap.sample_id} [Zivid Auto {cap.planned_method}]";
        currentWaypointIndex = 0;
        if (waypoints.Count > 0)
        {
            ApplyWaypoint(0);
            paintingStarted = waypoints[0].sprayOn;
            if (Application.isPlaying)
                isPlaying = true;
        }
        Debug.Log($"[CR10A IK] Zivid 1-chạm hoàn tất: nạp {cap.sample_id} + tự chạy [{cap.planned_method}] ({waypoints.Count} điểm).");
    }

    private void UseLatestGeneratedRunIfAvailable()
    {
        if (!LatestUnityRunManifest.TryLoad(out LatestUnityRunData run, out string error))
            return;
        if (run == null)
        {
            trajectoryCsvPath = "__INVALID_LATEST_UNITY_RUN__.csv";
            activeSampleId = "INVALID";
            Debug.LogError($"[CR10A IK] CHẶN QUỸ ĐẠO: {error}");
            return;
        }
        if (!TraceMatchesManifest(run.trajectory_csv, run.sample_id, run.source_ply, out error))
        {
            trajectoryCsvPath = "__MISMATCHED_SAMPLE_AND_TRAJECTORY__.csv";
            activeSampleId = "MISMATCH";
            Debug.LogError($"[CR10A IK] CHẶN QUỸ ĐẠO LỆCH MẪU: {error}");
            return;
        }
        trajectoryCsvPath = run.trajectory_csv;
        sourcePlyPath = run.source_ply;
        activeSampleId = run.sample_id;
        Debug.Log($"[CR10A IK] Đồng bộ mẫu {activeSampleId}: PLY + trajectory cùng một run.");
    }

    private static bool TraceMatchesManifest(string csvPath, string sampleId,
                                             string sourcePly, out string error)
    {
        error = null;
        try
        {
            using (StreamReader reader = new StreamReader(csvPath))
            {
                string headerLine = reader.ReadLine();
                string firstLine = reader.ReadLine();
                if (headerLine == null || firstLine == null)
                    throw new InvalidDataException("CSV quỹ đạo rỗng");
                string[] headers = headerLine.Split(',');
                string[] values = firstLine.Split(',');
                int sampleIndex = Array.IndexOf(headers, "sample_id");
                int plyIndex = Array.IndexOf(headers, "source_ply");
                if (sampleIndex < 0 || plyIndex < 0 || sampleIndex >= values.Length || plyIndex >= values.Length)
                    throw new InvalidDataException("CSV thiếu sample_id/source_ply");
                if (!string.Equals(values[sampleIndex].Trim(), sampleId, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"sample_id CSV={values[sampleIndex]} nhưng manifest={sampleId}");
                string csvPly = Path.GetFullPath(values[plyIndex].Trim());
                string manifestPly = Path.GetFullPath(sourcePly);
                if (!string.Equals(csvPly, manifestPly, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("source_ply trong CSV không trùng manifest");
            }
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private void OnDisable()
    {
        SaveAllSettings();
    }

    private void OnDestroy()
    {
        if (plyLoader != null && zividHookRegistered)
        {
            plyLoader.OnZividCaptureCompleted -= HandleZividCaptureCompleted;
            zividHookRegistered = false;
        }
        SaveAllSettings();
    }

    public void SaveAllSettings()
    {
        PlayerPrefs.SetInt("CR10A_V2_ShowJoints", showJointsPanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_ShowFk", showFkMonitorPanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_ShowIk", showIkTargetPanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_ShowTrajectory", showTrajectoryPanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_ShowPipeline", showPipelinePanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_ShowEvaluation", showEvaluationPanel ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_RibbonExpanded", ribbonExpanded ? 1 : 0);
        PlayerPrefs.SetInt("CR10A_V2_InterfaceTab", interfaceTab);
        PlayerPrefs.SetInt("CR10A_V2_ShowGizmos", showGizmos ? 1 : 0);

        PlayerPrefs.SetFloat("CR10A_PlaybackSpeed", playbackSpeed);
        PlayerPrefs.SetFloat("CR10A_MaxJointSpeed", maxJointSpeedDegPerSecond);
        PlayerPrefs.SetFloat("CR10A_MaxJointAcc", maxJointAccelerationDegPerSecond2);
        PlayerPrefs.SetInt("CR10A_SprayPaint", sprayPaintEnabled ? 1 : 0);
        PlayerPrefs.SetString("CR10A_TrajectoryCsv", trajectoryCsvPath);

        // Lưu danh sách cấu hình waypoint tùy chỉnh
        List<string> entries = new List<string>();
        foreach (var kvp in customWaypointConfigurations)
        {
            entries.Add($"{kvp.Key}:{kvp.Value}");
        }
        string key = "CR10A_CustomWpConfigs_" + (string.IsNullOrEmpty(trajectoryCsvPath) ? "default" : trajectoryCsvPath.Replace("/", "_").Replace("\\", "_"));
        PlayerPrefs.SetString(key, string.Join(";", entries));

        PlayerPrefs.Save();
    }

    public void LoadAllSettings()
    {
        if (PlayerPrefs.HasKey("CR10A_V2_ShowTrajectory"))
        {
            showJointsPanel = PlayerPrefs.GetInt("CR10A_V2_ShowJoints", 0) == 1;
            showFkMonitorPanel = PlayerPrefs.GetInt("CR10A_V2_ShowFk", 0) == 1;
            showIkTargetPanel = PlayerPrefs.GetInt("CR10A_V2_ShowIk", 0) == 1;
            showTrajectoryPanel = PlayerPrefs.GetInt("CR10A_V2_ShowTrajectory", 1) == 1;
            showPipelinePanel = PlayerPrefs.GetInt("CR10A_V2_ShowPipeline", 0) == 1;
            showEvaluationPanel = PlayerPrefs.GetInt("CR10A_V2_ShowEvaluation", 0) == 1;
            ribbonExpanded = PlayerPrefs.GetInt("CR10A_V2_RibbonExpanded", 1) == 1;
            interfaceTab = PlayerPrefs.GetInt("CR10A_V2_InterfaceTab", 0);
            showGizmos = PlayerPrefs.GetInt("CR10A_V2_ShowGizmos", 1) == 1;

            playbackSpeed = PlayerPrefs.GetFloat("CR10A_PlaybackSpeed", playbackSpeed);
            maxJointSpeedDegPerSecond = PlayerPrefs.GetFloat("CR10A_MaxJointSpeed", maxJointSpeedDegPerSecond);
            maxJointAccelerationDegPerSecond2 = PlayerPrefs.GetFloat("CR10A_MaxJointAcc", maxJointAccelerationDegPerSecond2);
            sprayPaintEnabled = PlayerPrefs.GetInt("CR10A_SprayPaint", sprayPaintEnabled ? 1 : 0) == 1;
        }
        else
        {
            // Bố cục gọn gàng mặc định: chỉ hiện 1 bảng Điều khiển Quỹ đạo & Phun, để thoáng tối đa khung nhìn 3D
            showJointsPanel = false;
            showFkMonitorPanel = false;
            showIkTargetPanel = false;
            showTrajectoryPanel = true;
            showPipelinePanel = false;
            showEvaluationPanel = false;
        }

        customWaypointConfigurations.Clear();
        string key = "CR10A_CustomWpConfigs_" + (string.IsNullOrEmpty(trajectoryCsvPath) ? "default" : trajectoryCsvPath.Replace("/", "_").Replace("\\", "_"));
        if (PlayerPrefs.HasKey(key))
        {
            string raw = PlayerPrefs.GetString(key, "");
            if (!string.IsNullOrEmpty(raw))
            {
                string[] entries = raw.Split(';');
                foreach (string entry in entries)
                {
                    string[] parts = entry.Split(':');
                    if (parts.Length == 2 && int.TryParse(parts[0], out int wpIdx) && int.TryParse(parts[1], out int solIdx))
                    {
                        customWaypointConfigurations[wpIdx] = solIdx;
                    }
                }
            }
        }
    }

    private void EnsureComponents()
    {
        EnsureJointSpeedSettings();

        if (robotManual == null)
        {
            robotManual = GetComponent<manual>() ?? FindAnyObjectByType<manual>();
        }

        if (plyLoader == null)
        {
            plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        }

        if (globalReference == null && robotManual != null && robotManual.axisTransforms != null &&
            robotManual.axisTransforms.Length > 0 && robotManual.axisTransforms[0] != null)
            globalReference = robotManual.axisTransforms[0].parent;

        if (globalReference == null)
        {
            GameObject globalObject = GameObject.Find("Global");
            if (globalObject != null)
                globalReference = globalObject.transform;
        }

        if (tcpTransform == null && robotManual != null && robotManual.axisTransforms != null && robotManual.axisTransforms.Length >= 6)
        {
            Transform finalJoint = robotManual.axisTransforms[5];
            if (finalJoint != null)
            {
                tcpTransform = FindDescendant(finalJoint, "tcp");
                if (tcpTransform == null)
                    tcpTransform = FindDescendant(finalJoint, "axis6") ?? finalJoint;
            }
        }

        lineRenderer = GetComponent<LineRenderer>();
        if (lineRenderer == null)
        {
            lineRenderer = gameObject.AddComponent<LineRenderer>();
        }
        // Component cũ chỉ được giữ để tương thích Scene; các nét mới được vẽ
        // bằng những renderer con độc lập và không thể nối qua khoảng hở.
        lineRenderer.positionCount = 0;
        lineRenderer.enabled = false;
        if (sprayTrailMaterial == null)
        {
            Shader shader = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Sprites/Default");
            sprayTrailMaterial = new Material(shader);
            sprayTrailMaterial.color = inkColor;
        }
    }

    private void EnsureJointSpeedSettings()
    {
        if (jointSpeedDegPerSecond == null || jointSpeedDegPerSecond.Length != 6)
        {
            float[] speeds = new float[6];
            for (int joint = 0; joint < speeds.Length; joint++)
                speeds[joint] = jointSpeedDegPerSecond != null && joint < jointSpeedDegPerSecond.Length
                    ? jointSpeedDegPerSecond[joint]
                    : maxJointSpeedDegPerSecond;
            jointSpeedDegPerSecond = speeds;
        }

        float[] hardwareLimits = { 150f, 150f, 180f, 223f, 223f, 223f };
        for (int joint = 0; joint < jointSpeedDegPerSecond.Length; joint++)
            jointSpeedDegPerSecond[joint] = Mathf.Clamp(jointSpeedDegPerSecond[joint], 1f, hardwareLimits[joint]);
    }

    [ContextMenu("Nạp file quỹ đạo CSV")]
    public void LoadTrajectoryFile()
    {
        string fullPath = trajectoryCsvPath;
        if (!Path.IsPathRooted(fullPath))
        {
            fullPath = Path.Combine(Application.dataPath, "..", trajectoryCsvPath);
        }

        if (!File.Exists(fullPath))
        {
            string altPath = Path.Combine(Application.dataPath, "..", "..", trajectoryCsvPath);
            if (File.Exists(altPath)) fullPath = altPath;
        }

        if (!File.Exists(fullPath))
        {
            Debug.LogWarning($"[CR10A IK] Chưa tìm thấy file {fullPath}.");
            return;
        }

        waypoints.Clear();
        ClearInkTrails();
        paintingStarted = false;
        isMovingToManualTarget = false;

        try
        {
            string[] lines = File.ReadAllLines(fullPath);
            if (lines.Length <= 1) return;

            string[] headers = lines[0].Split(',');
            int idx_j1 = Array.IndexOf(headers, "j1_deg");
            int idx_x = Array.IndexOf(headers, "x_mm");
            int idx_y = Array.IndexOf(headers, "y_mm");
            int idx_z = Array.IndexOf(headers, "z_mm");
            if (idx_x < 0) idx_x = Array.IndexOf(headers, "robot_x_mm");
            if (idx_y < 0) idx_y = Array.IndexOf(headers, "robot_y_mm");
            if (idx_z < 0) idx_z = Array.IndexOf(headers, "robot_z_mm");
            int idx_roll = Array.IndexOf(headers, "roll_deg");
            int idx_pitch = Array.IndexOf(headers, "pitch_deg");
            int idx_yaw = Array.IndexOf(headers, "yaw_deg");
            int idx_dist = Array.IndexOf(headers, "dist_mm");
            if (idx_dist < 0) idx_dist = Array.IndexOf(headers, "distance_mm");
            int idx_segment = Array.IndexOf(headers, "segment_id");
            int idx_spray = Array.IndexOf(headers, "spray_on");
            int idx_sample = Array.IndexOf(headers, "sample_id");
            int idx_source_ply = Array.IndexOf(headers, "source_ply");
            int idx_normal_x = Array.IndexOf(headers, "robot_normal_x");
            int idx_normal_y = Array.IndexOf(headers, "robot_normal_y");
            int idx_normal_z = Array.IndexOf(headers, "robot_normal_z");

            if (idx_x < 0 || idx_y < 0 || idx_z < 0)
                throw new InvalidDataException("CSV thiếu các cột tọa độ robot x/y/z.");

            for (int i = 1; i < lines.Length; i++)
            {
                if (string.IsNullOrWhiteSpace(lines[i])) continue;
                string[] cols = lines[i].Split(',');

                WaypointData wp = new WaypointData();
                wp.index = i - 1;
                wp.segmentId = idx_segment >= 0 ? int.Parse(cols[idx_segment], CultureInfo.InvariantCulture) : 0;
                wp.sprayOn = idx_spray < 0 || bool.Parse(cols[idx_spray]);
                if (i == 1 && idx_sample >= 0)
                    activeSampleId = cols[idx_sample].Trim();
                if (i == 1 && idx_source_ply >= 0)
                    sourcePlyPath = cols[idx_source_ply].Trim();
                wp.distance_mm = idx_dist >= 0 ? float.Parse(cols[idx_dist], CultureInfo.InvariantCulture) : (i - 1) * 1.0f;

                float x_mm = float.Parse(cols[idx_x], CultureInfo.InvariantCulture);
                float y_mm = float.Parse(cols[idx_y], CultureInfo.InvariantCulture);
                float z_mm = float.Parse(cols[idx_z], CultureInfo.InvariantCulture);
                wp.targetPosGlobal_mm = new Vector3(x_mm, y_mm, z_mm);
                Vector3 pointInRobotGlobal = wp.targetPosGlobal_mm * 0.001f;
                wp.targetPosWorld_m = globalReference != null
                    ? globalReference.TransformPoint(pointInRobotGlobal)
                    : pointInRobotGlobal;
                if (idx_normal_x >= 0 && idx_normal_y >= 0 && idx_normal_z >= 0)
                {
                    wp.microNormal = new Vector3(
                        float.Parse(cols[idx_normal_x], CultureInfo.InvariantCulture),
                        float.Parse(cols[idx_normal_y], CultureInfo.InvariantCulture),
                        float.Parse(cols[idx_normal_z], CultureInfo.InvariantCulture));
                }

                wp.roll_deg = idx_roll >= 0 ? float.Parse(cols[idx_roll], CultureInfo.InvariantCulture) : 0f;
                wp.pitch_deg = idx_pitch >= 0 ? float.Parse(cols[idx_pitch], CultureInfo.InvariantCulture) : 0f;
                wp.yaw_deg = idx_yaw >= 0 ? float.Parse(cols[idx_yaw], CultureInfo.InvariantCulture) : 0f;

                if (idx_j1 >= 0)
                {
                    for (int j = 0; j < 6; j++)
                    {
                        wp.jointAngles_deg[j] = float.Parse(cols[idx_j1 + j], CultureInfo.InvariantCulture);
                        wp.jointAngles_rad[j] = wp.jointAngles_deg[j] * Mathf.Deg2Rad;
                    }
                    wp.isSolved = true;
                }
                else
                {
                    Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
                    float[] prevAngles = waypoints.Count > 0 ? waypoints[waypoints.Count - 1].jointAngles_rad : null;
                    var sols = DobotCR10AKinematics.SolveTcpPose(wp.targetPosGlobal_mm, rot, prevAngles, toolLength, useAdaptiveTilt: true);
                    if (sols != null && sols.Count > 0)
                    {
                        var best = sols[0];
                        for (int j = 0; j < 6; j++)
                        {
                            wp.jointAngles_rad[j] = (float)best.jointsRad[j];
                            wp.jointAngles_deg[j] = (float)best.jointsDeg[j];
                        }
                        wp.isSolved = true;
                        wp.posError_mm = (float)best.positionErrorMm;
                    }
                }

                waypoints.Add(wp);
            }

            int solvedCount = waypoints.FindAll(wp => wp.isSolved).Count;
            int sprayCount = waypoints.FindAll(wp => wp.sprayOn).Count;
            int segmentCount = waypoints.Count == 0 ? 0 : waypoints[waypoints.Count - 1].segmentId + 1;
            Debug.Log($"[CR10A IK] PASS: nạp {waypoints.Count} waypoint, IK {solvedCount}/{waypoints.Count}, " +
                $"{segmentCount} đoạn, phun {sprayCount}, chuyển tiếp {waypoints.Count - sprayCount}. File: {fullPath}");
            currentWaypointIndex = Mathf.Clamp(currentWaypointIndex, 0, waypoints.Count - 1);
            ApplySavedWaypointConfigurations();
        }
        catch (Exception ex)
        {
            Debug.LogError($"[CR10A IK] Lỗi khi đọc file CSV: {ex.Message}");
        }
    }

    private void ApplySavedWaypointConfigurations()
    {
        if (waypoints == null || waypoints.Count == 0 || customWaypointConfigurations.Count == 0) return;
        foreach (var kvp in customWaypointConfigurations)
        {
            int idx = kvp.Key;
            int solIdx = kvp.Value;
            if (idx >= 0 && idx < waypoints.Count)
            {
                WaypointData wp = waypoints[idx];
                Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
                float[] seed = idx > 0 ? waypoints[idx - 1].jointAngles_rad : null;
                var sols = DobotCR10AKinematics.SolveTcpPose(wp.targetPosGlobal_mm, rot, seed, toolLength, useAdaptiveTilt: true);
                if (sols != null && solIdx >= 0 && solIdx < sols.Count)
                {
                    var chosen = sols[solIdx];
                    for (int j = 0; j < 6; j++)
                    {
                        wp.jointAngles_rad[j] = (float)chosen.jointsRad[j];
                        wp.jointAngles_deg[j] = (float)chosen.jointsDeg[j];
                    }
                    wp.isSolved = true;
                    wp.posError_mm = (float)chosen.positionErrorMm;
                    wp.selectedSolutionIndex = solIdx;
                    wp.selectedBranchName = chosen.branchName;
                }
            }
        }
    }

    private void LoadNamedTrajectory(string relativePath)
    {
        isPlaying = false;
        isMovingToManualTarget = false;
        trajectoryCsvPath = relativePath;
        LoadTrajectoryFile();
        SaveAllSettings();
    }

    public void LoadPantsOutlineTrajectory()
    {
        LoadNamedTrajectory("output_drawing/pants_outline_cr10a.csv");
    }

    public void LoadTriangleTestTrajectory()
    {
        LoadNamedTrajectory("output_drawing/triangle_test_cr10a.csv");
    }

    [ContextMenu("Tính lại toàn bộ waypoint bằng Thuần Giải Tích")]
    public void RecomputeAllWaypointsAnalyticalIK()
    {
        if (waypoints == null || waypoints.Count == 0) return;
        int solvedCount = 0;
        float[] lastAngles = null;

        for (int i = 0; i < waypoints.Count; i++)
        {
            WaypointData wp = waypoints[i];
            Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
            var sols = DobotCR10AKinematics.SolveTcpPose(wp.targetPosGlobal_mm, rot, lastAngles, toolLength, useAdaptiveTilt: true);
            if (sols != null && sols.Count > 0)
            {
                var best = sols[0];
                for (int j = 0; j < 6; j++)
                {
                    wp.jointAngles_rad[j] = (float)best.jointsRad[j];
                    wp.jointAngles_deg[j] = (float)best.jointsDeg[j];
                }
                wp.isSolved = true;
                wp.posError_mm = (float)best.positionErrorMm;
                lastAngles = wp.jointAngles_rad;
                solvedCount++;
            }
        }
        Debug.Log($"[CR10A IK] Đã giải tích thành công {solvedCount}/{waypoints.Count} waypoint bằng Closed-Form Analytical IK.");
    }

    private void Update()
    {
        if (waypoints.Count == 0 && !isMovingToManualTarget) return;

        if (isMovingToManualTarget && Application.isPlaying)
        {
            if (MoveTowardJointAngles(manualTargetAnglesRad, Time.deltaTime, false))
                isMovingToManualTarget = false;
        }
        else if (isPlaying && Application.isPlaying && waypoints.Count > 0)
        {
            if (MoveTowardWaypoint(currentWaypointIndex, Time.deltaTime))
            {
                paintingStarted = waypoints[currentWaypointIndex].sprayOn;
                if (currentWaypointIndex >= waypoints.Count - 1)
                    isPlaying = false;
                else
                    currentWaypointIndex++;
            }
        }

        UpdateInkTrail();
    }

    private void MoveToWaypointGradually(int index)
    {
        if (index < 0 || index >= waypoints.Count) return;

        WaypointData waypoint = waypoints[index];
        if (!waypoint.isSolved || waypoint.jointAngles_rad == null || waypoint.jointAngles_rad.Length < 6)
            return;

        currentWaypointIndex = index;
        paintingStarted = false;
        for (int joint = 0; joint < manualTargetAnglesRad.Length; joint++)
            manualTargetAnglesRad[joint] = waypoint.jointAngles_rad[joint];
        isMovingToManualTarget = true;
    }

    public void ApplyWaypoint(int index)
    {
        if (index < 0 || index >= waypoints.Count) return;
        currentWaypointIndex = index;
        paintingStarted = false;

        WaypointData wp = waypoints[index];

        if (robotManual != null && wp.isSolved)
        {
            robotManual.axis0 = wp.jointAngles_rad[0];
            robotManual.axis1 = wp.jointAngles_rad[1];
            robotManual.axis2 = wp.jointAngles_rad[2];
            robotManual.axis3 = wp.jointAngles_rad[3];
            robotManual.axis4 = wp.jointAngles_rad[4];
            robotManual.axis5 = wp.jointAngles_rad[5];

            robotManual.ApplyRotations();
        }
    }

    private bool MoveTowardWaypoint(int index, float deltaTime)
    {
        if (robotManual == null || index < 0 || index >= waypoints.Count)
            return false;

        WaypointData waypoint = waypoints[index];
        if (!waypoint.isSolved || waypoint.jointAngles_rad == null || waypoint.jointAngles_rad.Length < 6)
            return true;

        return MoveTowardJointAngles(
            waypoint.jointAngles_rad, deltaTime, waypoint.sprayOn, waypoint.segmentId);
    }

    private bool MoveTowardJointAngles(float[] targetAnglesRad, float deltaTime,
        bool allowSpraying, int spraySegmentId = -1)
    {
        if (robotManual == null || targetAnglesRad == null || targetAnglesRad.Length < 6)
            return false;

        float speedScale = Mathf.Clamp(playbackSpeed, 0.1f, 1f);
        float globalSpeedLimit = Mathf.Clamp(maxJointSpeedDegPerSecond, 1f, 223f);
        float maxAccelerationRad = Mathf.Clamp(maxJointAccelerationDegPerSecond2, 1f, 1000f) *
            speedScale * Mathf.Deg2Rad;
        float frameTime = Mathf.Max(0f, deltaTime);
        float[] current =
        {
            robotManual.axis0, robotManual.axis1, robotManual.axis2,
            robotManual.axis3, robotManual.axis4, robotManual.axis5
        };
        bool arrived = true;

        for (int joint = 0; joint < 6; joint++)
        {
            float deltaDeg = Mathf.DeltaAngle(current[joint] * Mathf.Rad2Deg,
                targetAnglesRad[joint] * Mathf.Rad2Deg);
            float deltaRad = deltaDeg * Mathf.Deg2Rad;
            if (Mathf.Abs(deltaDeg) <= 0.05f)
            {
                current[joint] += deltaRad;
                jointVelocitiesRadPerSecond[joint] = 0f;
                continue;
            }

            arrived = false;
            float jointSpeedLimit = Mathf.Clamp(jointSpeedDegPerSecond[joint], 1f,
                Mathf.Min(globalSpeedLimit, GetHardwareJointSpeedLimit(joint)));
            float maxVelocityRad = jointSpeedLimit * speedScale * Mathf.Deg2Rad;
            float stoppingSpeed = Mathf.Sqrt(2f * maxAccelerationRad * Mathf.Abs(deltaRad));
            float desiredSpeed = Mathf.Sign(deltaRad) * Mathf.Min(maxVelocityRad, stoppingSpeed);
            jointVelocitiesRadPerSecond[joint] = Mathf.MoveTowards(
                jointVelocitiesRadPerSecond[joint], desiredSpeed, maxAccelerationRad * frameTime);
            float stepRad = jointVelocitiesRadPerSecond[joint] * frameTime;

            if (Mathf.Sign(stepRad) == Mathf.Sign(deltaRad) &&
                Mathf.Abs(stepRad) >= Mathf.Abs(deltaRad))
            {
                current[joint] += deltaRad;
                jointVelocitiesRadPerSecond[joint] = 0f;
            }
            else
            {
                current[joint] += stepRad;
            }
        }

        robotManual.axis0 = current[0];
        robotManual.axis1 = current[1];
        robotManual.axis2 = current[2];
        robotManual.axis3 = current[3];
        robotManual.axis4 = current[4];
        robotManual.axis5 = current[5];
        robotManual.ApplyRotations();

        bool sprayingNow = allowSpraying && sprayPaintEnabled && paintingStarted && tcpTransform != null;
        if (sprayingNow)
        {
            if (plyLoader == null)
                plyLoader = FindAnyObjectByType<PLYDirectLoader>();

            Vector3 rawTcpPos = tcpTransform.position;
            Vector3 gunDirWorld = GetSprayGunDirectionWorld();
            Vector3 surfaceHitPos = rawTcpPos;
            bool hitSurface = plyLoader != null &&
                plyLoader.RaycastSurfaceWorldPoint(rawTcpPos, gunDirWorld, 0.30f, out surfaceHitPos);
            Vector3 paintCenterPos = hitSurface ? surfaceHitPos : rawTcpPos;
            Vector3 raisedTrailPos = paintCenterPos + Vector3.up * (Mathf.Max(0f, trailSurfaceOffsetMm) * 0.001f);
            bool startingNewSegment = !wasSprayingLastFrame || activeSpraySegmentId != spraySegmentId;

            UpdateSprayConeVisual(true, rawTcpPos, paintCenterPos);

            if (startingNewSegment || (showRaisedTrailLine && activeSprayRenderer == null))
            {
                if (showRaisedTrailLine)
                {
                    BeginInkTrailSegment(spraySegmentId, raisedTrailPos);
                }
                else
                {
                    activeSpraySegmentId = spraySegmentId;
                }
            }

            if (showRaisedTrailLine && activeSprayTrail != null)
            {
                if (activeSprayTrail.Count == 0 ||
                    Vector3.Distance(activeSprayTrail[activeSprayTrail.Count - 1], raisedTrailPos) >= 0.0005f)
                {
                    activeSprayTrail.Add(raisedTrailPos);
                    if (activeSprayTrail.Count > 7000)
                        activeSprayTrail.RemoveRange(0, activeSprayTrail.Count - 7000);
                }
            }

            if (paintDirectlyOnPointCloud && plyLoader != null)
            {
                float radiusM = Mathf.Clamp(sprayRadiusMm, 0.5f, 30f) * 0.001f;
                if (startingNewSegment || !hasLastSpraySurfaceWorldPos)
                {
                    plyLoader.PaintSpraySegment(paintCenterPos, paintCenterPos, (Color32)inkColor, radiusM);
                    lastSpraySurfaceWorldPos = paintCenterPos;
                    hasLastSpraySurfaceWorldPos = true;
                }
                else if (Vector3.Distance(lastSpraySurfaceWorldPos, paintCenterPos) >= 0.0005f)
                {
                    plyLoader.PaintSpraySegment(lastSpraySurfaceWorldPos, paintCenterPos, (Color32)inkColor, radiusM);
                    lastSpraySurfaceWorldPos = paintCenterPos;
                }
            }
        }
        else
        {
            hasLastSpraySurfaceWorldPos = false;
            UpdateSprayConeVisual(false, Vector3.zero, Vector3.zero);
        }
        wasSprayingLastFrame = sprayingNow;

        return arrived;
    }

    private static float GetHardwareJointSpeedLimit(int joint)
    {
        switch (joint)
        {
            case 0:
            case 1: return 150f;
            case 2: return 180f;
            default: return 223f;
        }
    }

    private void UpdateInkTrail()
    {
        for (int segment = 0; segment < spraySegmentRenderers.Count; segment++)
        {
            LineRenderer renderer = spraySegmentRenderers[segment];
            List<Vector3> points = actualTcpTrailSegments[segment];
            if (renderer == null) continue;
            renderer.enabled = showRaisedTrailLine;
            if (!showRaisedTrailLine) continue;
            renderer.positionCount = points.Count;
            if (points.Count > 0)
                renderer.SetPositions(points.ToArray());
        }
    }

    private void BeginInkTrailSegment(int segmentId, Vector3 startPosition)
    {
        GameObject trailObject = new GameObject(
            $"SprayTrail_{spraySegmentRenderers.Count:000}_Segment_{segmentId}");
        trailObject.transform.SetParent(transform, true);
        trailObject.layer = gameObject.layer;

        LineRenderer renderer = trailObject.AddComponent<LineRenderer>();
        float widthM = Mathf.Clamp(trailWidthMm, 1f, 15f) * 0.001f;
        renderer.startWidth = widthM;
        renderer.endWidth = widthM;
        renderer.numCapVertices = 6;
        renderer.numCornerVertices = 6;
        renderer.useWorldSpace = true;
        renderer.sharedMaterial = sprayTrailMaterial;
        renderer.startColor = inkColor;
        renderer.endColor = inkColor;
        renderer.sortingLayerID = lineRenderer != null ? lineRenderer.sortingLayerID : 0;
        renderer.sortingOrder = lineRenderer != null ? lineRenderer.sortingOrder + 1 : 1;
        renderer.enabled = showRaisedTrailLine;
        renderer.positionCount = 1;
        renderer.SetPosition(0, startPosition);

        activeSprayRenderer = renderer;
        activeSprayTrail = new List<Vector3> { startPosition };
        activeSpraySegmentId = segmentId;
        spraySegmentRenderers.Add(renderer);
        actualTcpTrailSegments.Add(activeSprayTrail);
        Debug.Log($"[CR10A IK] Bắt đầu vệt phun độc lập cho đoạn {segmentId + 1}; " +
            "chuyển động giữa các đoạn vẫn tắt phun.");
    }

    private void ClearInkTrails()
    {
        foreach (LineRenderer renderer in spraySegmentRenderers)
        {
            if (renderer == null) continue;
            if (Application.isPlaying)
                Destroy(renderer.gameObject);
            else
                DestroyImmediate(renderer.gameObject);
        }
        spraySegmentRenderers.Clear();
        actualTcpTrailSegments.Clear();
        activeSprayRenderer = null;
        activeSprayTrail = null;
        activeSpraySegmentId = -1;
        wasSprayingLastFrame = false;
        hasLastSpraySurfaceWorldPos = false;
        UpdateSprayConeVisual(false, Vector3.zero, Vector3.zero);
        if (lineRenderer != null)
            lineRenderer.positionCount = 0;
        if (plyLoader == null)
            plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        if (plyLoader != null)
            plyLoader.ResetPaintedColors();
    }

    // =========================================================================
    // GIAO DIỆN KIỂU WINDOWS RIBBON (DẢI RUY BĂNG) THỐNG NHẤT
    // =========================================================================

    private void OnGUI()
    {
        AntigravityUITheme.EnsureInitialized();
        if (robotManual == null) EnsureComponents();

        float screenW = Screen.width;
        float headerHeight = 38f;
        float stripHeight = ribbonExpanded ? 96f : 0f;
        float totalRibbonH = headerHeight + stripHeight;

        // 1. THANH RUY BĂNG TRÊN CÙNG (TOP RIBBON BAR - NỀN TỐI PHẲNG ANTIGRAVITY)
        GUI.DrawTexture(new Rect(0, 0, screenW, totalRibbonH), AntigravityUITheme.TexBgHeader);
        GUI.DrawTexture(new Rect(0, totalRibbonH - 1, screenW, 1), AntigravityUITheme.TexBorder);
        if (ribbonExpanded)
        {
            GUI.DrawTexture(new Rect(0, headerHeight, screenW, stripHeight), AntigravityUITheme.TexBgStrip);
            GUI.DrawTexture(new Rect(0, headerHeight - 1, screenW, 1), AntigravityUITheme.TexBorder);
        }

        // Header Line: Logo + Tabs + Status Badges
        GUILayout.BeginArea(new Rect(12, 3, screenW - 24, headerHeight));
        GUILayout.BeginHorizontal();

        // Brand Title
        GUILayout.Label("DOBOT CR10A WORKBENCH", AntigravityUITheme.StyleHeaderTitle, GUILayout.Width(240));

        // Ribbon Tabs phong cách Antigravity
        string[] tabNames = {
            "TRANG CHỦ",
            "ĐỘNG HỌC",
            "QUỸ ĐẠO & SƠN",
            "PIPELINE 3D / AI",
            "CHỈ TIÊU ĐÁNH GIÁ",
            "XEM (VIEW)"
        };

        for (int t = 0; t < tabNames.Length; t++)
        {
            bool isCurrent = (interfaceTab == t);
            if (AntigravityUITheme.RibbonTab(tabNames[t], isCurrent, t == 4 ? 150f : 135f, 30f))
            {
                interfaceTab = t;
            }
        }

        GUILayout.FlexibleSpace();

        if (GUILayout.Button("Mở Web Studio", AntigravityUITheme.StylePrimaryButton, GUILayout.Width(118), GUILayout.Height(26)))
        {
            Application.OpenURL("http://127.0.0.1:8080");
        }

        // Ribbon Collapse/Expand Toggle
        if (GUILayout.Button(ribbonExpanded ? "Thu gọn" : "Mở rộng", AntigravityUITheme.StyleButton, GUILayout.Width(76), GUILayout.Height(26)))
        {
            ribbonExpanded = !ribbonExpanded;
        }

        GUILayout.EndHorizontal();
        GUILayout.EndArea();

        // 2. DẢI CÔNG CỤ RUY BĂNG NGANG (COMMAND RIBBON STRIP)
        if (ribbonExpanded)
        {
            GUILayout.BeginArea(new Rect(12, headerHeight + 2, screenW - 24, stripHeight - 4));
            GUILayout.BeginHorizontal();

            RobotCameraController rcc = EnsureCameraController();

            if (interfaceTab == 0)
            {
                // TAB 0: TRANG CHỦ (TỔNG HỢP CÁC LỆNH CƠ BẢN)
                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(300));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Home (0°)", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.ResetAllSlidersToZero(); }
                if (GUILayout.Button("Bích Cắm Xuống", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.SetFlangeDownTargetAndApplyIk(); }
                if (GUILayout.Button("Lấy Pose FK", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.CopyCurrentPoseToTarget(); }
                if (GUILayout.Button("Giải IK", AntigravityUITheme.StylePrimaryButton, GUILayout.Height(36))) { robotManual?.SolveAndApplyIk(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("THAO TÁC CƠ BẢN", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(240));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button(isPlaying ? "TẠM DỪNG" : "CHẠY", isPlaying ? AntigravityUITheme.StyleButton : AntigravityUITheme.StylePrimaryButton, GUILayout.Height(36))) { isPlaying = !isPlaying; }
                if (GUILayout.Button("VỀ ĐẦU", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { isPlaying = false; MoveToWaypointGradually(0); }
                if (GUILayout.Button("RESET VỆT", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { ClearInkTrails(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("VẬN HÀNH QUỸ ĐẠO", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(310));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("P1", activeShowcaseMethod == "P1" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P1", true);
                if (GUILayout.Button("P3", activeShowcaseMethod == "P3" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P3", true);
                if (GUILayout.Button("P4", activeShowcaseMethod == "P4" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P4", true);
                if (GUILayout.Button("P3+P4", activeShowcaseMethod == "P3_P4" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P3_P4", true);
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Vẽ Tay", AntigravityUITheme.StyleButton, GUILayout.Height(18))) { activeShowcaseMethod = ""; inkColor = Color.red; isPlaying = false; ClearInkTrails(); UseLatestGeneratedRunIfAvailable(); LoadTrajectoryFile(); currentWaypointIndex = 0; ApplyWaypoint(0); }
                if (GUILayout.Button("Tam giác", AntigravityUITheme.StyleButton, GUILayout.Height(18))) { activeShowcaseMethod = ""; LoadTriangleTestTrajectory(); }
                sprayPaintEnabled = GUILayout.Toggle(sprayPaintEnabled, " Phun", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                GUILayout.EndHorizontal();
                GUILayout.Label("CHẠY MÔ PHỎNG P1 / P3 / P4 / VẼ TAY", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(300));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Góc 3/4", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { if (rcc) rcc.SetPresetPerspective(); }
                if (GUILayout.Button("Trên Đồ", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { if (rcc) rcc.SetPresetTopDown(); }
                if (GUILayout.Button("Trước Đồ", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { if (rcc) rcc.SetPresetFront(); }
                if (GUILayout.Button("Ngang", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { if (rcc) rcc.SetPresetSide(); }
                if (GUILayout.Button("Focus Đồ", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { if (rcc) rcc.FocusGarment(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("GÓC NHÌN CAMERA TRÊN ĐỒ", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }
            else if (interfaceTab == 1)
            {
                // TAB 1: ĐỘNG HỌC (KINEMATICS)
                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(310));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Home (0°)", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.ResetAllSlidersToZero(); }
                if (GUILayout.Button("Bích Cắm Xuống", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.SetFlangeDownTargetAndApplyIk(); }
                if (GUILayout.Button("Lấy Pose FK", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { robotManual?.CopyCurrentPoseToTarget(); }
                if (GUILayout.Button("Giải IK", AntigravityUITheme.StylePrimaryButton, GUILayout.Height(36))) { robotManual?.SolveAndApplyIk(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("THAO TÁC CƠ BẢN", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(280));
                if (robotManual != null)
                {
                    robotManual.useAdaptiveTilt = GUILayout.Toggle(robotManual.useAdaptiveTilt, " Adaptive Tilt (Tiếp cận thích ứng)", AntigravityUITheme.StyleToggle, GUILayout.Height(20));
                }
                GUILayout.Label("Thuần giải tích Pieper 8 nhánh (0 lần lặp số)", AntigravityUITheme.StyleLabelMuted);
                GUILayout.Label("THIẾT LẬP BỘ GIẢI", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(270));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button(showJointsPanel ? "Bảng Khớp [Mở]" : "Bảng Khớp", showJointsPanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showJointsPanel = !showJointsPanel;
                if (GUILayout.Button(showFkMonitorPanel ? "Giám Sát [Mở]" : "Giám Sát", showFkMonitorPanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showFkMonitorPanel = !showFkMonitorPanel;
                if (GUILayout.Button(showIkTargetPanel ? "Mục Tiêu [Mở]" : "Mục Tiêu", showIkTargetPanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showIkTargetPanel = !showIkTargetPanel;
                GUILayout.EndHorizontal();
                GUILayout.Label("BẬT / TẮT BẢNG ĐỘNG HỌC", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }
            else if (interfaceTab == 2)
            {
                // TAB 2: QUỸ ĐẠO & PHUN SƠN
                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(250));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button(isPlaying ? "TẠM DỪNG" : "CHẠY", isPlaying ? AntigravityUITheme.StyleButton : AntigravityUITheme.StylePrimaryButton, GUILayout.Height(36))) { isPlaying = !isPlaying; }
                if (GUILayout.Button("VỀ ĐẦU", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { isPlaying = false; MoveToWaypointGradually(0); }
                if (GUILayout.Button("RESET VỆT", AntigravityUITheme.StyleButton, GUILayout.Height(36))) { ClearInkTrails(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("VẬN HÀNH QUỸ ĐẠO", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(310));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("P1", activeShowcaseMethod == "P1" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P1", true);
                if (GUILayout.Button("P3", activeShowcaseMethod == "P3" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P3", true);
                if (GUILayout.Button("P4", activeShowcaseMethod == "P4" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P4", true);
                if (GUILayout.Button("P3+P4", activeShowcaseMethod == "P3_P4" ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18))) LoadShowcaseMethodTrajectory("P3_P4", true);
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Quần Vẽ Tay", AntigravityUITheme.StyleButton, GUILayout.Height(18))) { activeShowcaseMethod = ""; inkColor = Color.red; isPlaying = false; ClearInkTrails(); UseLatestGeneratedRunIfAvailable(); LoadTrajectoryFile(); currentWaypointIndex = 0; ApplyWaypoint(0); }
                if (GUILayout.Button("Test Tam Giác", AntigravityUITheme.StyleButton, GUILayout.Height(18))) { activeShowcaseMethod = ""; LoadTriangleTestTrajectory(); }
                GUILayout.EndHorizontal();
                GUILayout.Label("CHỌN QUỸ ĐẠO 6-DOF (P1 / P3 / P4)", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(390));
                GUILayout.BeginHorizontal();
                GUILayout.BeginVertical(GUILayout.Width(115));
                sprayPaintEnabled = GUILayout.Toggle(sprayPaintEnabled, " Phun sơn", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                paintDirectlyOnPointCloud = GUILayout.Toggle(paintDirectlyOnPointCloud, " Tô PLY 3D", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                GUILayout.EndVertical();
                GUILayout.BeginVertical(GUILayout.Width(100));
                showRaisedTrailLine = GUILayout.Toggle(showRaisedTrailLine, " Đường nổi", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                showSprayCone = GUILayout.Toggle(showSprayCone, " Nón phun", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                GUILayout.EndVertical();
                GUILayout.BeginVertical();
                GUILayout.Label($"Tốc độ: {playbackSpeed:F1}×", AntigravityUITheme.StyleLabelCyan);
                playbackSpeed = GUILayout.HorizontalSlider(playbackSpeed, 0.1f, 1.0f);
                GUILayout.EndVertical();
                GUILayout.EndHorizontal();
                GUILayout.Label("HIỆU ỨNG & TỐC ĐỘ", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(170));
                if (GUILayout.Button(showTrajectoryPanel ? "Bảng Quỹ Đạo [Mở]" : "Mở Bảng Quỹ Đạo", showTrajectoryPanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showTrajectoryPanel = !showTrajectoryPanel;
                GUILayout.Label("BẢNG QUỸ ĐẠO", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }
            else if (interfaceTab == 3)
            {
                // TAB 3: PIPELINE 3D / AI + CHỤP ZIVID 1-CHẠM TỰ PHUN
                EnsureZividEventHook();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(500));
                GUILayout.BeginHorizontal();
                GUI.enabled = plyLoader == null || !plyLoader.IsZividBusy;
                if (GUILayout.Button("Chụp Zivid Thật + Tự Phun", AntigravityUITheme.StylePrimaryButton, GUILayout.Height(24), GUILayout.Width(190)))
                {
                    if (plyLoader != null) plyLoader.TriggerZividCapture(false, true, zividAutoMethod, 0f);
                }
                if (GUILayout.Button("Chụp Demo + Tự Phun", AntigravityUITheme.StyleButton, GUILayout.Height(24), GUILayout.Width(160)))
                {
                    if (plyLoader != null) plyLoader.TriggerZividCapture(true, true, zividAutoMethod, 0f);
                }
                if (GUILayout.Button("Chỉ Chụp PLY", AntigravityUITheme.StyleButton, GUILayout.Height(24), GUILayout.Width(110)))
                {
                    if (plyLoader != null) plyLoader.TriggerZividCapture(false, false);
                }
                GUI.enabled = true;
                GUILayout.EndHorizontal();

                GUILayout.BeginHorizontal();
                GUILayout.Label("Phương pháp:", AntigravityUITheme.StyleSectionLabel, GUILayout.Width(82));
                string[] autoMethods = { "P3_P4", "P3", "P4", "P1" };
                string[] autoLabels = { "P3+P4", "P3", "P4", "P1" };
                for (int i = 0; i < autoMethods.Length; i++)
                {
                    bool sel = zividAutoMethod == autoMethods[i];
                    if (GUILayout.Button(autoLabels[i], sel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(18), GUILayout.Width(56)))
                    {
                        zividAutoMethod = autoMethods[i];
                    }
                }
                GUILayout.FlexibleSpace();
                GUILayout.EndHorizontal();

                string zividMsg = plyLoader != null ? plyLoader.ZividStatusText : "Chưa tìm thấy PLYDirectLoader";
                if (zividMsg.Length > 72) zividMsg = zividMsg.Substring(0, 72) + "...";
                GUILayout.Label(zividMsg, AntigravityUITheme.StyleLabelCyan, GUILayout.Height(16));
                GUILayout.Label("CHỤP ZIVID 2 M70 → AI 12 MỐC → TỰ ÁP MẪU CHUẨN → ROBOT TỰ PHUN", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(370));
                GUILayout.BeginHorizontal();
                GUILayout.Box("01 Zivid", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(64));
                GUILayout.Box("02 YOLO", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(64));
                GUILayout.Box("03 P3+P4", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(68));
                GUILayout.Box("04 IK 6D", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(66));
                GUILayout.Box("05 Phun", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(64));
                GUILayout.EndHorizontal();
                GUILayout.Label("LUỒNG TỰ ĐỘNG 1 CHẠM", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(155));
                if (GUILayout.Button(showPipelinePanel ? "Bảng Pipeline [Mở]" : "Mở Bảng Pipeline", showPipelinePanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showPipelinePanel = !showPipelinePanel;
                GUILayout.Label("BẢNG CHI TIẾT", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }
            else if (interfaceTab == 4)
            {
                // TAB 4: CHỈ TIÊU & ĐÁNH GIÁ
                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(600));
                GUILayout.BeginHorizontal();
                GUILayout.Box("E_geo\nHình học", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.Box("E_d\nKhoảng cách", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.Box("E_θ\nPháp tuyến", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.Box("E_T\nĐộ phủ", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.Box("v_TCP\nĐều tốc", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.Box("t\nThời gian", AntigravityUITheme.StyleButton, GUILayout.Height(36), GUILayout.Width(90));
                GUILayout.EndHorizontal();
                GUILayout.Label("CÁC CHỈ TIÊU KỸ THUẬT QUAN TRỌNG", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(170));
                if (GUILayout.Button(showEvaluationPanel ? "Bảng Chỉ Tiêu [Mở]" : "Mở Bảng Chỉ Tiêu", showEvaluationPanel ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(36))) showEvaluationPanel = !showEvaluationPanel;
                GUILayout.Label("BẢNG ĐÁNH GIÁ", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }
            else
            {
                // TAB 5: XEM / VIEW (TRỌNG TÂM: BẬT / TẮT PANEL + 5 PHƯƠNG PHÁP VÁ LỖ POINT CLOUD)
                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(410));
                GUILayout.BeginHorizontal();
                showJointsPanel = GUILayout.Toggle(showJointsPanel, " Bảng Khớp", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                showFkMonitorPanel = GUILayout.Toggle(showFkMonitorPanel, " Giám Sát FK", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                showIkTargetPanel = GUILayout.Toggle(showIkTargetPanel, " Mục Tiêu IK", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                showTrajectoryPanel = GUILayout.Toggle(showTrajectoryPanel, " Quỹ Đạo & Sơn", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                showPipelinePanel = GUILayout.Toggle(showPipelinePanel, " Pipeline AI", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                showEvaluationPanel = GUILayout.Toggle(showEvaluationPanel, " Chỉ Tiêu", AntigravityUITheme.StyleToggle, GUILayout.Height(18));
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Hiện Tất Cả", AntigravityUITheme.StylePrimaryButton, GUILayout.Height(22)))
                {
                    showJointsPanel = showFkMonitorPanel = showIkTargetPanel = showTrajectoryPanel = showPipelinePanel = showEvaluationPanel = true;
                }
                if (GUILayout.Button("Tắt Hết (Toàn 3D)", AntigravityUITheme.StyleButton, GUILayout.Height(22)))
                {
                    showJointsPanel = showFkMonitorPanel = showIkTargetPanel = showTrajectoryPanel = showPipelinePanel = showEvaluationPanel = false;
                }
                GUILayout.EndHorizontal();
                GUILayout.Label("BẬT / TẮT BẢNG (PANELS)", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(220));
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("3/4", AntigravityUITheme.StyleButton, GUILayout.Height(24))) { if (rcc) rcc.SetPresetPerspective(); }
                if (GUILayout.Button("Trên", AntigravityUITheme.StyleButton, GUILayout.Height(24))) { if (rcc) rcc.SetPresetTopDown(); }
                if (GUILayout.Button("Ngang", AntigravityUITheme.StyleButton, GUILayout.Height(24))) { if (rcc) rcc.SetPresetSide(); }
                if (GUILayout.Button("Trước", AntigravityUITheme.StyleButton, GUILayout.Height(24))) { if (rcc) rcc.SetPresetFront(); }
                GUILayout.EndHorizontal();
                if (GUILayout.Button("Reset Focus vào Robot", AntigravityUITheme.StyleButton, GUILayout.Height(22))) { if (rcc) rcc.ResetFocus(); }
                GUILayout.Label("GÓC NHÌN CAMERA", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();

                if (plyLoader == null) plyLoader = FindAnyObjectByType<PLYDirectLoader>();
                if (plyLoader != null)
                {
                    var activeFill = plyLoader.fillOccludedHoles
                        ? plyLoader.holeFillingMethod
                        : PLYDirectLoader.HoleFillingMethod.Raw_NoFill;

                    GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(370));
                    GUILayout.BeginHorizontal();
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.Raw_NoFill, "0. Gốc (Raw)");
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.KNN_IDW, "1. KNN / IDW");
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.ColorGuidedLinear, "2. Color-Guided");
                    GUILayout.EndHorizontal();
                    GUILayout.BeginHorizontal();
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.LaplacianHarmonic, "3. Laplacian");
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.MLS_LocalPlane, "4. MLS Plane");
                    DrawHoleFillButton(plyLoader, activeFill, PLYDirectLoader.HoleFillingMethod.ThinPlateBiharmonic, "5. Thin-Plate");
                    GUILayout.EndHorizontal();
                    GUILayout.Label(
                        $"5 PP VÁ LỖ: Bù {plyLoader.LastReconstructedHolePoints:N0} điểm ({plyLoader.LastHoleFillElapsedMs:F1} ms)",
                        AntigravityUITheme.StyleSectionLabel);
                    GUILayout.EndVertical();
                }

                GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle(), GUILayout.Width(220));
                GUILayout.BeginHorizontal();
                sprayPaintEnabled = GUILayout.Toggle(sprayPaintEnabled, " Phun Đỏ", AntigravityUITheme.StyleToggle, GUILayout.Height(22));
                showGizmos = GUILayout.Toggle(showGizmos, " Gizmo", AntigravityUITheme.StyleToggle, GUILayout.Height(22));
                GUILayout.EndHorizontal();
                if (plyLoader != null)
                {
                    GUILayout.BeginHorizontal();
                    if (GUILayout.Button("Hạt Point Cloud", !plyLoader.renderAsContinuousMesh ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(24)))
                        plyLoader.SetContinuousMeshMode(false);
                    if (GUILayout.Button("Mặt Mesh 3D", plyLoader.renderAsContinuousMesh ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton, GUILayout.Height(24)))
                        plyLoader.SetContinuousMeshMode(true);
                    GUILayout.EndHorizontal();
                }
                GUILayout.Label("HIỂN THỊ POINT CLOUD / MESH", AntigravityUITheme.StyleSectionLabel);
                GUILayout.EndVertical();
            }

            GUILayout.FlexibleSpace();
            GUILayout.EndHorizontal();
            GUILayout.EndArea();
        }

        // 3. DOCK CHỨA CÁC BẢNG PANEL ĐƯỢC BẬT (INSPECTOR DOCK BÊN PHẢI)
        bool anyPanelOpen = showJointsPanel || showFkMonitorPanel || showIkTargetPanel ||
                            showTrajectoryPanel || showPipelinePanel || showEvaluationPanel;

        if (anyPanelOpen)
        {
            float dockW = 470f;
            float dockH = Screen.height - totalRibbonH - 16f;
            Rect dockRect = new Rect(screenW - dockW - 12f, totalRibbonH + 8f, dockW, dockH);

            GUI.DrawTexture(dockRect, AntigravityUITheme.TexBgDock);
            GUI.DrawTexture(new Rect(dockRect.x, dockRect.y, 1, dockRect.height), AntigravityUITheme.TexBorder);
            GUI.DrawTexture(new Rect(dockRect.x, dockRect.y, dockRect.width, 1), AntigravityUITheme.TexBorder);
            GUI.DrawTexture(new Rect(dockRect.x, dockRect.y + dockRect.height - 1, dockRect.width, 1), AntigravityUITheme.TexBorder);

            GUILayout.BeginArea(new Rect(dockRect.x + 8f, dockRect.y + 6f, dockW - 16f, dockH - 12f));

            dockScrollPosition = GUILayout.BeginScrollView(dockScrollPosition, GUILayout.Width(dockW - 16f), GUILayout.Height(dockH - 12f));
            float cardWidth = dockW - 36f;

            // Card 1: Bảng Khớp q1-q6
            if (showJointsPanel && robotManual != null)
            {
                robotManual.DrawJointsControlCard(cardWidth, () => showJointsPanel = false);
                GUILayout.Space(6f);
            }

            // Card 2: Bảng Giám Sát FK TCP
            if (showFkMonitorPanel && robotManual != null)
            {
                robotManual.DrawFkMonitorCard(cardWidth, () => showFkMonitorPanel = false);
                GUILayout.Space(6f);
            }

            // Card 3: Bảng Mục Tiêu IK & 8 Nghiệm
            if (showIkTargetPanel && robotManual != null)
            {
                robotManual.DrawIkTargetCard(cardWidth, () => showIkTargetPanel = false);
                GUILayout.Space(6f);
            }

            // Card 4: Bảng Quỹ Đạo & Phun Sơn
            if (showTrajectoryPanel)
            {
                DrawTrajectoryCard(cardWidth, () => showTrajectoryPanel = false);
                GUILayout.Space(6f);
            }

            // Card 5: Bảng Pipeline 3D / AI
            if (showPipelinePanel)
            {
                DrawPipelineCard(cardWidth, () => showPipelinePanel = false);
                GUILayout.Space(6f);
            }

            // Card 6: Bảng Chỉ Tiêu Đánh Giá
            if (showEvaluationPanel)
            {
                DrawEvaluationCard(cardWidth, () => showEvaluationPanel = false);
                GUILayout.Space(6f);
            }

            GUILayout.EndScrollView();
            GUILayout.EndArea();
        }
    }

    private void DrawTrajectoryCard(float width, Action onClose = null)
    {
        GUILayout.BeginVertical(AntigravityUITheme.CardBoxStyle(), GUILayout.Width(width));
        GUILayout.BeginHorizontal();
        GUILayout.Label("ĐIỀU KHIỂN QUỸ ĐẠO & PHUN SƠN", AntigravityUITheme.StyleCardHeader);
        GUILayout.FlexibleSpace();
        if (onClose != null && GUILayout.Button("X", AntigravityUITheme.StyleCloseButton, GUILayout.Width(22), GUILayout.Height(18)))
        {
            onClose();
        }
        GUILayout.EndHorizontal();

        int waypoint = waypoints.Count > 0 ? Mathf.Clamp(currentWaypointIndex, 0, waypoints.Count - 1) : 0;
        float distance = waypoints.Count > 0 ? waypoints[waypoint].distance_mm : 0f;
        GUILayout.Label($"Waypoint: {waypoint} / {Mathf.Max(0, waypoints.Count - 1)}    Quãng đường: {distance:F1} mm", AntigravityUITheme.StyleLabelCyan);
        GUILayout.Label($"Mẫu PLY + quỹ đạo đồng bộ: {activeSampleId}", AntigravityUITheme.StyleLabelCyan);
        if (waypoints.Count > 0)
        {
            WaypointData current = waypoints[waypoint];
            GUILayout.Label($"Đoạn: {current.segmentId + 1}    Trạng thái: {(current.sprayOn ? "PHUN BẬT" : "CHUYỂN TIẾP - PHUN TẮT")}",
                current.sprayOn ? AntigravityUITheme.StyleLabelYellow : AntigravityUITheme.StyleLabelMuted);

            Vector3 gunDirWorld = GetSprayGunDirectionWorld();
            float tiltVsFloorDeg = Vector3.Angle(gunDirWorld, Vector3.down);
            bool isTilted3D = tiltVsFloorDeg > 0.6f;
            GUILayout.Label(
                isTilted3D
                    ? $"Hướng súng: 6-DOF BÁM MẶT VẢI 3D (Nghiêng {tiltVsFloorDeg:F1}°)"
                    : $"Hướng súng: 2.5D VUÔNG GÓC MẶT SÀN ({tiltVsFloorDeg:F1}°)",
                isTilted3D ? AntigravityUITheme.StyleLabelYellow : AntigravityUITheme.StyleLabelCyan);
        }
        int newIdx = Mathf.RoundToInt(GUILayout.HorizontalSlider(waypoint, 0, Mathf.Max(0, waypoints.Count - 1)));
        if (newIdx != currentWaypointIndex)
        {
            isPlaying = false;
            ApplyWaypoint(newIdx);
        }

        GUILayout.Space(6);
        GUILayout.Label("TỐC ĐỘ VÀ CHUYỂN ĐỘNG", AntigravityUITheme.StyleSectionLabel);
        GUILayout.BeginHorizontal();
        GUILayout.Label($"Tốc độ tổng: {playbackSpeed:F1}×", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(130));
        playbackSpeed = GUILayout.HorizontalSlider(playbackSpeed, 0.1f, 1.0f);
        GUILayout.EndHorizontal();
        GUILayout.Label($"Trần chung: {Mathf.Clamp(maxJointSpeedDegPerSecond, 1f, 223f):F0}°/s", AntigravityUITheme.StyleLabelMuted);
        DrawAccelerationInput();

        showJointSpeedControls = GUILayout.Toggle(showJointSpeedControls, " Chỉnh tốc độ riêng từng khớp", AntigravityUITheme.StyleToggle);
        if (showJointSpeedControls)
            DrawJointSpeedInputs();

        GUILayout.Space(6);
        DrawCurrentWaypointStatus();

        GUILayout.Space(6);
        sprayPaintEnabled = GUILayout.Toggle(sprayPaintEnabled,
            sprayPaintEnabled ? " PHUN SƠN ĐỎ: BẬT" : " PHUN SƠN ĐỎ: TẮT", AntigravityUITheme.StyleToggle);

        GUILayout.EndVertical();
    }

    private void DrawPipelineCard(float width, Action onClose = null)
    {
        GUILayout.BeginVertical(AntigravityUITheme.CardBoxStyle(), GUILayout.Width(width));
        GUILayout.BeginHorizontal();
        GUILayout.Label("PIPELINE 3D / AI (THEO BÁO CÁO)", AntigravityUITheme.StyleCardHeader);
        GUILayout.FlexibleSpace();
        if (onClose != null && GUILayout.Button("X", AntigravityUITheme.StyleCloseButton, GUILayout.Width(22), GUILayout.Height(18)))
        {
            onClose();
        }
        GUILayout.EndHorizontal();

        DrawBlankPipelineSection("01  THU NHẬN DỮ LIỆU", "Ảnh RGB  |  Point cloud XYZ  |  Zivid .ZDF / .PLY", 52);
        DrawBlankPipelineSection("02  PHÂN VÙNG VÀ MỐC AI", "Mask quần  |  vùng phun  |  mốc hình học", 52);
        DrawBlankPipelineSection("03  BỀ MẶT 2.5D / 3D", "Lọc điểm  |  mặt bàn/khuôn  |  pháp tuyến", 52);
        DrawBlankPipelineSection("04  THAM SỐ SÚNG", "Khoảng cách d  |  vệt w, σ  |  lưu lượng Q  |  tốc độ v  |  θmax", 48);
        DrawBlankPipelineSection("05  SINH QUỸ ĐẠO", "P1 Zigzag  |  P3 theo mốc  |  P4 đăng ký ICP / CPD / TPS", 56);
        DrawBlankPipelineSection("06  KIỂM TRA VÀ XUẤT LỆNH", "Trong vùng  |  tầm với / IK  |  kỳ dị  |  va chạm  |  ROS 2", 52);

        GUILayout.EndVertical();
    }

    private void ReloadBenchmarkReport()
    {
        benchmarkLoadAttempted = true;
        if (BenchmarkReportLoader.TryLoad(out loadedBenchmark, out benchmarkLoadError))
        {
            selectedBenchmarkMethodIndex = 0;
            if (loadedBenchmark.methods != null)
            {
                for (int i = 0; i < loadedBenchmark.methods.Length; i++)
                {
                    if (loadedBenchmark.methods[i].method_key == loadedBenchmark.winner_method)
                    {
                        selectedBenchmarkMethodIndex = i;
                        break;
                    }
                }
            }
        }
    }

    private BenchmarkMethodMetrics FindMethodMetrics(string methodKey)
    {
        if (loadedBenchmark == null || loadedBenchmark.methods == null) return null;
        for (int i = 0; i < loadedBenchmark.methods.Length; i++)
        {
            if (loadedBenchmark.methods[i].method_key == methodKey)
                return loadedBenchmark.methods[i];
        }
        return null;
    }

    private void DrawEvaluationCard(float width, Action onClose = null)
    {
        if (!benchmarkLoadAttempted) ReloadBenchmarkReport();

        GUILayout.BeginVertical(AntigravityUITheme.CardBoxStyle(), GUILayout.Width(width));
        GUILayout.BeginHorizontal();
        GUILayout.Label("KẾT QUẢ ĐÁNH GIÁ & MA TRẬN QUYẾT ĐỊNH", AntigravityUITheme.StyleCardHeader);
        GUILayout.FlexibleSpace();
        if (GUILayout.Button("Nạp lại", AntigravityUITheme.StyleButton, GUILayout.Width(58), GUILayout.Height(18)))
            ReloadBenchmarkReport();
        if (onClose != null && GUILayout.Button("X", AntigravityUITheme.StyleCloseButton, GUILayout.Width(22), GUILayout.Height(18)))
        {
            onClose();
        }
        GUILayout.EndHorizontal();

        if (loadedBenchmark == null || loadedBenchmark.methods == null || loadedBenchmark.methods.Length == 0)
        {
            GUILayout.Label(
                string.IsNullOrEmpty(benchmarkLoadError)
                    ? "Chưa có benchmark_summary.json. Chạy run_benchmark_p1_p3_p4.py để xuất số liệu thật."
                    : $"Lỗi nạp báo cáo: {benchmarkLoadError}",
                AntigravityUITheme.StyleLabelMuted);
            GUILayout.EndVertical();
            return;
        }

        GUILayout.Label(
            $"Tập {loadedBenchmark.dataset_split} ({loadedBenchmark.sample_count} mẫu) | d={loadedBenchmark.standoff_mm:F0}mm | θmax={loadedBenchmark.max_tilt_deg:F0}° | σ={loadedBenchmark.sigma_mm:F1}mm",
            AntigravityUITheme.StyleLabelCyan);
        GUILayout.Label(
            $"Đề xuất điểm cao nhất: {loadedBenchmark.winner_display_name} | Sai số mốc YOLO: {loadedBenchmark.mean_yolo_landmark_error_3d_mm:F1} mm",
            AntigravityUITheme.StyleLabelGreen);

        // Thanh chọn phương pháp để xem chi tiết từng chỉ tiêu
        GUILayout.BeginHorizontal();
        for (int i = 0; i < loadedBenchmark.methods.Length; i++)
        {
            var m = loadedBenchmark.methods[i];
            if (GUILayout.Button(
                m.method_key,
                i == selectedBenchmarkMethodIndex ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton,
                GUILayout.Height(22)))
            {
                selectedBenchmarkMethodIndex = i;
            }
        }
        GUILayout.EndHorizontal();

        selectedBenchmarkMethodIndex = Mathf.Clamp(selectedBenchmarkMethodIndex, 0, loadedBenchmark.methods.Length - 1);
        var active = loadedBenchmark.methods[selectedBenchmarkMethodIndex];

        DrawMetricValueRow("E_geo", "Sai số hình học",
            $"{active.e_geo_mean_mm:F2}±{active.e_geo_std_mm:F1} | P95:{active.e_geo_p95_mm:F1} | H:{active.e_geo_hausdorff_mm:F1} mm");
        DrawMetricValueRow("E_d / E_θ", "Khoảng cách & Góc súng",
            $"E_d={active.e_d_mean_mm:F3} mm  |  E_θ={active.e_theta_mean_deg:F2}°");
        DrawMetricValueRow("E_T / C / O", "Phun Gauss (Mật độ/Phủ/Tràn)",
            $"E_T={active.e_t_rms_percent:F1}%  |  C={active.coverage_percent:F1}%  |  O={active.overspray_percent:F1}%");
        DrawMetricValueRow("F / An toàn", "IK + Bàn + Kỳ dị (Khâu 7)",
            $"F={active.feasible_percent:F0}% | Hở bàn={active.min_table_clearance_mm:F1}mm | σmin={active.min_jacobian_sigma:F3}");
        DrawMetricValueRow("V_cv / t", "Độ đều tốc độ & Thời gian",
            $"V_cv={active.v_cv_percent:F1}% | Sinh={active.t_gen_s:F2}s | Chu kỳ={active.t_cycle_s:F1}s");
        DrawMetricValueRow("Điểm", $"Ma trận 100đ ({active.display_name})",
            $"{active.decision_score_100:F2} / 100   |   R_drop={active.r_drop_mm:F2} mm");

        GUILayout.Space(6);
        GUILayout.Label("SO SÁNH P1 vs P3 vs P4 vs P3+P4 (SỐ ĐO THẬT)", AntigravityUITheme.StyleSectionLabel);
        GUILayout.BeginHorizontal();
        GUILayout.Label("Chỉ tiêu", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(96));
        GUILayout.Label("P1", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(76));
        GUILayout.Label("P3", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(76));
        GUILayout.Label("P4", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(76));
        GUILayout.Label("P3+P4", AntigravityUITheme.StyleLabelMuted, GUILayout.Width(76));
        GUILayout.EndHorizontal();

        var mP1 = FindMethodMetrics("P1");
        var mP3 = FindMethodMetrics("P3");
        var mP4 = FindMethodMetrics("P4");
        var mHyb = FindMethodMetrics("P3_P4");

        DrawValueComparisonRow("E_geo (mm)", mP1, mP3, mP4, mHyb, m => $"{m.e_geo_mean_mm:F1}");
        DrawValueComparisonRow("P95 (mm)", mP1, mP3, mP4, mHyb, m => $"{m.e_geo_p95_mm:F1}");
        DrawValueComparisonRow("E_θ (°)", mP1, mP3, mP4, mHyb, m => $"{m.e_theta_mean_deg:F1}");
        DrawValueComparisonRow("E_T (%)", mP1, mP3, mP4, mHyb, m => $"{m.e_t_rms_percent:F1}");
        DrawValueComparisonRow("Phủ C (%)", mP1, mP3, mP4, mHyb, m => $"{m.coverage_percent:F1}");
        DrawValueComparisonRow("Tràn O (%)", mP1, mP3, mP4, mHyb, m => $"{m.overspray_percent:F1}");
        DrawValueComparisonRow("Khả thi (%)", mP1, mP3, mP4, mHyb, m => $"{m.feasible_percent:F0}");
        DrawValueComparisonRow("Tạo (s)", mP1, mP3, mP4, mHyb, m => $"{m.t_gen_s:F2}");
        DrawValueComparisonRow("Điểm /100", mP1, mP3, mP4, mHyb, m => $"{m.decision_score_100:F1}");

        GUILayout.EndVertical();
    }

    private void DrawMetricValueRow(string code, string title, string valueText)
    {
        GUILayout.BeginVertical(AntigravityUITheme.InnerBoxStyle());
        GUILayout.BeginHorizontal();
        GUILayout.Label(code, AntigravityUITheme.StyleLabelCyan, GUILayout.Width(78));
        GUILayout.Label(title, AntigravityUITheme.StyleLabelMuted, GUILayout.ExpandWidth(true));
        GUILayout.EndHorizontal();
        GUILayout.Label(valueText, GUI.skin.label);
        GUILayout.EndVertical();
    }

    private void DrawValueComparisonRow(
        string label,
        BenchmarkMethodMetrics p1,
        BenchmarkMethodMetrics p3,
        BenchmarkMethodMetrics p4,
        BenchmarkMethodMetrics hyb,
        Func<BenchmarkMethodMetrics, string> formatter)
    {
        GUILayout.BeginHorizontal();
        GUILayout.Label(label, AntigravityUITheme.StyleLabelMuted, GUILayout.Width(96));
        GUILayout.Label(p1 != null ? formatter(p1) : "-", GUI.skin.label, GUILayout.Width(76));
        GUILayout.Label(p3 != null ? formatter(p3) : "-", GUI.skin.label, GUILayout.Width(76));
        GUILayout.Label(p4 != null ? formatter(p4) : "-", GUI.skin.label, GUILayout.Width(76));
        GUILayout.Label(hyb != null ? formatter(hyb) : "-", AntigravityUITheme.StyleLabelGreen, GUILayout.Width(76));
        GUILayout.EndHorizontal();
    }

    private void DrawAccelerationInput()
    {
        GUILayout.BeginHorizontal();
        GUILayout.Label("Gia tốc giới hạn:", GUILayout.Width(130));
        const string controlName = "JointAccelerationInput";
        GUI.SetNextControlName(controlName);
        if (GUI.GetNameOfFocusedControl() != controlName)
            accelerationInputText = maxJointAccelerationDegPerSecond2.ToString("F1", CultureInfo.InvariantCulture);
        accelerationInputText = GUILayout.TextField(accelerationInputText, GUILayout.Width(70));
        if (float.TryParse(accelerationInputText, NumberStyles.Float, CultureInfo.InvariantCulture,
            out float enteredAcceleration))
            maxJointAccelerationDegPerSecond2 = Mathf.Clamp(enteredAcceleration, 1f, 1000f);
        GUILayout.Label("°/s²");
        GUILayout.EndHorizontal();
    }

    private void DrawJointSpeedInputs()
    {
        EnsureJointSpeedSettings();
        for (int joint = 0; joint < jointSpeedDegPerSecond.Length; joint++)
        {
            float jointLimit = Mathf.Min(Mathf.Clamp(maxJointSpeedDegPerSecond, 1f, 223f),
                GetHardwareJointSpeedLimit(joint));
            GUILayout.BeginHorizontal();
            GUILayout.Label($"J{joint + 1}", GUILayout.Width(34));
            float previousSpeed = jointSpeedDegPerSecond[joint];
            float sliderSpeed = GUILayout.HorizontalSlider(previousSpeed, 1f, jointLimit);
            if (!Mathf.Approximately(sliderSpeed, previousSpeed))
            {
                jointSpeedDegPerSecond[joint] = sliderSpeed;
                jointSpeedInputTexts[joint] = sliderSpeed.ToString("F1", CultureInfo.InvariantCulture);
                GUI.FocusControl(null);
            }

            string controlName = $"Joint{joint + 1}SpeedInput";
            GUI.SetNextControlName(controlName);
            if (GUI.GetNameOfFocusedControl() != controlName)
                jointSpeedInputTexts[joint] = jointSpeedDegPerSecond[joint].ToString("F1", CultureInfo.InvariantCulture);
            jointSpeedInputTexts[joint] = GUILayout.TextField(jointSpeedInputTexts[joint], GUILayout.Width(66));
            if (float.TryParse(jointSpeedInputTexts[joint], NumberStyles.Float, CultureInfo.InvariantCulture,
                out float enteredSpeed))
                jointSpeedDegPerSecond[joint] = Mathf.Clamp(enteredSpeed, 1f, jointLimit);
            GUILayout.Label("°/s", GUILayout.Width(32));
            GUILayout.EndHorizontal();
        }
    }

    private void DrawCurrentWaypointStatus()
    {
        GUILayout.Label("TRẠNG THÁI WAYPOINT & CẤU HÌNH NGHIỆM", GUI.skin.box);
        if (waypoints.Count == 0)
        {
            GUILayout.Label("Chưa nạp quỹ đạo mô phỏng.");
            return;
        }

        int wpIdx = Mathf.Clamp(currentWaypointIndex, 0, waypoints.Count - 1);
        WaypointData wp = waypoints[wpIdx];
        GUIStyle statusStyle = new GUIStyle(GUI.skin.label)
        {
            fontStyle = FontStyle.Bold,
            normal = { textColor = wp.isSolved ? Color.green : Color.red }
        };
        GUILayout.Label(wp.isSolved ? $"IK: CÓ NGHIỆM (Waypoint #{wpIdx})" : "IK: KHÔNG CÓ NGHIỆM", statusStyle);
        GUILayout.Label($"TCP mục tiêu (mm): X {wp.targetPosGlobal_mm.x:F1}   Y {wp.targetPosGlobal_mm.y:F1}   Z {wp.targetPosGlobal_mm.z:F1}", AntigravityUITheme.StyleLabelMuted);
        GUILayout.Label($"Góc TCP RPY (°): Roll {wp.roll_deg:F1}°   Pitch {wp.pitch_deg:F1}°   Yaw {wp.yaw_deg:F1}°", AntigravityUITheme.StyleLabelMuted);
        GUILayout.Label($"Góc khớp hiện tại (°): {wp.jointAngles_deg[0]:F1}°, {wp.jointAngles_deg[1]:F1}°, {wp.jointAngles_deg[2]:F1}°, {wp.jointAngles_deg[3]:F1}°, {wp.jointAngles_deg[4]:F1}°, {wp.jointAngles_deg[5]:F1}°", AntigravityUITheme.StyleLabelCyan);

        // Giải tích toàn bộ 8 cấu hình nghiệm cho waypoint hiện tại
        Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
        float[] seedAngles = wpIdx > 0 ? waypoints[wpIdx - 1].jointAngles_rad : null;
        List<DobotCR10AKinematics.IKSolution> sols = DobotCR10AKinematics.SolveTcpPose(
            wp.targetPosGlobal_mm,
            rot,
            seedAngles,
            toolLength,
            useAdaptiveTilt: true
        );

        if (sols != null && sols.Count > 0)
        {
            GUILayout.Space(4);
            GUILayout.Label($"Chọn lại cấu hình tay máy ({sols.Count} cấu hình giải tích):", AntigravityUITheme.StyleSectionLabel);

            waypointSolsScroll = GUILayout.BeginScrollView(waypointSolsScroll, GUILayout.Height(Mathf.Min(140f, sols.Count * 26f + 4f)));
            for (int i = 0; i < sols.Count; i++)
            {
                DobotCR10AKinematics.IKSolution s = sols[i];
                bool isCurrentChoice = IsMatchingConfiguration(wp.jointAngles_rad, s.jointsRad);
                string pref = isCurrentChoice ? "[ĐANG CHỌN] " : $"#{i + 1} ";
                string label = $"{pref}{s.branchName} (Sai số: {s.positionErrorMm:F4}mm)";

                GUIStyle btnStyle = isCurrentChoice ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton;
                if (GUILayout.Button(label, btnStyle, GUILayout.Height(22)))
                {
                    ApplyConfigurationToWaypoint(wpIdx, s, i);
                }
            }
            GUILayout.EndScrollView();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Lan truyền cấu hình cho các điểm sau", AntigravityUITheme.StyleButton, GUILayout.Height(22)))
            {
                PropagateCurrentConfigurationForward(wpIdx);
            }
            if (GUILayout.Button("Khôi phục mặc định Q*", AntigravityUITheme.StyleButton, GUILayout.Height(22)))
            {
                ResetWaypointToDefault(wpIdx);
            }
            GUILayout.EndHorizontal();
        }
        else
        {
            GUILayout.Label("Không có nghiệm khả thi cho điểm này.", AntigravityUITheme.StyleLabelRed);
        }
    }

    private bool IsMatchingConfiguration(float[] a, double[] b)
    {
        if (a == null || b == null || a.Length < 6 || b.Length < 6) return false;
        for (int i = 0; i < 6; i++)
        {
            float diff = Mathf.DeltaAngle(a[i] * Mathf.Rad2Deg, (float)b[i] * Mathf.Rad2Deg);
            if (Mathf.Abs(diff) > 2.0f) return false;
        }
        return true;
    }

    public void ApplyConfigurationToWaypoint(int wpIndex, DobotCR10AKinematics.IKSolution sol, int solIndex)
    {
        if (wpIndex < 0 || wpIndex >= waypoints.Count || sol == null) return;
        WaypointData wp = waypoints[wpIndex];
        for (int j = 0; j < 6; j++)
        {
            wp.jointAngles_rad[j] = (float)sol.jointsRad[j];
            wp.jointAngles_deg[j] = (float)sol.jointsDeg[j];
        }
        wp.posError_mm = (float)sol.positionErrorMm;
        wp.isSolved = true;
        wp.selectedSolutionIndex = solIndex;
        wp.selectedBranchName = sol.branchName;

        customWaypointConfigurations[wpIndex] = solIndex;
        SaveAllSettings();

        ApplyWaypoint(wpIndex);
    }

    public void PropagateCurrentConfigurationForward(int startIdx)
    {
        if (startIdx < 0 || startIdx >= waypoints.Count) return;
        float[] seed = waypoints[startIdx].jointAngles_rad;

        for (int i = startIdx + 1; i < waypoints.Count; i++)
        {
            WaypointData wp = waypoints[i];
            Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
            var sols = DobotCR10AKinematics.SolveTcpPose(wp.targetPosGlobal_mm, rot, seed, toolLength, useAdaptiveTilt: true);
            if (sols != null && sols.Count > 0)
            {
                var best = sols[0]; // Nearest to seed
                for (int j = 0; j < 6; j++)
                {
                    wp.jointAngles_rad[j] = (float)best.jointsRad[j];
                    wp.jointAngles_deg[j] = (float)best.jointsDeg[j];
                }
                wp.isSolved = true;
                wp.posError_mm = (float)best.positionErrorMm;
                seed = wp.jointAngles_rad;

                customWaypointConfigurations[i] = 0;
            }
        }
        SaveAllSettings();
    }

    public void ResetWaypointToDefault(int wpIndex)
    {
        if (wpIndex < 0 || wpIndex >= waypoints.Count) return;
        customWaypointConfigurations.Remove(wpIndex);
        SaveAllSettings();

        WaypointData wp = waypoints[wpIndex];
        Quaternion rot = DobotCR10AKinematics.RpyToUnityRotation(wp.roll_deg, wp.pitch_deg, wp.yaw_deg);
        float[] seed = wpIndex > 0 ? waypoints[wpIndex - 1].jointAngles_rad : null;
        var sols = DobotCR10AKinematics.SolveTcpPose(wp.targetPosGlobal_mm, rot, seed, toolLength, useAdaptiveTilt: true);
        if (sols != null && sols.Count > 0)
        {
            var best = sols[0];
            for (int j = 0; j < 6; j++)
            {
                wp.jointAngles_rad[j] = (float)best.jointsRad[j];
                wp.jointAngles_deg[j] = (float)best.jointsDeg[j];
            }
            wp.isSolved = true;
            wp.posError_mm = (float)best.positionErrorMm;
            ApplyWaypoint(wpIndex);
        }
    }

    private void DrawPipelinePanel()
    {
        GUILayout.Label("PIPELINE ĐỀ XUẤT TRONG BÁO CÁO", GUI.skin.box);
        DrawBlankPipelineSection("01  THU NHẬN DỮ LIỆU", "Ảnh RGB  |  Point cloud XYZ  |  Zivid .ZDF / .PLY", 72);
        DrawBlankPipelineSection("02  PHÂN VÙNG VÀ MỐC AI", "Mask quần  |  vùng phun  |  mốc hình học", 72);
        DrawBlankPipelineSection("03  BỀ MẶT 2.5D / 3D", "Lọc điểm  |  mặt bàn/khuôn  |  pháp tuyến", 72);
        DrawBlankPipelineSection("04  THAM SỐ SÚNG", "Khoảng cách d  |  vệt w, σ  |  lưu lượng Q  |  tốc độ v  |  θmax  |  biên e", 64);
        DrawBlankPipelineSection("05  SINH QUỸ ĐẠO", "P1 Zigzag  |  P3 theo mốc  |  P4 đăng ký ICP / CPD / TPS", 82);
        DrawBlankPipelineSection("06  KIỂM TRA VÀ XUẤT LỆNH", "Trong vùng  |  tầm với / IK  |  kỳ dị  |  va chạm  |  tốc độ TCP  |  ROS 2 / Gazebo", 72);
    }

    private void DrawBlankPipelineSection(string title, string fieldLabels, float height)
    {
        GUILayout.BeginVertical(GUI.skin.box);
        GUILayout.Label(title);
        GUILayout.Label(fieldLabels, GUI.skin.label);
        GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(height));
        GUILayout.EndVertical();
    }

    private void DrawEvaluationPanel()
    {
        GUILayout.Label("KẾT QUẢ ĐÁNH GIÁ", GUI.skin.box);
        DrawBlankMetricRow("E_geo", "Sai số hình học", "mm · TB / P95 / Hausdorff");
        DrawBlankMetricRow("E_d", "Sai số khoảng cách súng", "mm");
        DrawBlankMetricRow("E_θ", "Sai số góc so với pháp tuyến", "°");
        DrawBlankMetricRow("E_T", "Sai lệch mật độ phun", "% RMS");
        DrawBlankMetricRow("R_drop", "Độ phủ / lượng sơn tràn", "%");
        DrawBlankMetricRow("v_TCP", "Độ đều tốc độ TCP", "% dao động");
        DrawBlankMetricRow("t", "Thời gian xử lý / chu kỳ", "s");

        GUILayout.Space(8);
        GUILayout.Label("SO SÁNH PHƯƠNG PHÁP TRÊN CÙNG DỮ LIỆU", GUI.skin.box);
        GUILayout.BeginHorizontal();
        GUILayout.Label("Chỉ tiêu", GUILayout.Width(120));
        GUILayout.Label("P1 Zigzag", GUILayout.Width(82));
        GUILayout.Label("P3 Mốc", GUILayout.Width(72));
        GUILayout.Label("P4 ICP/CPD", GUILayout.Width(88));
        GUILayout.EndHorizontal();
        DrawBlankComparisonRow("E_geo");
        DrawBlankComparisonRow("E_d");
        DrawBlankComparisonRow("E_θ");
        DrawBlankComparisonRow("E_T");
        DrawBlankComparisonRow("R_drop");
        DrawBlankComparisonRow("v_TCP");
        DrawBlankComparisonRow("Tạo (s)");
        DrawBlankComparisonRow("Khả thi (%)");
    }

    private void DrawBlankMetricRow(string code, string title, string unit)
    {
        GUILayout.BeginVertical(GUI.skin.box);
        GUILayout.BeginHorizontal();
        GUILayout.Label(code, GUILayout.Width(58));
        GUILayout.Label(title, GUILayout.ExpandWidth(true));
        GUILayout.Label(unit, GUILayout.Width(130));
        GUILayout.EndHorizontal();
        GUILayout.Box(GUIContent.none, GUILayout.ExpandWidth(true), GUILayout.Height(24));
        GUILayout.EndVertical();
    }

    private void DrawBlankComparisonRow(string metric)
    {
        GUILayout.BeginHorizontal();
        GUILayout.Label(metric, GUILayout.Width(120));
        GUILayout.Box(GUIContent.none, GUILayout.Width(82), GUILayout.Height(22));
        GUILayout.Box(GUIContent.none, GUILayout.Width(72), GUILayout.Height(22));
        GUILayout.Box(GUIContent.none, GUILayout.Width(88), GUILayout.Height(22));
        GUILayout.EndHorizontal();
    }

    private void OnDrawGizmos()
    {
        if (!showGizmos) return;
        if (waypoints.Count == 0 || currentWaypointIndex >= waypoints.Count) return;

        WaypointData wp = waypoints[currentWaypointIndex];

        Gizmos.color = wp.sprayOn ? Color.yellow : new Color(1f, 0.45f, 0.05f);
        Gizmos.DrawWireSphere(wp.targetPosWorld_m, 0.008f);
        if (tcpTransform != null)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawSphere(tcpTransform.position, 0.006f);
        }
    }

    private static Transform FindDescendant(Transform parent, string childName)
    {
        if (parent == null) return null;
        for (int i = 0; i < parent.childCount; i++)
        {
            Transform child = parent.GetChild(i);
            if (child.name == childName) return child;
            Transform nested = FindDescendant(child, childName);
            if (nested != null) return nested;
        }
        return null;
    }

    private GUIStyle CardTitleStyle()
    {
        return new GUIStyle(GUI.skin.label)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            normal = { textColor = new Color(0.2f, 0.85f, 1f) }
        };
    }

    private GUIStyle PanelHeaderStyle()
    {
        return new GUIStyle(GUI.skin.label)
        {
            fontSize = 11,
            fontStyle = FontStyle.Bold,
            normal = { textColor = new Color(0.3f, 0.85f, 1f) }
        };
    }

    private GUIStyle CenteredMiniLabel()
    {
        return new GUIStyle(GUI.skin.label)
        {
            fontSize = 9,
            alignment = TextAnchor.MiddleCenter,
            normal = { textColor = new Color(0.65f, 0.65f, 0.65f) }
        };
    }

    private RobotCameraController EnsureCameraController()
    {
        RobotCameraController[] allRccs = FindObjectsByType<RobotCameraController>(FindObjectsInactive.Exclude);
        foreach (var r in allRccs)
        {
            if (r != null && r.GetComponent<FixedRigCamera>() == null) return r;
        }

        Camera targetCam = null;
        Camera[] allCams = FindObjectsByType<Camera>(FindObjectsInactive.Exclude);
        foreach (Camera c in allCams)
        {
            if (c.GetComponent<FixedRigCamera>() != null)
            {
                c.depth = -1;
                c.tag = "Untagged";
            }
            else if (targetCam == null && c.name == "Camera")
            {
                targetCam = c;
            }
        }

        if (targetCam == null)
        {
            foreach (Camera c in allCams)
            {
                if (c.GetComponent<FixedRigCamera>() == null) { targetCam = c; break; }
            }
        }
        if (targetCam == null) targetCam = Camera.main;

        if (targetCam != null)
        {
            targetCam.depth = 1;
            targetCam.tag = "MainCamera";
            var rcc = targetCam.GetComponent<RobotCameraController>();
            if (rcc == null) rcc = targetCam.gameObject.AddComponent<RobotCameraController>();
            rcc.InitializeIfNeeded();
            return rcc;
        }
        return null;
    }

    private static void DrawHoleFillButton(
        PLYDirectLoader loader,
        PLYDirectLoader.HoleFillingMethod active,
        PLYDirectLoader.HoleFillingMethod target,
        string label)
    {
        bool isActive = (active == target);
        if (GUILayout.Button(
            label,
            isActive ? AntigravityUITheme.StylePrimaryButton : AntigravityUITheme.StyleButton,
            GUILayout.Height(23)))
        {
            loader.SetHoleFillingMethod(target);
        }
    }

    private Vector3 GetSprayGunDirectionWorld()
    {
        if (tcpTransform != null && tcpTransform.parent != null)
        {
            Vector3 diff = tcpTransform.position - tcpTransform.parent.position;
            if (diff.sqrMagnitude > 1e-6f) return diff.normalized;
        }
        return Vector3.down;
    }

    private void UpdateSprayConeVisual(bool active, Vector3 nozzleWorldPos, Vector3 hitWorldPos)
    {
        if (!active || !showSprayCone)
        {
            if (sprayConeObject != null && sprayConeObject.activeSelf)
                sprayConeObject.SetActive(false);
            return;
        }

        float height = Vector3.Distance(nozzleWorldPos, hitWorldPos);
        if (height < 0.008f)
        {
            if (sprayConeObject != null && sprayConeObject.activeSelf)
                sprayConeObject.SetActive(false);
            return;
        }

        if (sprayConeObject == null)
        {
            sprayConeObject = new GameObject("SprayCone3D");
            sprayConeObject.transform.SetParent(transform, true);
            MeshFilter mf = sprayConeObject.AddComponent<MeshFilter>();
            MeshRenderer mr = sprayConeObject.AddComponent<MeshRenderer>();
            sprayConeMesh = new Mesh { name = "DynamicSprayConeMesh" };
            mf.sharedMesh = sprayConeMesh;

            Shader shader = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Sprites/Default");
            sprayConeMaterial = new Material(shader);
            sprayConeMaterial.color = new Color(inkColor.r, inkColor.g, inkColor.b, 0.35f);
            mr.sharedMaterial = sprayConeMaterial;
        }

        const int segs = 16;
        Vector3 axis = (hitWorldPos - nozzleWorldPos).normalized;
        Vector3 refUp = Mathf.Abs(Vector3.Dot(axis, Vector3.up)) > 0.9f ? Vector3.right : Vector3.up;
        Vector3 orthoX = Vector3.Cross(axis, refUp).normalized;
        Vector3 orthoY = Vector3.Cross(axis, orthoX).normalized;
        float baseRadius = Mathf.Clamp(sprayRadiusMm * 2.2f, 6f, 35f) * 0.001f;

        Vector3[] verts = new Vector3[segs + 1];
        verts[0] = nozzleWorldPos;
        for (int i = 0; i < segs; i++)
        {
            float ang = (i * Mathf.PI * 2f) / segs;
            verts[i + 1] = hitWorldPos + (Mathf.Cos(ang) * orthoX + Mathf.Sin(ang) * orthoY) * baseRadius;
        }

        int[] tris = new int[segs * 6];
        for (int i = 0; i < segs; i++)
        {
            int next = (i + 1) % segs;
            tris[i * 6 + 0] = 0;
            tris[i * 6 + 1] = i + 1;
            tris[i * 6 + 2] = next + 1;
            tris[i * 6 + 3] = 0;
            tris[i * 6 + 4] = next + 1;
            tris[i * 6 + 5] = i + 1;
        }

        sprayConeMesh.Clear();
        sprayConeMesh.vertices = verts;
        sprayConeMesh.triangles = tris;
        sprayConeMesh.RecalculateBounds();
        if (!sprayConeObject.activeSelf) sprayConeObject.SetActive(true);
    }

    public void LoadShowcaseMethodTrajectory(string methodKey, bool autoPlay = true)
    {
        if (!UnityShowcaseManifest.TryLoad(out UnityShowcaseManifest manifest))
        {
            Debug.LogWarning("[CR10A IK] Chưa có showcase_manifest.json. Hãy chạy run_benchmark_p1_p3_p4.py trước.");
            return;
        }

        string chosenCsv = methodKey switch
        {
            "P1" => manifest.p1_csv,
            "P3" => manifest.p3_csv,
            "P4" => manifest.p4_csv,
            "P3_P4" => manifest.p3_p4_csv,
            _ => null
        };

        if (string.IsNullOrEmpty(chosenCsv) || !File.Exists(chosenCsv))
        {
            Debug.LogWarning($"[CR10A IK] Không tìm thấy file quỹ đạo 6-DOF cho {methodKey}: {chosenCsv}");
            return;
        }

        isPlaying = false;
        isMovingToManualTarget = false;
        paintingStarted = false;
        currentWaypointIndex = 0;
        ClearInkTrails();

        // Màu phun phân biệt trực quan giữa 4 phương pháp (có thể chỉnh lại trên Inspector)
        inkColor = methodKey switch
        {
            "P1" => new Color(1.0f, 0.15f, 0.15f),     // Đỏ (P1 Zigzag)
            "P3" => new Color(0.10f, 0.88f, 0.32f),    // Xanh lá (P3 Mốc)
            "P4" => new Color(1.0f, 0.65f, 0.05f),     // Cam vàng (P4 ICP+TPS)
            "P3_P4" => new Color(0.75f, 0.20f, 1.0f),  // Tím (P3+P4 Kết hợp)
            _ => Color.red
        };
        if (sprayTrailMaterial != null) sprayTrailMaterial.color = inkColor;
        if (sprayConeMaterial != null) sprayConeMaterial.color = new Color(inkColor.r, inkColor.g, inkColor.b, 0.35f);

        if (plyLoader == null) plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        if (plyLoader != null && File.Exists(manifest.source_ply))
        {
            string fullPly = Path.GetFullPath(manifest.source_ply);
            if (!string.Equals(plyLoader.LoadedFilePath, fullPly, StringComparison.OrdinalIgnoreCase))
            {
                plyLoader.activeSampleId = manifest.sample_id;
                plyLoader.LoadFullPointCloud(fullPly);
            }
        }

        activeShowcaseMethod = methodKey;
        sourcePlyPath = manifest.source_ply;
        trajectoryCsvPath = chosenCsv;
        LoadTrajectoryFile();
        string orientTag = methodKey == "P1" ? "2.5D Vuông góc sàn" : "6-DOF Bám mặt vải 3D";
        activeSampleId = $"{manifest.sample_id} [{methodKey} — {orientTag}, d={manifest.standoff_mm:F0}mm]";
        currentWaypointIndex = 0;
        if (waypoints.Count > 0)
        {
            ApplyWaypoint(0);
            paintingStarted = waypoints[0].sprayOn;
            if (autoPlay && Application.isPlaying)
                isPlaying = true;
        }
        Debug.Log($"[CR10A IK] Bắt đầu mô phỏng 6-DOF [{methodKey}] (standoff={manifest.standoff_mm}mm, θmax={manifest.max_tilt_deg}°) trên mẫu {manifest.sample_id}.");
    }

    // =========================================================================
    // CÁC HÀM NHẬN LỆNH & GỬI TELEMETRY QUA UDP (PYTHON WEB SERVER <-> UNITY)
    // =========================================================================

    public void LoadRemoteTrajectoryFromUdp(
        string plyPath,
        string csvPath,
        string sampleId,
        string method,
        string orientationMode,
        float standoffMm,
        bool autoPlay)
    {
        if (string.IsNullOrEmpty(csvPath) || !File.Exists(csvPath))
        {
            Debug.LogWarning($"[UDP Bridge] Không tìm thấy file quỹ đạo: {csvPath}");
            return;
        }

        isPlaying = false;
        isMovingToManualTarget = false;
        paintingStarted = false;
        currentWaypointIndex = 0;
        ClearInkTrails();

        inkColor = method switch
        {
            "P1" => new Color(0.92f, 0.20f, 0.16f),
            "P3" => new Color(0.08f, 0.65f, 0.35f),
            "P4" => new Color(0.92f, 0.45f, 0.05f),
            "P3_P4" => new Color(0.92f, 0.35f, 0.05f),
            _ => Color.red
        };
        if (sprayTrailMaterial != null) sprayTrailMaterial.color = inkColor;
        if (sprayConeMaterial != null) sprayConeMaterial.color = new Color(inkColor.r, inkColor.g, inkColor.b, 0.35f);

        if (plyLoader == null) plyLoader = FindAnyObjectByType<PLYDirectLoader>();
        if (plyLoader != null && !string.IsNullOrEmpty(plyPath) && File.Exists(plyPath))
        {
            string fullPly = Path.GetFullPath(plyPath);
            if (!string.Equals(plyLoader.LoadedFilePath, fullPly, StringComparison.OrdinalIgnoreCase))
            {
                plyLoader.activeSampleId = sampleId;
                plyLoader.LoadFullPointCloud(fullPly);
            }
            else
            {
                plyLoader.ResetPaintedColors();
            }
        }

        activeShowcaseMethod = $"WEB_{method}";
        sourcePlyPath = plyPath;
        trajectoryCsvPath = csvPath;
        LoadTrajectoryFile();
        string orientTag = orientationMode == "fixed_down" ? "2.5D Vuông góc sàn" : "6-DOF Mặt vải 3D";
        activeSampleId = $"{sampleId} [{method} — {orientTag}, d={standoffMm:F0}mm]";
        currentWaypointIndex = 0;
        if (waypoints.Count > 0)
        {
            ApplyWaypoint(0);
            paintingStarted = waypoints[0].sprayOn;
            if (autoPlay && Application.isPlaying)
                isPlaying = true;
        }
        Debug.Log($"[UDP Bridge] Đã nạp quỹ đạo từ Web Server: {activeSampleId} ({waypoints.Count} điểm).");
    }

    public void RemotePlay()
    {
        if (waypoints.Count == 0) return;
        if (currentWaypointIndex >= waypoints.Count - 1)
        {
            ClearInkTrails();
            currentWaypointIndex = 0;
            ApplyWaypoint(0);
        }
        isMovingToManualTarget = false;
        isPlaying = true;
    }

    public void RemotePause()
    {
        isPlaying = false;
    }

    public void RemoteReset()
    {
        isPlaying = false;
        isMovingToManualTarget = false;
        ClearInkTrails();
        currentWaypointIndex = 0;
        if (waypoints.Count > 0) ApplyWaypoint(0);
    }

    public void RemoteHome()
    {
        isPlaying = false;
        isMovingToManualTarget = false;
        robotManual?.ResetAllSlidersToZero();
    }

    public void RemoteClearPaint()
    {
        ClearInkTrails();
    }

    public void RemoteSetSpeed(float speed)
    {
        playbackSpeed = Mathf.Clamp(speed, 0.1f, 2.0f);
    }

    public string BuildTelemetryJson()
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        int wp = waypoints.Count > 0 ? Mathf.Clamp(currentWaypointIndex, 0, waypoints.Count - 1) : 0;
        bool sprayOn = waypoints.Count > 0 && waypoints[wp].sprayOn && isPlaying;
        float tiltDeg = Vector3.Angle(GetSprayGunDirectionWorld(), Vector3.down);

        float tx = 0f, ty = 0f, tz = 0f;
        if (waypoints.Count > 0)
        {
            tx = waypoints[wp].targetPosGlobal_mm.x;
            ty = waypoints[wp].targetPosGlobal_mm.y;
            tz = waypoints[wp].targetPosGlobal_mm.z;
        }
        float j1 = robotManual != null ? robotManual.axis0 : 0f;
        float j2 = robotManual != null ? robotManual.axis1 : 0f;
        float j3 = robotManual != null ? robotManual.axis2 : 0f;
        float j4 = robotManual != null ? robotManual.axis3 : 0f;
        float j5 = robotManual != null ? robotManual.axis4 : 0f;
        float j6 = robotManual != null ? robotManual.axis5 : 0f;
        string safeSample = (activeSampleId ?? "").Replace("\\", "\\\\").Replace("\"", "'");

        return string.Format(
            inv,
            "{{\"type\":\"TELEMETRY\",\"sample_id\":\"{0}\",\"is_playing\":{1},\"waypoint\":{2},\"total_waypoints\":{3},\"spray_on\":{4},\"gun_tilt_deg\":{5:F2},\"tcp_mm\":[{6:F1},{7:F1},{8:F1}],\"joints_deg\":[{9:F1},{10:F1},{11:F1},{12:F1},{13:F1},{14:F1}]}}",
            safeSample,
            isPlaying ? "true" : "false",
            wp,
            waypoints.Count,
            sprayOn ? "true" : "false",
            tiltDeg,
            tx, ty, tz,
            j1, j2, j3, j4, j5, j6
        );
    }
}
