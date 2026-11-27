using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Component tải và hiển thị TOÀN BỘ ĐIỂM ẢNH (100% Full Point Cloud) từ file PLY vào Unity.
/// - Giữ nguyên 100% màu sắc gốc (Original RGB).
/// - Tự động chia các Chunks để render mượt mà hàng triệu điểm (MeshTopology.Points).
/// - Khớp đúng với hệ quy chiếu Camera Fixed Rig (Y = 1.685m, Z = 0.335m).
/// </summary>
[ExecuteAlways]
public class PLYDirectLoader : MonoBehaviour
{
    [Header("1. Đường dẫn file PLY")]
    [Tooltip("Đường dẫn file PLY đầy đủ")]
    public string plyFilePath = "Assets/PointCloud/full_cloud_world.ply";
    [Tooltip("Mã mẫu đang hiển thị; phải trùng với quỹ đạo")]
    public string activeSampleId = "scene_default";
    public string LoadedFilePath { get; private set; }

    [Header("2. Thư mục chứa dataset PLY gốc")]
    public string datasetDirectory = @"dataset\_3D";

    [Header("3. Chuyển đổi tọa độ vào Camera Fixed Rig")]
    [Tooltip("Tự động dịch chuyển theo hệ quy chiếu Camera")]
    public bool alignWithCameraRig = true;
    public Vector3 cameraOrigin = new Vector3(0f, 1.685f, 0.335f);

    [Header("4. Tùy chọn điểm")]
    [Tooltip("Tải TOÀN BỘ 100% điểm ảnh từ file PLY (Downsample Step = 1)")]
    public bool loadAll100PercentPoints = true;

    [Tooltip("Bước lấy mẫu (1 = 100% toàn bộ điểm, 2 = 50%, ...)")]
    [Range(1, 4)]
    public int downsampleStep = 1;

    [Tooltip("Giới hạn số điểm tối đa mỗi Chunk Mesh")]
    public int maxPointsPerChunk = 500000;

    [Tooltip("Material hiển thị màu Vertex")]
    public Material pointCloudMaterial;

    public enum HoleFillingMethod
    {
        Raw_NoFill = 0,
        KNN_IDW = 1,
        ColorGuidedLinear = 2,
        LaplacianHarmonic = 3,
        MLS_LocalPlane = 4,
        ThinPlateBiharmonic = 5
    }

    [Header("5. 5 Phương pháp vá lỗ Point Cloud & Làm mịn bề mặt 3D")]
    [Tooltip("Chọn phương pháp vá điểm bị che khuất (0: Gốc chưa vá, 1: KNN/IDW, 2: Color-Guided, 3: Laplacian, 4: MLS Plane, 5: Thin-Plate)")]
    public HoleFillingMethod holeFillingMethod = HoleFillingMethod.LaplacianHarmonic;

    [Tooltip("Tự động tạo lại các điểm Z=NaN bị che khuất trên lưới Zivid 1200x1944 (tắt tương đương chọn Raw_NoFill)")]
    public bool fillOccludedHoles = true;

    [Tooltip("Độ rộng lỗ khuyết tối đa (pixel) cho phép nội suy bù (không lấp nền ngoài khung hình)")]
    [Range(4, 400)]
    public int maxHoleGapPx = 260;

    [Tooltip("Độ nhạy phân tách màu RGB giữa vải quần và mặt bàn (tránh kéo màng nối xuống bàn)")]
    [Range(5f, 120f)]
    public float colorGuideSigma = 28f;

    [Tooltip("Số vòng lặp khuếch tán mượt (Laplacian / Thin-Plate) trên các điểm nội suy")]
    [Range(0, 50)]
    public int harmonicSmoothIterations = 24;

    [Tooltip("Dựng bề mặt lưới tam giác kín (Continuous Surface Mesh) thay vì các hạt điểm rời — có thể bật/tắt bất kỳ lúc nào")]
    public bool renderAsContinuousMesh = true;

    [Tooltip("Khoảng cách ngang tối đa (mm) để nối 2 điểm lân cận (tránh kéo màng nối vật thể rời)")]
    [Range(3f, 50f)]
    public float maxHorizontalEdgeMm = 14f;

    [Tooltip("Độ cao vách đứng tối đa (mm) được phép đóng kín thành mép gấu quần xuống mặt bàn (khử răng cưa đen dưới gấu quần)")]
    [Range(10f, 180f)]
    public float maxVerticalWallMm = 120f;

    [Tooltip("Ở chế độ hạt Point Cloud: tự chèn thêm điểm nội suy tuyến tính dọc sườn dốc & vách đứng gấu quần để không bị hở nền")]
    public bool densifySteepSlopesInPointCloud = true;

    [Tooltip("Khoảng cách tối đa giữa các điểm chèn thêm trên sườn dốc / vách đứng ở chế độ Point Cloud (mm)")]
    [Range(0.5f, 5f)]
    public float maxSlopePointSpacingMm = 1.2f;

    [Header("6. Lưới không gian phun sơn trực tiếp lên Point Cloud")]
    [Tooltip("Kích thước ô lưới 2D (mét) tăng tốc tô màu trực tiếp lên đám mây điểm")]
    public float spatialCellSize = 0.01f;

    public int LastReconstructedHolePoints { get; private set; }
    public int LastTotalLoadedPoints { get; private set; }
    public float LastHoleFillElapsedMs { get; private set; }
    public string ZividStatusText { get; private set; } = "Sẵn sàng kết nối Zivid SDK";
    public bool IsZividCapturing => activeZividProcess != null;

    private System.Diagnostics.Process activeZividProcess;
    private string activeZividManifestPath;

    // Cache lưới Zivid gốc trong RAM giúp chuyển đổi 6 chế độ vá lỗ & Mesh/Points tức thì (~0.15s)
    private string cachedRawPlyPath;
    private int cachedRawH, cachedRawW;
    private float[] cachedRawGx, cachedRawGy, cachedRawGz;
    private byte[] cachedRawGr, cachedRawGg, cachedRawGb;
    private bool[] cachedRawValid;

    public static string GetHoleFillingMethodShortName(HoleFillingMethod method)
    {
        switch (method)
        {
            case HoleFillingMethod.Raw_NoFill: return "0. Gốc (Raw)";
            case HoleFillingMethod.KNN_IDW: return "1. KNN / IDW";
            case HoleFillingMethod.ColorGuidedLinear: return "2. Color-Guided";
            case HoleFillingMethod.LaplacianHarmonic: return "3. Laplacian";
            case HoleFillingMethod.MLS_LocalPlane: return "4. MLS Plane";
            case HoleFillingMethod.ThinPlateBiharmonic: return "5. Thin-Plate";
            default: return method.ToString();
        }
    }

    private class ChunkData
    {
        public GameObject gameObject;
        public Mesh mesh;
        public Vector3[] vertices;
        public Color32[] colors;
        public Color32[] originalColors;
        public bool dirty;
        public bool hasPaint;
    }

    private readonly List<GameObject> chunkObjects = new List<GameObject>();
    private readonly List<ChunkData> chunkDataList = new List<ChunkData>();

    // Lưới băm không gian 2D (mặt phẳng XZ) dạng CSR phẳng — tra cứu < 0.05ms/frame
    private bool spatialIndexReady;
    private float gridMinX, gridMinZ, gridInvCellSize;
    private int gridCols, gridRows;
    private int[] cellStart;
    private int[] cellCount;
    private short[] gridChunkIdx;
    private int[] gridVertIdx;

    private void Start()
    {
        EnsureMaterial();
        UseLatestGeneratedRunIfAvailable();
        string resolvedPath = ResolvePath(plyFilePath);
        if (File.Exists(resolvedPath))
        {
            LoadFullPointCloud(resolvedPath);
        }
    }

    private void Update()
    {
        PollZividCaptureProcess();
    }

    private void OnDisable()
    {
        if (activeZividProcess != null)
        {
            try
            {
                if (!activeZividProcess.HasExited) activeZividProcess.Kill();
                activeZividProcess.Dispose();
            }
            catch { }
            activeZividProcess = null;
        }
    }

    public event Action<ZividCaptureData> OnZividCaptureCompleted;
    public bool IsZividBusy => activeZividProcess != null;

    /// <summary>
    /// Kích hoạt chụp đám mây điểm trực tiếp từ camera Zivid (thông qua robot_pipeline/zivid_capture_bridge.py).
    /// - simulateIfMissing = false: chỉ dùng camera Zivid thật (báo rõ nếu chưa cắm phần cứng/SDK).
    /// - simulateIfMissing = true: nếu chưa cắm camera thật, nạp tuần tự file Zivid thật trong dataset để kiểm thử trọn luồng.
    /// - autoPlan = true: tự động nhận diện 12 mốc YOLO-Pose -> áp Mẫu chuẩn (P3+P4/P3/P4/P1) -> giải IK -> nạp & tự phun ngay.
    /// </summary>
    public void TriggerZividCapture(bool simulateIfMissing = false, bool autoPlan = false, string methodKey = "P3_P4", float standoffMm = 0f)
    {
        if (activeZividProcess != null)
        {
            ZividStatusText = "Đang xử lý chụp Zivid + AI, vui lòng chờ...";
            return;
        }

        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        string pythonExe = Path.Combine(projectRoot, ".venv_garment", "Scripts", "python.exe");
        string bridgeScript = Path.Combine(projectRoot, "robot_pipeline", "zivid_capture_bridge.py");
        activeZividManifestPath = Path.Combine(projectRoot, "output_spray_plans", "zivid_live", "latest_zivid_capture.json");

        if (!File.Exists(pythonExe) || !File.Exists(bridgeScript))
        {
            ZividStatusText = "Thiếu .venv_garment hoặc zivid_capture_bridge.py";
            Debug.LogError($"[Zivid Bridge] Không tìm thấy: {pythonExe} / {bridgeScript}");
            return;
        }

        try
        {
            string safeMethod = string.IsNullOrEmpty(methodKey) ? "P3_P4" : methodKey;
            string args = $"\"{bridgeScript}\"";
            if (simulateIfMissing) args += " --simulate-if-missing";
            if (autoPlan)
            {
                string standoffStr = standoffMm.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture);
                args += $" --auto-plan --method {safeMethod} --standoff-mm {standoffStr}";
            }
            var psi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = args,
                WorkingDirectory = projectRoot,
                UseShellExecute = false,
                RedirectStandardOutput = false,
                RedirectStandardError = false,
                CreateNoWindow = true
            };
            activeZividProcess = System.Diagnostics.Process.Start(psi);
            if (autoPlan)
            {
                ZividStatusText = simulateIfMissing
                    ? $"Đang chụp Demo + AI 12 mốc + Tự phun [{safeMethod}]..."
                    : $"Đang chụp Zivid thật + AI 12 mốc + Tự phun [{safeMethod}]...";
            }
            else
            {
                ZividStatusText = simulateIfMissing
                    ? "Đang gọi Zivid Bridge (Demo PLY)..."
                    : "Đang kết nối camera Zivid 2 M70 thật (HDR)...";
            }
        }
        catch (Exception ex)
        {
            ZividStatusText = $"Lỗi khởi chạy Zivid Bridge: {ex.Message}";
            Debug.LogError($"[Zivid Bridge] {ex.Message}");
            activeZividProcess = null;
        }
    }

    private void PollZividCaptureProcess()
    {
        if (activeZividProcess == null || !activeZividProcess.HasExited) return;

        try
        {
            activeZividProcess.Dispose();
        }
        catch { }
        activeZividProcess = null;

        if (!File.Exists(activeZividManifestPath))
        {
            ZividStatusText = "Zivid Bridge kết thúc nhưng không tạo latest_zivid_capture.json";
            return;
        }

        try
        {
            ZividCaptureData cap = JsonUtility.FromJson<ZividCaptureData>(File.ReadAllText(activeZividManifestPath));
            if (cap == null)
            {
                ZividStatusText = "Không đọc được kết quả JSON từ Zivid Bridge";
                return;
            }
            ZividStatusText = cap.message;
            if (!string.IsNullOrEmpty(cap.ply_path) && File.Exists(cap.ply_path))
            {
                activeSampleId = string.IsNullOrEmpty(cap.sample_id) ? Path.GetFileNameWithoutExtension(cap.ply_path) : cap.sample_id;
                LoadFullPointCloud(cap.ply_path);
                Debug.Log($"[Zivid Bridge] {cap.status}: {cap.message}");
                OnZividCaptureCompleted?.Invoke(cap);
            }
            else
            {
                Debug.LogWarning($"[Zivid Bridge] {cap.status}: {cap.message}");
            }
        }
        catch (Exception ex)
        {
            ZividStatusText = $"Lỗi đọc Zivid manifest: {ex.Message}";
        }
    }

    /// <summary>
    /// Dò giao điểm gần nhất trên bề mặt Point Cloud / Mesh dọc theo tia bắn của súng phun (cho chế độ standoff d > 0).
    /// </summary>
    public bool RaycastSurfaceWorldPoint(
        Vector3 rayOriginWorld,
        Vector3 rayDirWorld,
        float maxDistanceMeters,
        out Vector3 hitWorld)
    {
        hitWorld = rayOriginWorld + rayDirWorld.normalized * Mathf.Min(0.12f, maxDistanceMeters);
        if (!spatialIndexReady || chunkDataList.Count == 0) return false;

        Vector3 dir = rayDirWorld.normalized;
        Vector3 origLocal = transform.InverseTransformPoint(rayOriginWorld);
        Vector3 dirLocal = transform.InverseTransformDirection(dir).normalized;
        float searchRadius = 0.005f;
        float searchRadiusSq = searchRadius * searchRadius;

        float bestRayT = float.MaxValue;
        float bestPerpSq = float.MaxValue;
        bool found = false;

        int steps = Mathf.Clamp(Mathf.CeilToInt(maxDistanceMeters / 0.012f), 4, 36);
        for (int s = 0; s <= steps; s++)
        {
            float tSample = (maxDistanceMeters * s) / steps;
            Vector3 probe = origLocal + dirLocal * tSample;
            int cx = Mathf.Clamp(Mathf.FloorToInt((probe.x - gridMinX) * gridInvCellSize), 0, gridCols - 1);
            int cz = Mathf.Clamp(Mathf.FloorToInt((probe.z - gridMinZ) * gridInvCellSize), 0, gridRows - 1);

            for (int dz = -1; dz <= 1; dz++)
            {
                int r = cz + dz;
                if (r < 0 || r >= gridRows) continue;
                int rowBase = r * gridCols;
                for (int dx = -1; dx <= 1; dx++)
                {
                    int c = cx + dx;
                    if (c < 0 || c >= gridCols) continue;
                    int cell = rowBase + c;
                    int start = cellStart[cell];
                    int end = start + cellCount[cell];
                    for (int slot = start; slot < end; slot++)
                    {
                        Vector3 p = chunkDataList[gridChunkIdx[slot]].vertices[gridVertIdx[slot]];
                        Vector3 rel = p - origLocal;
                        float proj = Vector3.Dot(rel, dirLocal);
                        if (proj < -0.015f || proj > maxDistanceMeters) continue;
                        Vector3 perp = rel - dirLocal * proj;
                        float perpSq = perp.sqrMagnitude;
                        if (perpSq > searchRadiusSq) continue;

                        // Prefer the front-most surface layer, and within 8 mm depth band pick closest to ray axis
                        bool closerLayer = !found || proj < bestRayT - 0.008f;
                        bool sameLayerCloserAxis = found && Mathf.Abs(proj - bestRayT) <= 0.008f && perpSq < bestPerpSq;
                        if (closerLayer || sameLayerCloserAxis)
                        {
                            bestRayT = proj;
                            bestPerpSq = perpSq;
                            found = true;
                        }
                    }
                }
            }
            if (found && bestRayT < tSample + 0.008f) break;
        }

        if (found)
        {
            // Project strictly onto the gun ray axis at surface depth so paint never teleports sideways onto neighbor wrinkles
            Vector3 onAxisLocal = origLocal + dirLocal * bestRayT;
            hitWorld = transform.TransformPoint(onAxisLocal);
            return true;
        }
        return false;
    }

    private void UseLatestGeneratedRunIfAvailable()
    {
        if (!LatestUnityRunManifest.TryLoad(out LatestUnityRunData run, out string error))
            return;
        if (run == null)
        {
            Debug.LogError($"[PLY Loader] CHẶN NẠP MẪU: {error}");
            plyFilePath = "__INVALID_LATEST_UNITY_RUN__.ply";
            activeSampleId = "INVALID";
            return;
        }
        plyFilePath = run.source_ply;
        activeSampleId = run.sample_id;
        Debug.Log($"[PLY Loader] Đồng bộ mẫu {activeSampleId}: {plyFilePath}");
    }

    private void EnsureMaterial()
    {
        if (pointCloudMaterial == null)
        {
            Shader shader = Shader.Find("Custom/PointCloudVertexColor") 
                         ?? Shader.Find("Universal Render Pipeline/Unlit") 
                         ?? Shader.Find("Sprites/Default") 
                         ?? Shader.Find("Standard");
            if (shader != null)
            {
                pointCloudMaterial = new Material(shader);
                pointCloudMaterial.name = "PointCloud_VertexColor_Mat";
            }
        }
    }

    private string ResolvePath(string path)
    {
        if (Path.IsPathRooted(path)) return path;

        string p1 = Path.Combine(Application.dataPath, "..", path);
        if (File.Exists(p1)) return p1;

        string p2 = Path.Combine(Application.dataPath, path.Replace("Assets/", ""));
        if (File.Exists(p2)) return p2;

        return path;
    }

    /// <summary>
    /// Nạp TOÀN BỘ 100% điểm ảnh từ file PLY
    /// </summary>
    [ContextMenu("Nạp toàn bộ điểm ảnh (Load 100% Points Now)")]
    public void ReloadFullPointCloud()
    {
        EnsureMaterial();
        string resolved = ResolvePath(plyFilePath);
        if (File.Exists(resolved))
        {
            LoadFullPointCloud(resolved);
        }
        else
        {
            Debug.LogError($"[PLY Loader] Không tìm thấy file: {resolved}");
        }
    }

    /// <summary>
    /// Đổi ngẫu nhiên một file PLY khác từ dataset và nạp toàn bộ điểm ảnh
    /// </summary>
    [ContextMenu("Chọn ngẫu nhiên file PLY mới từ dataset")]
    public void LoadRandomPLY()
    {
        string fullDirPath = datasetDirectory;
        if (!Path.IsPathRooted(fullDirPath))
        {
            fullDirPath = Path.Combine(Application.dataPath, "..", "..", datasetDirectory);
            if (!Directory.Exists(fullDirPath))
            {
                fullDirPath = Path.Combine(Application.dataPath, "..", datasetDirectory);
            }
        }

        if (Directory.Exists(fullDirPath))
        {
            string[] files = Directory.GetFiles(fullDirPath, "*.ply");
            if (files.Length > 0)
            {
                int randIdx = UnityEngine.Random.Range(0, files.Length);
                string chosenFile = files[randIdx];
                Debug.Log($"[PLY Loader] Đang nạp toàn bộ điểm ảnh từ file: {Path.GetFileName(chosenFile)}");

                // Nạp trực tiếp file được chọn
                LoadFullPointCloud(chosenFile);
            }
        }
    }

    public void LoadFullPointCloud(string filePath)
    {
        EnsureMaterial();
        ClearExistingChunks();

        if (!File.Exists(filePath))
        {
            Debug.LogError($"[PLY Loader] File không tồn tại: {filePath}");
            return;
        }

        filePath = Path.GetFullPath(filePath);
        plyFilePath = filePath;
        LoadedFilePath = filePath;
        if (string.IsNullOrWhiteSpace(activeSampleId) || activeSampleId == "scene_default")
            activeSampleId = Path.GetFileNameWithoutExtension(filePath);

        int step = loadAll100PercentPoints ? 1 : downsampleStep;

        try
        {
            using (FileStream fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 65536))
            using (BinaryReader br = new BinaryReader(fs))
            {
                int vertexCount = 0;
                bool isBinary = false;

                // Đọc Header PLY
                while (true)
                {
                    string line = ReadLineASCII(fs);
                    if (string.IsNullOrEmpty(line)) break;
                    line = line.Trim();

                    if (line.StartsWith("format binary_little_endian")) isBinary = true;
                    else if (line.StartsWith("element vertex"))
                    {
                        string[] parts = line.Split(' ');
                        vertexCount = int.Parse(parts[parts.Length - 1]);
                    }
                    else if (line == "end_header") break;
                }

                if (!isBinary || vertexCount == 0)
                {
                    Debug.LogWarning("[PLY Loader] File không hợp lệ.");
                    return;
                }

                bool isZividOrganized = (vertexCount == 2332800);
                bool isPreconverted = filePath.Contains("full_cloud_world");

                List<Vector3> curVerts = new List<Vector3>(maxPointsPerChunk);
                List<Color32> curColors = new List<Color32>(maxPointsPerChunk);
                int totalLoaded = 0;
                int reconstructedCount = 0;
                int chunkIdx = 0;

                if (isZividOrganized && !isPreconverted)
                {
                    int h = 1200;
                    int w = 1944;
                    int totalPixels = h * w;
                    EnsureRawGridCached(filePath, br, h, w, totalPixels);

                    RebuildFromCachedOrganizedGrid();
                    return;
                }
                else
                {
                    // Đọc dạng vertex list thông thường
                    for (int i = 0; i < vertexCount; i++)
                    {
                        float vx = br.ReadSingle();
                        float vy = br.ReadSingle();
                        float vz = br.ReadSingle();
                        byte r = br.ReadByte();
                        byte g = br.ReadByte();
                        byte b = br.ReadByte();

                        if (i % step == 0 && !float.IsNaN(vz))
                        {
                            Vector3 pos;
                            if (isPreconverted)
                            {
                                pos = new Vector3(vx, vy, vz);
                            }
                            else if (alignWithCameraRig)
                            {
                                pos = new Vector3(cameraOrigin.x + vx * 0.001f, cameraOrigin.y - vz * 0.001f, cameraOrigin.z - vy * 0.001f);
                            }
                            else
                            {
                                pos = new Vector3(vx * 0.001f, vy * 0.001f, vz * 0.001f);
                            }

                            curVerts.Add(pos);
                            curColors.Add(new Color32(r, g, b, 255));
                            totalLoaded++;

                            if (curVerts.Count >= maxPointsPerChunk)
                            {
                                CreateChunkObject(curVerts, curColors, chunkIdx++);
                                curVerts.Clear();
                                curColors.Clear();
                            }
                        }
                    }
                }

                if (curVerts.Count > 0)
                {
                    CreateChunkObject(curVerts, curColors, chunkIdx++);
                }

                LastReconstructedHolePoints = reconstructedCount;
                LastTotalLoadedPoints = totalLoaded;
                BuildSpatialIndex();

                string modeLabel = (isZividOrganized && !isPreconverted && renderAsContinuousMesh)
                    ? "Bề mặt lưới 3D kín (Triangles)"
                    : "Đám mây điểm (Points)";
                Debug.Log($"[PLY Loader] HOÀN TẤT mẫu {activeSampleId} [{modeLabel}]: Đã hiển thị {totalLoaded:N0} đỉnh 3D " +
                          $"(gồm {reconstructedCount:N0} điểm bù che khuất bằng nội suy 8 hướng + làm mịn Harmonic) trên {chunkIdx} Chunks!");
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"[PLY Loader] Lỗi: {ex.Message}");
        }
    }

    private void EnsureRawGridCached(string filePath, BinaryReader br, int h, int w, int totalPixels)
    {
        if (cachedRawPlyPath == filePath && cachedRawGx != null && cachedRawGx.Length == totalPixels)
            return;

        cachedRawH = h;
        cachedRawW = w;
        cachedRawGx = new float[totalPixels];
        cachedRawGy = new float[totalPixels];
        cachedRawGz = new float[totalPixels];
        cachedRawGr = new byte[totalPixels];
        cachedRawGg = new byte[totalPixels];
        cachedRawGb = new byte[totalPixels];
        cachedRawValid = new bool[totalPixels];

        const int bytesPerVertex = 15;
        int totalBytes = totalPixels * bytesPerVertex;
        byte[] rawBytes = br.ReadBytes(totalBytes);
        if (rawBytes.Length < totalBytes)
        {
            Debug.LogWarning($"[PLY Loader] Dữ liệu PLY ngắn hơn dự kiến ({rawBytes.Length}/{totalBytes} bytes).");
            cachedRawPlyPath = null;
            return;
        }

        for (int idx = 0, offset = 0; idx < totalPixels; idx++, offset += bytesPerVertex)
        {
            float vx = BitConverter.ToSingle(rawBytes, offset);
            float vy = BitConverter.ToSingle(rawBytes, offset + 4);
            float vz = BitConverter.ToSingle(rawBytes, offset + 8);
            cachedRawGx[idx] = vx;
            cachedRawGy[idx] = vy;
            cachedRawGz[idx] = vz;
            cachedRawGr[idx] = rawBytes[offset + 12];
            cachedRawGg[idx] = rawBytes[offset + 13];
            cachedRawGb[idx] = rawBytes[offset + 14];
            cachedRawValid[idx] = !float.IsNaN(vx) && !float.IsNaN(vy) && !float.IsNaN(vz)
                                  && !float.IsInfinity(vz) && vz > 400f && vz < 2500f;
        }

        cachedRawPlyPath = filePath;
    }

    /// <summary>
    /// Dựng lại Point Cloud / Mesh từ bộ nhớ đệm Zivid gốc trong RAM (không cần đọc lại đĩa) theo phương pháp vá lỗ đang chọn.
    /// </summary>
    public void RebuildFromCachedOrganizedGrid()
    {
        if (cachedRawGx == null || cachedRawH <= 0 || cachedRawW <= 0)
        {
            ReloadFullPointCloud();
            return;
        }

        EnsureMaterial();
        ClearExistingChunks();

        int h = cachedRawH;
        int w = cachedRawW;
        int totalPixels = h * w;
        int step = loadAll100PercentPoints ? 1 : downsampleStep;

        float[] gx = new float[totalPixels];
        float[] gy = new float[totalPixels];
        float[] gz = new float[totalPixels];
        bool[] valid = new bool[totalPixels];
        Array.Copy(cachedRawGx, gx, totalPixels);
        Array.Copy(cachedRawGy, gy, totalPixels);
        Array.Copy(cachedRawGz, gz, totalPixels);
        Array.Copy(cachedRawValid, valid, totalPixels);

        HoleFillingMethod activeMethod = fillOccludedHoles ? holeFillingMethod : HoleFillingMethod.Raw_NoFill;
        int reconstructedCount = 0;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (activeMethod != HoleFillingMethod.Raw_NoFill)
        {
            reconstructedCount = FillOccludedOrganizedGrid(
                h, w, gx, gy, gz, cachedRawGr, cachedRawGg, cachedRawGb, valid, activeMethod);
        }
        sw.Stop();
        LastHoleFillElapsedMs = (float)sw.Elapsed.TotalMilliseconds;

        List<Vector3> curVerts = new List<Vector3>(maxPointsPerChunk);
        List<Color32> curColors = new List<Color32>(maxPointsPerChunk);
        int chunkIdx = 0;
        int totalLoaded;

        if (renderAsContinuousMesh)
        {
            totalLoaded = BuildOrganizedSurfaceMeshChunks(
                h, w, step, gx, gy, gz, cachedRawGr, cachedRawGg, cachedRawGb, valid, ref chunkIdx);
        }
        else
        {
            bool allowDensify = densifySteepSlopesInPointCloud && activeMethod != HoleFillingMethod.Raw_NoFill;
            totalLoaded = BuildOrganizedDensePointCloudChunks(
                h, w, step, gx, gy, gz, cachedRawGr, cachedRawGg, cachedRawGb, valid,
                allowDensify, curVerts, curColors, ref chunkIdx);
            if (curVerts.Count > 0)
            {
                CreateChunkObject(curVerts, curColors, chunkIdx++);
            }
        }

        LastReconstructedHolePoints = reconstructedCount;
        LastTotalLoadedPoints = totalLoaded;
        BuildSpatialIndex();

        string modeLabel = renderAsContinuousMesh ? "Mặt Mesh 3D" : "Hạt Point Cloud";
        Debug.Log($"[PLY Loader] {activeSampleId} | [{GetHoleFillingMethodShortName(activeMethod)}] | [{modeLabel}]: " +
                  $"Bù {reconstructedCount:N0} điểm trong {LastHoleFillElapsedMs:F1} ms | Tổng {totalLoaded:N0} đỉnh trên {chunkIdx} Chunks.");
    }

    /// <summary>
    /// Chuyển đổi trực tiếp giữa 6 chế độ vá lỗ (0: Gốc, 1: KNN/IDW, 2: Color-Guided, 3: Laplacian, 4: MLS Plane, 5: Thin-Plate).
    /// </summary>
    public void SetHoleFillingMethod(HoleFillingMethod method)
    {
        fillOccludedHoles = (method != HoleFillingMethod.Raw_NoFill);
        holeFillingMethod = method;
        RebuildFromCachedOrganizedGrid();
    }

    /// <summary>
    /// Chuyển nhanh chế độ hiển thị giữa Hạt Point Cloud và Bề mặt lưới 3D kín rồi dựng lại từ RAM.
    /// </summary>
    public void SetContinuousMeshMode(bool useContinuousMesh)
    {
        if (renderAsContinuousMesh == useContinuousMesh) return;
        renderAsContinuousMesh = useContinuousMesh;
        RebuildFromCachedOrganizedGrid();
    }

    /// <summary>
    /// Dựng đám mây điểm thuần túy (MeshTopology.Points) có tự động chèn thêm điểm nội suy tuyến tính
    /// dọc các sườn nếp gấp dốc và vách đứng gấu quần để giữ đúng bản chất hạt Point Cloud mà không bị thủng nền.
    /// </summary>
    private int BuildOrganizedDensePointCloudChunks(
        int h, int w, int step,
        float[] gx, float[] gy, float[] gz,
        byte[] gr, byte[] gg, byte[] gb,
        bool[] valid,
        bool allowSlopeDensify,
        List<Vector3> curVerts,
        List<Color32> curColors,
        ref int chunkIdx)
    {
        int totalLoaded = 0;
        float maxHorizM = Mathf.Clamp(maxHorizontalEdgeMm, 3f, 80f) * 0.001f;
        float maxHorizSqM = maxHorizM * maxHorizM;
        float maxVertM = Mathf.Clamp(maxVerticalWallMm, 10f, 250f) * 0.001f;
        float spacingM = Mathf.Clamp(maxSlopePointSpacingMm, 0.5f, 10f) * 0.001f;
        float spacingSqM = spacingM * spacingM;

        for (int y = 0; y < h; y += step)
        {
            int rowOffset = y * w;
            for (int x = 0; x < w; x += step)
            {
                int idx = rowOffset + x;
                if (!valid[idx]) continue;

                Vector3 posA = ToUnityPosition(gx[idx], gy[idx], gz[idx]);
                Color32 colA = new Color32(gr[idx], gg[idx], gb[idx], 255);
                curVerts.Add(posA);
                curColors.Add(colA);
                totalLoaded++;

                if (curVerts.Count >= maxPointsPerChunk)
                {
                    CreateChunkObject(curVerts, curColors, chunkIdx++);
                    curVerts.Clear();
                    curColors.Clear();
                }

                if (!allowSlopeDensify) continue;

                // Chèn thêm hạt điểm nội suy tuyến tính sang phải (x + step) nếu gặp sườn dốc / vách đứng gấu quần
                if (x + step < w && valid[idx + step])
                {
                    int nIdx = idx + step;
                    Vector3 posB = ToUnityPosition(gx[nIdx], gy[nIdx], gz[nIdx]);
                    Color32 colB = new Color32(gr[nIdx], gg[nIdx], gb[nIdx], 255);
                    totalLoaded += DensifySegmentPoints(
                        posA, colA, posB, colB, maxHorizSqM, maxVertM, spacingM, spacingSqM,
                        curVerts, curColors, ref chunkIdx);
                }

                // Chèn thêm hạt điểm nội suy tuyến tính xuống dưới (y + step)
                if (y + step < h && valid[idx + step * w])
                {
                    int nIdx = idx + step * w;
                    Vector3 posB = ToUnityPosition(gx[nIdx], gy[nIdx], gz[nIdx]);
                    Color32 colB = new Color32(gr[nIdx], gg[nIdx], gb[nIdx], 255);
                    totalLoaded += DensifySegmentPoints(
                        posA, colA, posB, colB, maxHorizSqM, maxVertM, spacingM, spacingSqM,
                        curVerts, curColors, ref chunkIdx);
                }
            }
        }

        return totalLoaded;
    }

    private Vector3 ToUnityPosition(float vx, float vy, float vz)
    {
        return alignWithCameraRig
            ? new Vector3(cameraOrigin.x + vx * 0.001f, cameraOrigin.y - vz * 0.001f, cameraOrigin.z - vy * 0.001f)
            : new Vector3(vx * 0.001f, vy * 0.001f, vz * 0.001f);
    }

    private int DensifySegmentPoints(
        Vector3 a, Color32 colA, Vector3 b, Color32 colB,
        float maxHorizSqM, float maxVertM, float spacingM, float spacingSqM,
        List<Vector3> curVerts, List<Color32> curColors, ref int chunkIdx)
    {
        float dx = b.x - a.x;
        float dy = b.y - a.y;
        float dz = b.z - a.z;
        float horizSq = dx * dx + dz * dz;
        float absDy = Mathf.Abs(dy);
        if (horizSq > maxHorizSqM || absDy > maxVertM) return 0;

        float distSq = horizSq + dy * dy;
        if (distSq <= spacingSqM * 1.44f) return 0;

        float dist = Mathf.Sqrt(distSq);
        int subSteps = Mathf.Clamp(Mathf.CeilToInt(dist / spacingM), 2, 80);
        // Nếu là vách đứng từ mép gấu quần xuống bàn (absDy > 15mm), giữ màu của phần cao hơn (màu vải quần) cho vách đứng
        bool isGarmentCliff = absDy > 0.015f;
        Color32 upperColor = a.y >= b.y ? colA : colB;

        int added = 0;
        for (int s = 1; s < subSteps; s++)
        {
            float t = (float)s / subSteps;
            curVerts.Add(new Vector3(a.x + dx * t, a.y + dy * t, a.z + dz * t));
            if (isGarmentCliff)
            {
                // Pha nhẹ về màu dưới ở 20% chân vách tiếp xúc mặt bàn
                float bottomFrac = a.y >= b.y ? t : (1f - t);
                Color32 lowerColor = a.y >= b.y ? colB : colA;
                float blend = bottomFrac > 0.8f ? (bottomFrac - 0.8f) * 5f : 0f;
                curColors.Add(blend > 0f ? Color32.Lerp(upperColor, lowerColor, blend) : upperColor);
            }
            else
            {
                curColors.Add(Color32.Lerp(colA, colB, t));
            }
            added++;

            if (curVerts.Count >= maxPointsPerChunk)
            {
                CreateChunkObject(curVerts, curColors, chunkIdx++);
                curVerts.Clear();
                curColors.Clear();
            }
        }
        return added;
    }

    /// <summary>
    /// Dựng bề mặt lưới tam giác 3D kín liên tục từ lưới có cấu trúc Zivid (chia dải ngang có hàng chung nên không hở đường nối).
    /// Phân tách ngưỡng cạnh ngang (maxHorizontalEdgeMm) và độ cao vách đứng (maxVerticalWallMm) để đóng kín thành gấu quần xuống bàn.
    /// </summary>
    private int BuildOrganizedSurfaceMeshChunks(
        int h, int w, int step,
        float[] gx, float[] gy, float[] gz,
        byte[] gr, byte[] gg, byte[] gb,
        bool[] valid,
        ref int chunkIdx)
    {
        int gridH = (h + step - 1) / step;
        int gridW = (w + step - 1) / step;
        int rowsPerBand = Mathf.Max(16, Mathf.Min(240, maxPointsPerChunk / Mathf.Max(1, gridW) - 1));
        float maxHorizM = Mathf.Clamp(maxHorizontalEdgeMm, 3f, 80f) * 0.001f;
        float maxHorizSqM = maxHorizM * maxHorizM;
        float maxVertM = Mathf.Clamp(maxVerticalWallMm, 10f, 250f) * 0.001f;

        int totalVertices = 0;

        for (int gyStart = 0; gyStart < gridH - 1; gyStart += rowsPerBand)
        {
            int gyEnd = Mathf.Min(gridH - 1, gyStart + rowsPerBand);
            int bandRows = gyEnd - gyStart + 1;

            List<Vector3> verts = new List<Vector3>(bandRows * gridW / 2);
            List<Color32> colors = new List<Color32>(bandRows * gridW / 2);
            int[] localIndex = new int[bandRows * gridW];
            for (int i = 0; i < localIndex.Length; i++) localIndex[i] = -1;

            for (int r = 0; r < bandRows; r++)
            {
                int srcY = (gyStart + r) * step;
                int srcRow = srcY * w;
                int bandRow = r * gridW;
                for (int c = 0; c < gridW; c++)
                {
                    int srcX = c * step;
                    int idx = srcRow + srcX;
                    if (!valid[idx]) continue;

                    Vector3 pos = ToUnityPosition(gx[idx], gy[idx], gz[idx]);
                    localIndex[bandRow + c] = verts.Count;
                    verts.Add(pos);
                    colors.Add(new Color32(gr[idx], gg[idx], gb[idx], 255));
                }
            }

            if (verts.Count == 0) continue;

            List<int> tris = new List<int>(verts.Count * 6);
            for (int r = 0; r < bandRows - 1; r++)
            {
                int row0 = r * gridW;
                int row1 = (r + 1) * gridW;
                for (int c = 0; c < gridW - 1; c++)
                {
                    int v00 = localIndex[row0 + c];
                    int v01 = localIndex[row0 + c + 1];
                    int v10 = localIndex[row1 + c];
                    int v11 = localIndex[row1 + c + 1];

                    bool has00 = v00 >= 0, has01 = v01 >= 0, has10 = v10 >= 0, has11 = v11 >= 0;
                    if (has00 && has10 && has01 && has11)
                    {
                        TryAddTriangle(verts, tris, v00, v10, v01, maxHorizSqM, maxVertM);
                        TryAddTriangle(verts, tris, v01, v10, v11, maxHorizSqM, maxVertM);
                    }
                    else if (has00 && has10 && has01)
                    {
                        TryAddTriangle(verts, tris, v00, v10, v01, maxHorizSqM, maxVertM);
                    }
                    else if (has01 && has10 && has11)
                    {
                        TryAddTriangle(verts, tris, v01, v10, v11, maxHorizSqM, maxVertM);
                    }
                    else if (has00 && has01 && has11)
                    {
                        TryAddTriangle(verts, tris, v00, v11, v01, maxHorizSqM, maxVertM);
                    }
                    else if (has00 && has10 && has11)
                    {
                        TryAddTriangle(verts, tris, v00, v10, v11, maxHorizSqM, maxVertM);
                    }
                }
            }

            if (tris.Count > 0)
            {
                CreateSurfaceChunkObject(verts, colors, tris, chunkIdx++);
                totalVertices += verts.Count;
            }
        }

        return totalVertices;
    }

    private static bool EdgeWithinLimits(Vector3 a, Vector3 b, float maxHorizSqM, float maxVertM)
    {
        float dx = a.x - b.x;
        float dz = a.z - b.z;
        if (dx * dx + dz * dz > maxHorizSqM) return false;
        return Mathf.Abs(a.y - b.y) <= maxVertM;
    }

    private static void TryAddTriangle(
        List<Vector3> verts, List<int> tris, int a, int b, int c,
        float maxHorizSqM, float maxVertM)
    {
        Vector3 pa = verts[a];
        Vector3 pb = verts[b];
        Vector3 pc = verts[c];
        if (!EdgeWithinLimits(pa, pb, maxHorizSqM, maxVertM)) return;
        if (!EdgeWithinLimits(pb, pc, maxHorizSqM, maxVertM)) return;
        if (!EdgeWithinLimits(pc, pa, maxHorizSqM, maxVertM)) return;
        tris.Add(a);
        tris.Add(b);
        tris.Add(c);
    }

    /// <summary>
    /// 5 phương pháp vá điểm bị che khuất (Z=NaN) trên lưới Zivid 1200x1944:
    /// 1. KNN_IDW: Trung bình nghịch đảo bình phương khoảng cách (1/d²) từ tối đa 8 biên gần nhất.
    /// 2. ColorGuidedLinear: Nội suy tuyến tính 8 hướng dẫn hướng màu RGB thật tại pixel.
    /// 3. LaplacianHarmonic: Khuếch tán phương trình Laplace (∇²Z = 0) bảo toàn cạnh theo màu RGB.
    /// 4. MLS_LocalPlane: Khớp mặt phẳng cục bộ Moving Least Squares Z(u,v) = c0 + c1*du + c2*dv (WLS 3x3).
    /// 5. ThinPlateBiharmonic: Giải phương trình Biharmonic / Thin-Plate Spline (∇⁴Z = 0, stencil 13 điểm) bảo toàn độ cong C¹.
    /// </summary>
    private int FillOccludedOrganizedGrid(
        int h, int w,
        float[] gx, float[] gy, float[] gz,
        byte[] gr, byte[] gg, byte[] gb,
        bool[] valid,
        HoleFillingMethod method)
    {
        if (method == HoleFillingMethod.Raw_NoFill) return 0;

        int total = h * w;
        int maxGap = Mathf.Clamp(maxHoleGapPx, 4, 500);
        int maxDiagGap = Mathf.RoundToInt(maxGap * 0.75f);
        float sigma = Mathf.Max(5f, colorGuideSigma);
        float invTwoSigmaSq = 1f / (2f * sigma * sigma);

        // Khoảng cách bước (số pixel) tới biên hợp lệ gần nhất theo 8 hướng
        short[] dL = new short[total];
        short[] dR = new short[total];
        short[] dT = new short[total];
        short[] dB = new short[total];
        short[] dTL = new short[total];
        short[] dBR = new short[total];
        short[] dTR = new short[total];
        short[] dBL = new short[total];

        // Quét xuôi (Trái, Trên, Chéo Trên-Trái, Chéo Trên-Phải)
        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            for (int x = 0; x < w; x++)
            {
                int idx = row + x;
                if (valid[idx])
                {
                    dL[idx] = 0;
                    dT[idx] = 0;
                    dTL[idx] = 0;
                    dTR[idx] = 0;
                }
                else
                {
                    dL[idx] = (x > 0 && dL[idx - 1] >= 0 && dL[idx - 1] < maxGap) ? (short)(dL[idx - 1] + 1) : (short)-1;
                    dT[idx] = (y > 0 && dT[idx - w] >= 0 && dT[idx - w] < maxGap) ? (short)(dT[idx - w] + 1) : (short)-1;
                    dTL[idx] = (x > 0 && y > 0 && dTL[idx - w - 1] >= 0 && dTL[idx - w - 1] < maxDiagGap) ? (short)(dTL[idx - w - 1] + 1) : (short)-1;
                    dTR[idx] = (x < w - 1 && y > 0 && dTR[idx - w + 1] >= 0 && dTR[idx - w + 1] < maxDiagGap) ? (short)(dTR[idx - w + 1] + 1) : (short)-1;
                }
            }
        }

        // Quét ngược (Phải, Dưới, Chéo Dưới-Phải, Chéo Dưới-Trái)
        for (int y = h - 1; y >= 0; y--)
        {
            int row = y * w;
            for (int x = w - 1; x >= 0; x--)
            {
                int idx = row + x;
                if (valid[idx])
                {
                    dR[idx] = 0;
                    dB[idx] = 0;
                    dBR[idx] = 0;
                    dBL[idx] = 0;
                }
                else
                {
                    dR[idx] = (x < w - 1 && dR[idx + 1] >= 0 && dR[idx + 1] < maxGap) ? (short)(dR[idx + 1] + 1) : (short)-1;
                    dB[idx] = (y < h - 1 && dB[idx + w] >= 0 && dB[idx + w] < maxGap) ? (short)(dB[idx + w] + 1) : (short)-1;
                    dBR[idx] = (x < w - 1 && y < h - 1 && dBR[idx + w + 1] >= 0 && dBR[idx + w + 1] < maxDiagGap) ? (short)(dBR[idx + w + 1] + 1) : (short)-1;
                    dBL[idx] = (x > 0 && y < h - 1 && dBL[idx + w - 1] >= 0 && dBL[idx + w - 1] < maxDiagGap) ? (short)(dBL[idx + w - 1] + 1) : (short)-1;
                }
            }
        }

        List<int> filledIndices = new List<int>(32768);
        const float SQRT2 = 1.41421356f;
        bool useMlsInit = (method == HoleFillingMethod.MLS_LocalPlane || method == HoleFillingMethod.ThinPlateBiharmonic);
        bool useColorGuide = (method != HoleFillingMethod.KNN_IDW);

        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            for (int x = 0; x < w; x++)
            {
                int idx = row + x;
                if (valid[idx]) continue;

                int dl = dL[idx], dr = dR[idx];
                int dt = dT[idx], db = dB[idx];
                int dtl = dTL[idx], dbr = dBR[idx];
                int dtr = dTR[idx], dbl = dBL[idx];

                bool hasH = dl > 0 && dr > 0 && (dl + dr) <= maxGap;
                bool hasV = dt > 0 && db > 0 && (dt + db) <= maxGap;
                bool hasD1 = dtl > 0 && dbr > 0 && (dtl + dbr) <= maxDiagGap;
                bool hasD2 = dtr > 0 && dbl > 0 && (dtr + dbl) <= maxDiagGap;
                if (!hasH && !hasV && !hasD1 && !hasD2) continue;

                // 1) Nội suy tuyến tính hướng tia camera (X/Z, Y/Z) trên các trục bao kín
                float rayXSum = 0f, rayYSum = 0f, rayWSum = 0f;
                if (hasH) AccumulateRayAxis(idx - dl, idx + dr, dl, dr, 1f, gx, gy, gz, ref rayXSum, ref rayYSum, ref rayWSum);
                if (hasV) AccumulateRayAxis(idx - dt * w, idx + db * w, dt, db, 1f, gx, gy, gz, ref rayXSum, ref rayYSum, ref rayWSum);
                if (hasD1) AccumulateRayAxis(idx - dtl * (w + 1), idx + dbr * (w + 1), dtl, dbr, SQRT2, gx, gy, gz, ref rayXSum, ref rayYSum, ref rayWSum);
                if (hasD2) AccumulateRayAxis(idx - dtr * (w - 1), idx + dbl * (w - 1), dtr, dbl, SQRT2, gx, gy, gz, ref rayXSum, ref rayYSum, ref rayWSum);

                if (rayWSum <= 0f) continue;
                float rayX = rayXSum / rayWSum;
                float rayY = rayYSum / rayWSum;

                int r0 = gr[idx], g0 = gg[idx], b0 = gb[idx];
                float zNew = 0f;

                if (useMlsInit)
                {
                    // Phương pháp 4 (MLS) & Khởi tạo độ dốc cho Phương pháp 5 (Thin-Plate):
                    // Khớp mặt phẳng cục bộ Z(du, dv) = c0 + c1*du + c2*dv bằng Bình phương tối thiểu có trọng số (WLS 3x3)
                    float m00 = 0f, m01 = 0f, m02 = 0f, m11 = 0f, m12 = 0f, m22 = 0f;
                    float rhs0 = 0f, rhs1 = 0f, rhs2 = 0f;
                    float zMin = float.MaxValue, zMax = float.MinValue;
                    int sampleCount = 0;

                    if (hasH)
                    {
                        AccumulateMlsBoundaryAndRing(x - dl, y, -dl, 0, -1, 0, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                        AccumulateMlsBoundaryAndRing(x + dr, y, dr, 0, 1, 0, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                    }
                    if (hasV)
                    {
                        AccumulateMlsBoundaryAndRing(x, y - dt, 0, -dt, 0, -1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                        AccumulateMlsBoundaryAndRing(x, y + db, 0, db, 0, 1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                    }
                    if (hasD1)
                    {
                        AccumulateMlsBoundaryAndRing(x - dtl, y - dtl, -dtl, -dtl, -1, -1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                        AccumulateMlsBoundaryAndRing(x + dbr, y + dbr, dbr, dbr, 1, 1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                    }
                    if (hasD2)
                    {
                        AccumulateMlsBoundaryAndRing(x + dtr, y - dtr, dtr, -dtr, 1, -1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                        AccumulateMlsBoundaryAndRing(x - dbl, y + dbl, -dbl, dbl, -1, 1, w, h, r0, g0, b0, gz, gr, gg, gb, valid, invTwoSigmaSq,
                            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22, ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref sampleCount);
                    }

                    if (sampleCount >= 3 && SolveSymmetric3x3(m00, m01, m02, m11, m12, m22, rhs0, rhs1, rhs2, out float c0))
                    {
                        zNew = Mathf.Clamp(c0, zMin - 15f, zMax + 15f);
                    }
                    else if (m00 > 1e-9f)
                    {
                        zNew = rhs0 / m00;
                    }
                }
                else
                {
                    // Phương pháp 1 (KNN/IDW: không dùng màu, trọng số 1/d²) hoặc Phương pháp 2/3 (Color-Guided Linear: 1/d * colorGauss)
                    float zSum = 0f, zWSum = 0f;
                    if (hasH)
                    {
                        AccumulateDepthSample(idx - dl, dl, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                        AccumulateDepthSample(idx + dr, dr, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                    }
                    if (hasV)
                    {
                        AccumulateDepthSample(idx - dt * w, dt, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                        AccumulateDepthSample(idx + db * w, db, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                    }
                    if (hasD1)
                    {
                        AccumulateDepthSample(idx - dtl * (w + 1), dtl * SQRT2, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                        AccumulateDepthSample(idx + dbr * (w + 1), dbr * SQRT2, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                    }
                    if (hasD2)
                    {
                        AccumulateDepthSample(idx - dtr * (w - 1), dtr * SQRT2, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                        AccumulateDepthSample(idx + dbl * (w - 1), dbl * SQRT2, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq, useColorGuide, ref zSum, ref zWSum);
                    }
                    if (zWSum > 0f) zNew = zSum / zWSum;
                }

                if (zNew > 400f && zNew < 2500f)
                {
                    gx[idx] = rayX * zNew;
                    gy[idx] = rayY * zNew;
                    gz[idx] = zNew;
                    filledIndices.Add(idx);
                }
            }
        }

        int filledCount = filledIndices.Count;
        for (int i = 0; i < filledCount; i++)
        {
            valid[filledIndices[i]] = true;
        }

        // 3) Bước hậu xử lý theo đặc trưng từng phương pháp
        if (filledCount > 0)
        {
            int iters = Mathf.Clamp(harmonicSmoothIterations, 0, 50);
            if (method == HoleFillingMethod.LaplacianHarmonic && iters > 0)
            {
                RunLaplacianHarmonicDiffusion(h, w, gx, gy, gz, gr, gg, gb, valid, filledIndices, invTwoSigmaSq, iters);
            }
            else if (method == HoleFillingMethod.MLS_LocalPlane)
            {
                RunLaplacianHarmonicDiffusion(h, w, gx, gy, gz, gr, gg, gb, valid, filledIndices, invTwoSigmaSq, Mathf.Min(iters, 6));
            }
            else if (method == HoleFillingMethod.ThinPlateBiharmonic && iters > 0)
            {
                RunThinPlateBiharmonicDiffusion(h, w, gx, gy, gz, gr, gg, gb, valid, filledIndices, invTwoSigmaSq, Mathf.Max(iters, 24));
            }
        }

        return filledCount;
    }

    private static void RunLaplacianHarmonicDiffusion(
        int h, int w,
        float[] gx, float[] gy, float[] gz,
        byte[] gr, byte[] gg, byte[] gb,
        bool[] valid,
        List<int> filledIndices,
        float invTwoSigmaSq,
        int iterations)
    {
        int filledCount = filledIndices.Count;
        float[] origZ = new float[filledCount];
        for (int i = 0; i < filledCount; i++) origZ[i] = gz[filledIndices[i]];

        int[] offsets = { -1, 1, -w, w, -w - 1, -w + 1, w - 1, w + 1 };
        float[] spatialW = { 1f, 1f, 1f, 1f, 0.7071f, 0.7071f, 0.7071f, 0.7071f };

        for (int iter = 0; iter < iterations; iter++)
        {
            for (int i = 0; i < filledCount; i++)
            {
                int idx = filledIndices[i];
                int y = idx / w;
                int x = idx - y * w;
                if (x <= 0 || x >= w - 1 || y <= 0 || y >= h - 1) continue;

                float centerZ = gz[idx];
                int r0 = gr[idx], g0 = gg[idx], b0 = gb[idx];
                float sum = centerZ * 0.35f;
                float wSum = 0.35f;

                for (int k = 0; k < 8; k++)
                {
                    int nIdx = idx + offsets[k];
                    if (!valid[nIdx]) continue;
                    float nz = gz[nIdx];
                    if (Mathf.Abs(nz - centerZ) > 35f) continue;

                    float dr = r0 - gr[nIdx];
                    float dg = g0 - gg[nIdx];
                    float db = b0 - gb[nIdx];
                    float colorW = Mathf.Exp(-(dr * dr + dg * dg + db * db) * invTwoSigmaSq) + 0.02f;
                    float weight = spatialW[k] * colorW;
                    sum += weight * nz;
                    wSum += weight;
                }

                gz[idx] = sum / wSum;
            }
        }

        RescaleRaysAfterDepthUpdate(gx, gy, gz, filledIndices, origZ);
    }

    /// <summary>
    /// Phương pháp 5: Giải phương trình Biharmonic / Thin-Plate Spline rời rạc (∇⁴Z = 0) bằng stencil 13 điểm:
    /// Z* = (8*sum(4-kề) - 2*sum(4-chéo) - sum(4-cách2)) / 20.
    /// Bảo toàn độ cong (C¹) trên bề mặt nếp gấp vải mềm; tự fallback về Harmonic ở sát ranh giới nhảy bậc màu/độ sâu.
    /// </summary>
    private static void RunThinPlateBiharmonicDiffusion(
        int h, int w,
        float[] gx, float[] gy, float[] gz,
        byte[] gr, byte[] gg, byte[] gb,
        bool[] valid,
        List<int> filledIndices,
        float invTwoSigmaSq,
        int iterations)
    {
        int filledCount = filledIndices.Count;
        float[] origZ = new float[filledCount];
        for (int i = 0; i < filledCount; i++) origZ[i] = gz[filledIndices[i]];

        int w2 = 2 * w;
        int[] offsets8 = { -1, 1, -w, w, -w - 1, -w + 1, w - 1, w + 1 };
        float[] spatialW8 = { 1f, 1f, 1f, 1f, 0.7071f, 0.7071f, 0.7071f, 0.7071f };

        for (int iter = 0; iter < iterations; iter++)
        {
            for (int i = 0; i < filledCount; i++)
            {
                int idx = filledIndices[i];
                int y = idx / w;
                int x = idx - y * w;
                if (x <= 1 || x >= w - 2 || y <= 1 || y >= h - 2) continue;

                float centerZ = gz[idx];
                int r0 = gr[idx], g0 = gg[idx], b0 = gb[idx];

                // Kiểm tra 12 điểm xung quanh stencil 13 điểm có cùng bề mặt (không cắt qua mép bàn) không
                int iL = idx - 1, iR = idx + 1, iT = idx - w, iB = idx + w;
                int iTL = idx - w - 1, iTR = idx - w + 1, iBL = idx + w - 1, iBR = idx + w + 1;
                int iL2 = idx - 2, iR2 = idx + 2, iT2 = idx - w2, iB2 = idx + w2;

                bool stencilSafe =
                    valid[iL] && valid[iR] && valid[iT] && valid[iB] &&
                    valid[iTL] && valid[iTR] && valid[iBL] && valid[iBR] &&
                    valid[iL2] && valid[iR2] && valid[iT2] && valid[iB2];

                if (stencilSafe)
                {
                    float zL = gz[iL], zR = gz[iR], zT = gz[iT], zB = gz[iB];
                    float zTL = gz[iTL], zTR = gz[iTR], zBL = gz[iBL], zBR = gz[iBR];
                    float zL2 = gz[iL2], zR2 = gz[iR2], zT2 = gz[iT2], zB2 = gz[iB2];

                    float minN = Mathf.Min(Mathf.Min(zL, zR), Mathf.Min(zT, zB));
                    float maxN = Mathf.Max(Mathf.Max(zL, zR), Mathf.Max(zT, zB));
                    float maxSpan = Mathf.Max(
                        Mathf.Max(Mathf.Abs(zL - centerZ), Mathf.Abs(zR - centerZ)),
                        Mathf.Max(Mathf.Abs(zT - centerZ), Mathf.Abs(zB - centerZ)));
                    float maxSpan2 = Mathf.Max(
                        Mathf.Max(Mathf.Abs(zL2 - centerZ), Mathf.Abs(zR2 - centerZ)),
                        Mathf.Max(Mathf.Abs(zT2 - centerZ), Mathf.Abs(zB2 - centerZ)));

                    if (maxSpan <= 25f && maxSpan2 <= 35f &&
                        IsSimilarColor(r0, g0, b0, gr[iL], gg[iL], gb[iL], invTwoSigmaSq) &&
                        IsSimilarColor(r0, g0, b0, gr[iR], gg[iR], gb[iR], invTwoSigmaSq) &&
                        IsSimilarColor(r0, g0, b0, gr[iT], gg[iT], gb[iT], invTwoSigmaSq) &&
                        IsSimilarColor(r0, g0, b0, gr[iB], gg[iB], gb[iB], invTwoSigmaSq))
                    {
                        float zBiharmonic = (8f * (zL + zR + zT + zB)
                                             - 2f * (zTL + zTR + zBL + zBR)
                                             - (zL2 + zR2 + zT2 + zB2)) * 0.05f;
                        // Cho phép uốn cong nhẹ ±6mm vượt min/max lân cận để giữ độ cong tự nhiên của ống quần nhưng không phân kỳ
                        zBiharmonic = Mathf.Clamp(zBiharmonic, minN - 6f, maxN + 6f);
                        gz[idx] = Mathf.Lerp(centerZ, zBiharmonic, 0.55f);
                        continue;
                    }
                }

                // Fallback sát ranh giới: khuếch tán Harmonic có trọng số màu RGB
                float sum = centerZ * 0.4f;
                float wSum = 0.4f;
                for (int k = 0; k < 8; k++)
                {
                    int nIdx = idx + offsets8[k];
                    if (!valid[nIdx]) continue;
                    float nz = gz[nIdx];
                    if (Mathf.Abs(nz - centerZ) > 35f) continue;

                    float dr = r0 - gr[nIdx];
                    float dg = g0 - gg[nIdx];
                    float db = b0 - gb[nIdx];
                    float colorW = Mathf.Exp(-(dr * dr + dg * dg + db * db) * invTwoSigmaSq) + 0.02f;
                    float weight = spatialW8[k] * colorW;
                    sum += weight * nz;
                    wSum += weight;
                }
                gz[idx] = sum / wSum;
            }
        }

        RescaleRaysAfterDepthUpdate(gx, gy, gz, filledIndices, origZ);
    }

    private static bool IsSimilarColor(int r0, int g0, int b0, byte r1, byte g1, byte b1, float invTwoSigmaSq)
    {
        float dr = r0 - r1;
        float dg = g0 - g1;
        float db = b0 - b1;
        return (dr * dr + dg * dg + db * db) * invTwoSigmaSq <= 3.0f;
    }

    private static void RescaleRaysAfterDepthUpdate(
        float[] gx, float[] gy, float[] gz,
        List<int> filledIndices, float[] origZ)
    {
        int filledCount = filledIndices.Count;
        for (int i = 0; i < filledCount; i++)
        {
            int idx = filledIndices[i];
            float oldZ = origZ[i];
            float newZ = gz[idx];
            if (oldZ > 1f && newZ > 400f && newZ < 2500f)
            {
                float scale = newZ / oldZ;
                gx[idx] *= scale;
                gy[idx] *= scale;
            }
        }
    }

    private static void AccumulateMlsBoundaryAndRing(
        int bx, int by, float du, float dv, int stepX, int stepY,
        int w, int h, int r0, int g0, int b0,
        float[] gz, byte[] gr, byte[] gg, byte[] gb, bool[] valid,
        float invTwoSigmaSq,
        ref float m00, ref float m01, ref float m02,
        ref float m11, ref float m12, ref float m22,
        ref float rhs0, ref float rhs1, ref float rhs2,
        ref float zMin, ref float zMax, ref int count)
    {
        int bIdx = by * w + bx;
        AddMlsPoint(bIdx, du, dv, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq,
            ref m00, ref m01, ref m02, ref m11, ref m12, ref m22,
            ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref count);

        // Lấy thêm 1 điểm sâu hơn phía sau biên (ring-2) để ước lượng chính xác độ dốc bề mặt vải
        int bx2 = bx + stepX * 2;
        int by2 = by + stepY * 2;
        if (bx2 >= 0 && bx2 < w && by2 >= 0 && by2 < h)
        {
            int bIdx2 = by2 * w + bx2;
            if (valid[bIdx2] && Mathf.Abs(gz[bIdx2] - gz[bIdx]) <= 20f)
            {
                AddMlsPoint(bIdx2, du + stepX * 2, dv + stepY * 2, r0, g0, b0, gz, gr, gg, gb, invTwoSigmaSq,
                    ref m00, ref m01, ref m02, ref m11, ref m12, ref m22,
                    ref rhs0, ref rhs1, ref rhs2, ref zMin, ref zMax, ref count);
            }
        }
    }

    private static void AddMlsPoint(
        int nIdx, float du, float dv,
        int r0, int g0, int b0,
        float[] gz, byte[] gr, byte[] gg, byte[] gb,
        float invTwoSigmaSq,
        ref float m00, ref float m01, ref float m02,
        ref float m11, ref float m12, ref float m22,
        ref float rhs0, ref float rhs1, ref float rhs2,
        ref float zMin, ref float zMax, ref int count)
    {
        float dist = Mathf.Sqrt(du * du + dv * dv);
        float dr = r0 - gr[nIdx];
        float dg = g0 - gg[nIdx];
        float db = b0 - gb[nIdx];
        float colorW = Mathf.Exp(-(dr * dr + dg * dg + db * db) * invTwoSigmaSq) + 1e-5f;
        float wgt = colorW / (dist + 0.5f);
        float z = gz[nIdx];

        m00 += wgt;
        m01 += wgt * du;
        m02 += wgt * dv;
        m11 += wgt * du * du;
        m12 += wgt * du * dv;
        m22 += wgt * dv * dv;
        rhs0 += wgt * z;
        rhs1 += wgt * du * z;
        rhs2 += wgt * dv * z;

        if (z < zMin) zMin = z;
        if (z > zMax) zMax = z;
        count++;
    }

    private static bool SolveSymmetric3x3(
        float a00, float a01, float a02,
        float a11, float a12, float a22,
        float b0, float b1, float b2,
        out float x0)
    {
        // Thêm điều chuẩn Tikhonov nhỏ tránh ma trận suy biến khi các điểm biên gần thẳng hàng
        float reg = Mathf.Max(1e-5f, a00 * 1e-4f);
        a00 += reg;
        a11 += reg;
        a22 += reg;

        float c00 = a11 * a22 - a12 * a12;
        float c01 = -(a01 * a22 - a12 * a02);
        float c02 = a01 * a12 - a11 * a02;
        float det = a00 * c00 + a01 * c01 + a02 * c02;
        if (Mathf.Abs(det) < 1e-10f)
        {
            x0 = 0f;
            return false;
        }
        x0 = (c00 * b0 + c01 * b1 + c02 * b2) / det;
        return !float.IsNaN(x0) && !float.IsInfinity(x0);
    }

    private static void AccumulateRayAxis(
        int aIdx, int bIdx, float distA, float distB, float stepScale,
        float[] gx, float[] gy, float[] gz,
        ref float rayXSum, ref float rayYSum, ref float rayWSum)
    {
        float spanSteps = Mathf.Max(1f, distA + distB);
        float invZa = 1f / gz[aIdx];
        float invZb = 1f / gz[bIdx];
        float t = distA / spanSteps;
        float wAxis = 1f / (spanSteps * stepScale);
        rayXSum += wAxis * (gx[aIdx] * invZa * (1f - t) + gx[bIdx] * invZb * t);
        rayYSum += wAxis * (gy[aIdx] * invZa * (1f - t) + gy[bIdx] * invZb * t);
        rayWSum += wAxis;
    }

    private static void AccumulateDepthSample(
        int neighborIdx, float pixelDist,
        int r0, int g0, int b0,
        float[] gz, byte[] gr, byte[] gg, byte[] gb,
        float invTwoSigmaSq,
        bool useColorGuide,
        ref float zSum, ref float wSum)
    {
        float w;
        if (useColorGuide)
        {
            float dr = r0 - gr[neighborIdx];
            float dg = g0 - gg[neighborIdx];
            float db = b0 - gb[neighborIdx];
            float colorDistSq = dr * dr + dg * dg + db * db;
            float colorWeight = Mathf.Exp(-colorDistSq * invTwoSigmaSq) + 1e-5f;
            w = colorWeight / (pixelDist + 0.5f);
        }
        else
        {
            // KNN / IDW thuần không gian: trọng số nghịch đảo bình phương khoảng cách 1 / (d + 0.5)²
            float denom = pixelDist + 0.5f;
            w = 1f / (denom * denom);
        }
        zSum += w * gz[neighborIdx];
        wSum += w;
    }

    private void CreateSurfaceChunkObject(List<Vector3> verts, List<Color32> colors, List<int> tris, int index)
    {
        GameObject chunk = new GameObject($"CloudChunk_{index}");
        chunk.transform.SetParent(this.transform, false);
        chunk.transform.localPosition = Vector3.zero;
        chunk.transform.localRotation = Quaternion.identity;
        chunk.transform.localScale = Vector3.one;

        MeshFilter mf = chunk.AddComponent<MeshFilter>();
        MeshRenderer mr = chunk.AddComponent<MeshRenderer>();
        mr.sharedMaterial = pointCloudMaterial;

        Vector3[] vertArray = verts.ToArray();
        Color32[] colorArray = colors.ToArray();
        Color32[] origColorArray = new Color32[colorArray.Length];
        Array.Copy(colorArray, origColorArray, colorArray.Length);

        Mesh mesh = new Mesh();
        mesh.name = $"SurfaceChunkMesh_{index}";
        mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        mesh.MarkDynamic();
        mesh.SetVertices(vertArray);
        mesh.SetColors(colorArray);
        mesh.SetTriangles(tris, 0);
        mesh.RecalculateBounds();

        mf.sharedMesh = mesh;
        chunkObjects.Add(chunk);
        chunkDataList.Add(new ChunkData
        {
            gameObject = chunk,
            mesh = mesh,
            vertices = vertArray,
            colors = colorArray,
            originalColors = origColorArray,
            dirty = false,
            hasPaint = false
        });
    }

    private void CreateChunkObject(List<Vector3> verts, List<Color32> colors, int index)
    {
        GameObject chunk = new GameObject($"CloudChunk_{index}");
        chunk.transform.SetParent(this.transform, false);
        chunk.transform.localPosition = Vector3.zero;
        chunk.transform.localRotation = Quaternion.identity;
        chunk.transform.localScale = Vector3.one;

        MeshFilter mf = chunk.AddComponent<MeshFilter>();
        MeshRenderer mr = chunk.AddComponent<MeshRenderer>();
        mr.sharedMaterial = pointCloudMaterial;

        Vector3[] vertArray = verts.ToArray();
        Color32[] colorArray = colors.ToArray();
        Color32[] origColorArray = new Color32[colorArray.Length];
        Array.Copy(colorArray, origColorArray, colorArray.Length);

        Mesh mesh = new Mesh();
        mesh.name = $"ChunkMesh_{index}";
        mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        mesh.MarkDynamic();
        mesh.SetVertices(vertArray);
        mesh.SetColors(colorArray);

        int[] indices = new int[vertArray.Length];
        for (int i = 0; i < vertArray.Length; i++) indices[i] = i;
        mesh.SetIndices(indices, MeshTopology.Points, 0);

        mf.sharedMesh = mesh;
        chunkObjects.Add(chunk);
        chunkDataList.Add(new ChunkData
        {
            gameObject = chunk,
            mesh = mesh,
            vertices = vertArray,
            colors = colorArray,
            originalColors = origColorArray,
            dirty = false,
            hasPaint = false
        });
    }

    private byte[][] chunkPaintWeights;

    private void BuildSpatialIndex()
    {
        spatialIndexReady = false;
        int totalPoints = 0;
        float minX = float.MaxValue, maxX = float.MinValue;
        float minZ = float.MaxValue, maxZ = float.MinValue;

        chunkPaintWeights = new byte[chunkDataList.Count][];
        for (int c = 0; c < chunkDataList.Count; c++)
        {
            Vector3[] verts = chunkDataList[c].vertices;
            chunkPaintWeights[c] = new byte[verts.Length];
            totalPoints += verts.Length;
            for (int i = 0; i < verts.Length; i++)
            {
                Vector3 v = verts[i];
                if (v.x < minX) minX = v.x;
                if (v.x > maxX) maxX = v.x;
                if (v.z < minZ) minZ = v.z;
                if (v.z > maxZ) maxZ = v.z;
            }
        }

        if (totalPoints == 0) return;

        float cellSize = Mathf.Max(0.004f, spatialCellSize);
        float spanX = Mathf.Max(0.01f, maxX - minX);
        float spanZ = Mathf.Max(0.01f, maxZ - minZ);
        while (spanX / cellSize > 512f || spanZ / cellSize > 512f)
        {
            cellSize *= 1.5f;
        }

        gridMinX = minX;
        gridMinZ = minZ;
        gridInvCellSize = 1f / cellSize;
        gridCols = Mathf.Clamp(Mathf.CeilToInt(spanX * gridInvCellSize) + 1, 1, 513);
        gridRows = Mathf.Clamp(Mathf.CeilToInt(spanZ * gridInvCellSize) + 1, 1, 513);

        int numCells = gridCols * gridRows;
        cellCount = new int[numCells];
        cellStart = new int[numCells];

        for (int c = 0; c < chunkDataList.Count; c++)
        {
            Vector3[] verts = chunkDataList[c].vertices;
            for (int i = 0; i < verts.Length; i++)
            {
                int cx = Mathf.Clamp((int)((verts[i].x - gridMinX) * gridInvCellSize), 0, gridCols - 1);
                int cz = Mathf.Clamp((int)((verts[i].z - gridMinZ) * gridInvCellSize), 0, gridRows - 1);
                cellCount[cz * gridCols + cx]++;
            }
        }

        int running = 0;
        for (int cell = 0; cell < numCells; cell++)
        {
            cellStart[cell] = running;
            running += cellCount[cell];
        }

        gridChunkIdx = new short[totalPoints];
        gridVertIdx = new int[totalPoints];
        int[] writeCursor = new int[numCells];
        Array.Copy(cellStart, writeCursor, numCells);

        for (int c = 0; c < chunkDataList.Count; c++)
        {
            short chunkShort = (short)c;
            Vector3[] verts = chunkDataList[c].vertices;
            for (int i = 0; i < verts.Length; i++)
            {
                int cx = Mathf.Clamp((int)((verts[i].x - gridMinX) * gridInvCellSize), 0, gridCols - 1);
                int cz = Mathf.Clamp((int)((verts[i].z - gridMinZ) * gridInvCellSize), 0, gridRows - 1);
                int slot = writeCursor[cz * gridCols + cx]++;
                gridChunkIdx[slot] = chunkShort;
                gridVertIdx[slot] = i;
            }
        }

        spatialIndexReady = true;
    }

    /// <summary>
    /// Phun sơn đổi màu trực tiếp lên các điểm Point Cloud dọc theo đoạn thẳng worldStart -> worldEnd.
    /// Giúp vệt sơn dính chặt lên bề mặt 3D, nhìn rõ hoàn chỉnh ở mọi góc camera (360°).
    /// </summary>
    public int PaintSpraySegment(
        Vector3 worldStart,
        Vector3 worldEnd,
        Color32 paintColor,
        float radiusMeters = 0.0055f,
        float verticalToleranceMeters = 0.009f,
        float blendStrength = 0.95f)
    {
        if (!spatialIndexReady || chunkDataList.Count == 0) return 0;

        Vector3 a = transform.InverseTransformPoint(worldStart);
        Vector3 b = transform.InverseTransformPoint(worldEnd);
        float scaleXZ = Mathf.Max(0.0001f, (Mathf.Abs(transform.lossyScale.x) + Mathf.Abs(transform.lossyScale.z)) * 0.5f);
        float scaleY = Mathf.Max(0.0001f, Mathf.Abs(transform.lossyScale.y));

        float rLocal = Mathf.Max(0.001f, radiusMeters / scaleXZ);
        float rLocalSq = rLocal * rLocal;
        float coreR = rLocal * 0.65f;
        float featherSpan = Mathf.Max(1e-5f, rLocal - coreR);
        // Tight vertical capsule tolerance prevents red paint from bleeding down steep vertical side cliffs
        float yTolLocal = Mathf.Clamp(verticalToleranceMeters / scaleY, rLocal * 1.4f, 0.012f / scaleY);

        float minX = Mathf.Min(a.x, b.x) - rLocal;
        float maxX = Mathf.Max(a.x, b.x) + rLocal;
        float minZ = Mathf.Min(a.z, b.z) - rLocal;
        float maxZ = Mathf.Max(a.z, b.z) + rLocal;

        int cx0 = Mathf.Clamp(Mathf.FloorToInt((minX - gridMinX) * gridInvCellSize), 0, gridCols - 1);
        int cx1 = Mathf.Clamp(Mathf.FloorToInt((maxX - gridMinX) * gridInvCellSize), 0, gridCols - 1);
        int cz0 = Mathf.Clamp(Mathf.FloorToInt((minZ - gridMinZ) * gridInvCellSize), 0, gridRows - 1);
        int cz1 = Mathf.Clamp(Mathf.FloorToInt((maxZ - gridMinZ) * gridInvCellSize), 0, gridRows - 1);

        float abX = b.x - a.x;
        float abY = b.y - a.y;
        float abZ = b.z - a.z;
        float abLenSqXZ = abX * abX + abZ * abZ;

        int painted = 0;
        for (int cz = cz0; cz <= cz1; cz++)
        {
            int rowBase = cz * gridCols;
            for (int cx = cx0; cx <= cx1; cx++)
            {
                int cell = rowBase + cx;
                int start = cellStart[cell];
                int end = start + cellCount[cell];

                for (int slot = start; slot < end; slot++)
                {
                    int cIdx = gridChunkIdx[slot];
                    int vIdx = gridVertIdx[slot];
                    ChunkData chunk = chunkDataList[cIdx];
                    Vector3 p = chunk.vertices[vIdx];

                    float abLenSq3D = abLenSqXZ + abY * abY;
                    float t = abLenSq3D > 1e-10f
                        ? Mathf.Clamp01(((p.x - a.x) * abX + (p.y - a.y) * abY + (p.z - a.z) * abZ) / abLenSq3D)
                        : 0f;

                    float closestX = a.x + t * abX;
                    float closestY = a.y + t * abY;
                    float closestZ = a.z + t * abZ;

                    float dy = p.y - closestY;
                    if (Mathf.Abs(dy) > yTolLocal) continue;

                    float dx = p.x - closestX;
                    float dz = p.z - closestZ;
                    float dyWeighted = dy * (rLocal / Mathf.Max(yTolLocal, 1e-5f));
                    float distSq = dx * dx + dz * dz + dyWeighted * dyWeighted;
                    if (distSq > rLocalSq) continue;

                    float alpha = blendStrength;
                    if (distSq > coreR * coreR)
                    {
                        float dist = Mathf.Sqrt(distSq);
                        float edgeT = 1f - (dist - coreR) / featherSpan;
                        alpha = blendStrength * Mathf.Lerp(0.25f, 1f, edgeT);
                    }

                    byte targetWeight = (byte)Mathf.Clamp(Mathf.RoundToInt(alpha * 255f), 1, 255);
                    if (targetWeight > chunkPaintWeights[cIdx][vIdx])
                    {
                        chunkPaintWeights[cIdx][vIdx] = targetWeight;
                        chunk.colors[vIdx] = Color32.Lerp(chunk.originalColors[vIdx], paintColor, targetWeight / 255f);
                        chunk.dirty = true;
                        chunk.hasPaint = true;
                        painted++;
                    }
                }
            }
        }

        if (painted > 0)
        {
            FlushDirtyPaintedChunks();
        }
        return painted;
    }

    private void FlushDirtyPaintedChunks()
    {
        for (int c = 0; c < chunkDataList.Count; c++)
        {
            ChunkData chunk = chunkDataList[c];
            if (chunk.dirty && chunk.mesh != null)
            {
                chunk.mesh.SetColors(chunk.colors);
                chunk.dirty = false;
            }
        }
    }

    /// <summary>
    /// Xóa toàn bộ lớp sơn đã phun trên Point Cloud, khôi phục 100% màu RGB gốc của quần.
    /// </summary>
    public void ResetPaintedColors()
    {
        for (int c = 0; c < chunkDataList.Count; c++)
        {
            ChunkData chunk = chunkDataList[c];
            if (!chunk.hasPaint) continue;
            Array.Copy(chunk.originalColors, chunk.colors, chunk.originalColors.Length);
            if (chunkPaintWeights != null && c < chunkPaintWeights.Length && chunkPaintWeights[c] != null)
            {
                Array.Clear(chunkPaintWeights[c], 0, chunkPaintWeights[c].Length);
            }
            if (chunk.mesh != null)
            {
                chunk.mesh.SetColors(chunk.colors);
            }
            chunk.dirty = false;
            chunk.hasPaint = false;
        }
    }

    private void ClearExistingChunks()
    {
        // Xóa các chunk cũ trong hierarchy
        for (int i = transform.childCount - 1; i >= 0; i--)
        {
            Transform child = transform.GetChild(i);
            if (child.name.StartsWith("CloudChunk_"))
            {
                if (Application.isPlaying) Destroy(child.gameObject);
                else DestroyImmediate(child.gameObject);
            }
        }
        chunkObjects.Clear();
        chunkDataList.Clear();
        chunkPaintWeights = null;
        spatialIndexReady = false;
    }

    private string ReadLineASCII(Stream stream)
    {
        List<byte> bytes = new List<byte>();
        int b;
        while ((b = stream.ReadByte()) != -1)
        {
            if (b == '\n') break;
            if (b != '\r') bytes.Add((byte)b);
        }
        if (bytes.Count == 0 && b == -1) return null;
        return System.Text.Encoding.ASCII.GetString(bytes.ToArray());
    }
}
