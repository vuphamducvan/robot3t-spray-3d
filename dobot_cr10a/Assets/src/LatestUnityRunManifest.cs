using System;
using System.IO;
using UnityEngine;

[Serializable]
public class LatestUnityRunData
{
    public string schema;
    public string created_at;
    public string sample_id;
    public string source_ply;
    public string trajectory_csv;
    public string validation_report;
    public int point_count;
    public int segment_count;
    public bool simulation_playback_allowed;
    public bool physical_robot_execution_allowed;
}

public static class LatestUnityRunManifest
{
    public const string ExpectedSchema = "robot3t-unity-run-v1";

    public static string ManifestPath()
    {
        return Path.GetFullPath(Path.Combine(
            Application.dataPath, "..", "..", "output_spray_plans", "latest_unity_run.json"));
    }

    public static bool TryLoad(out LatestUnityRunData data, out string error)
    {
        data = null;
        error = null;
        string path = ManifestPath();
        if (!File.Exists(path)) return false;
        try
        {
            data = JsonUtility.FromJson<LatestUnityRunData>(File.ReadAllText(path));
            if (data == null || data.schema != ExpectedSchema)
                throw new InvalidDataException("Sai schema latest_unity_run.json");
            if (!data.simulation_playback_allowed)
                throw new InvalidDataException("Run chưa vượt qua kiểm tra mô phỏng");
            if (string.IsNullOrWhiteSpace(data.sample_id))
                throw new InvalidDataException("Run không có sample_id");
            if (!File.Exists(data.source_ply))
                throw new FileNotFoundException("Không tìm thấy PLY của mẫu đã chọn", data.source_ply);
            if (!File.Exists(data.trajectory_csv))
                throw new FileNotFoundException("Không tìm thấy trajectory của mẫu đã chọn", data.trajectory_csv);
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            data = null;
            return true; // Manifest exists but is invalid; callers must block old data.
        }
    }
}

[Serializable]
public class BenchmarkMethodMetrics
{
    public string method_key;
    public string display_name;
    public float e_geo_mean_mm;
    public float e_geo_std_mm;
    public float e_geo_p95_mm;
    public float e_geo_hausdorff_mm;
    public float e_d_mean_mm;
    public float e_theta_mean_deg;
    public float e_t_rms_percent;
    public float coverage_percent;
    public float overspray_percent;
    public float r_drop_mm;
    public float v_cv_percent;
    public float t_gen_s;
    public float t_cycle_s;
    public float feasible_percent;
    public float ik_pass_percent;
    public float min_table_clearance_mm;
    public float min_jacobian_sigma;
    public float decision_score_100;
    public bool hard_gates_passed;
}

[Serializable]
public class BenchmarkSummaryData
{
    public string schema;
    public string created_at;
    public string dataset_split;
    public int sample_count;
    public string reference_sample;
    public float standoff_mm;
    public float max_tilt_deg;
    public float sigma_mm;
    public float spacing_mm;
    public float mean_yolo_landmark_error_3d_mm;
    public string winner_method;
    public string winner_display_name;
    public bool rank_stable_under_10pct_shift;
    public BenchmarkMethodMetrics[] methods;
}

public static class BenchmarkReportLoader
{
    public static string ReportPath()
    {
        return Path.GetFullPath(Path.Combine(
            Application.dataPath, "..", "..", "output_spray_plans", "benchmark_p1_p3_p4", "benchmark_summary.json"));
    }

    public static bool TryLoad(out BenchmarkSummaryData data, out string error)
    {
        data = null;
        error = null;
        string path = ReportPath();
        if (!File.Exists(path)) return false;
        try
        {
            data = JsonUtility.FromJson<BenchmarkSummaryData>(File.ReadAllText(path));
            if (data == null || data.methods == null || data.methods.Length == 0)
                throw new InvalidDataException("benchmark_summary.json chưa có dữ liệu methods");
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            data = null;
            return false;
        }
    }
}

[Serializable]
public class ZividCaptureData
{
    public string schema;
    public string created_at;
    public string status;
    public string mode;
    public string camera_model;
    public string camera_serial;
    public string ply_path;
    public string zdf_path;
    public string sample_id;
    public string message;
    public bool auto_planned;
    public string planned_method;
    public string landmark_source;
    public string trajectory_csv;
    public int point_count;
    public int segment_count;
    public float standoff_mm;
    public float registration_rmse_mm;
}

[Serializable]
public class UnityShowcaseManifest
{
    public string schema;
    public string sample_id;
    public string source_ply;
    public float standoff_mm;
    public float max_tilt_deg;
    public string p1_csv;
    public string p3_csv;
    public string p4_csv;
    public string p3_p4_csv;

    public static string ManifestPath()
    {
        return Path.GetFullPath(Path.Combine(
            Application.dataPath, "..", "..", "output_spray_plans", "benchmark_p1_p3_p4", "unity_traces", "showcase_manifest.json"));
    }

    public static bool TryLoad(out UnityShowcaseManifest data)
    {
        data = null;
        string path = ManifestPath();
        if (!File.Exists(path)) return false;
        try
        {
            data = JsonUtility.FromJson<UnityShowcaseManifest>(File.ReadAllText(path));
            return data != null && !string.IsNullOrEmpty(data.source_ply);
        }
        catch
        {
            data = null;
            return false;
        }
    }
}
