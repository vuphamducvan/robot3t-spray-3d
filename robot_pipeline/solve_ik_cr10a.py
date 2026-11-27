import os
import sys
import math
import re
import numpy as np
import csv
import argparse
import json
from pathlib import Path
try:
    from .coordinate_frames import (
        apply_points, apply_normals, unity_scene_transform_mm, unity_transform_id,
    )
except ImportError:  # Cho phép chạy trực tiếp file này bằng Python.
    from coordinate_frames import (
        apply_points, apply_normals, unity_scene_transform_mm, unity_transform_id,
    )

if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass


def transform_matrix(position, quaternion, scale):
    """Unity-style TRS matrix using position (m), xyzw quaternion, and scale."""
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation @ np.diag(scale)
    matrix[:3, 3] = position
    return matrix

class DobotCR10AKinematics:
    """
    Mô hình động học thuận (Forward Kinematics) và động học nghịch (Inverse Kinematics)
    cho cánh tay robot công nghiệp 6 bậc tự do Dobot CR10A.
    Kích thước chuẩn từ Dobot CR A Series User Guide (Figure 5.13):
      - d1 = 176.5 mm  (Đế -> Khớp 2)
      - a2 = 607.0 mm  (Khớp 2 -> Khớp 3)
      - a3 = 568.0 mm  (Khớp 3 -> Khớp 4)
      - d4 = 125.0 mm  (Offset Khớp 4 -> Khớp 5)
      - d5 = 125.0 mm  (Offset Khớp 5 -> Khớp 6)
      - d6 = 111.3 mm  (Khớp 6 -> GameObject axis6)
      - tool_length = 100 mm (axis6 -> GameObject tcp theo trục Z cục bộ)
    """

    def __init__(self, tool_length_mm=100.0, scene_chain=None):
        # Kích thước hình học theo milimet
        self.d1 = 176.5
        self.a2 = 607.0
        self.a3 = 568.0
        self.d4 = 125.0
        self.d5 = 125.0
        self.d6 = 111.3
        self.tool_length = float(tool_length_mm)  # Translation từ axis6 đến TCP
        self.scene_chain = scene_chain

        # Giới hạn góc khớp (rad)
        self.joint_limits = [
            (-math.pi, math.pi),           # J1: +-180 deg
            (-math.pi, math.pi),           # J2: +-180 deg
            (-math.radians(160), math.radians(160)), # J3: +-160 deg
            (-math.pi, math.pi),           # J4: +-180 deg
            (-math.pi, math.pi),           # J5: +-180 deg
            (-math.pi, math.pi)            # J6: +-180 deg
        ]

    def dh_matrix(self, alpha, a, d, theta):
        """Ma trận biến đổi Denavit-Hartenberg tiêu chuẩn."""
        ct = math.cos(theta)
        st = math.sin(theta)
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0,        sa,       ca,      d],
            [0,         0,        0,      1]
        ], dtype=np.float64)

    def forward_kinematics(self, q):
        """
        FK cho TCP. Khi có scene_chain, dùng đúng Hierarchy Unity làm mô hình hình học.
        """
        if self.scene_chain is not None:
            T = np.eye(4, dtype=np.float64)
            for i, (position, initial_rotation, scale) in enumerate(self.scene_chain['joints']):
                T = T @ transform_matrix(position, initial_rotation, scale)
                angle = self.scene_chain['direction'] * q[i]
                c, s = math.cos(angle), math.sin(angle)
                joint_rotation = np.eye(4, dtype=np.float64)
                joint_rotation[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                T = T @ joint_rotation
            T = T @ transform_matrix(*self.scene_chain['flange'])
            T = T @ transform_matrix(*self.scene_chain['tcp'])
            result = T.copy()
            result[:3, 3] *= 1000.0
            return result[:3, 3], result[:3, :3], result

        # Bảng DH chuẩn đang dùng trong Unity và tài liệu của dự án:
        # [alpha, a, d, theta_offset]. q là góc trục Axis 0..5;
        # theta2 = q2 - 90 deg, theta4 = q4 + 90 deg.
        dh_params = [
            (-math.pi / 2,    0.0,      self.d1,  0.0),
            (0.0,         self.a2,       193.0, -math.pi / 2),
            (0.0,         self.a3,      -127.0,  0.0),
            (math.pi / 2,     0.0,      self.d4,  math.pi / 2),
            (-math.pi / 2,    0.0,      self.d5,  0.0),
            (0.0,             0.0, self.d6, 0.0)
        ]

        T = np.eye(4, dtype=np.float64)
        for i in range(6):
            alpha, a, d, th_offset = dh_params[i]
            T_i = self.dh_matrix(alpha, a, d, q[i] + th_offset)
            T = T @ T_i

        # GameObject tcp là child của axis6: localPosition=(0,0,0.1)m,
        # localRotation=Euler(0,-90,0). Compose that fixed transform once.
        tcp_offset = np.eye(4, dtype=np.float64)
        tcp_offset[:3, :3] = np.array([
            [0.0, 0.0, -1.0],
            [0.0, 1.0,  0.0],
            [1.0, 0.0,  0.0]
        ], dtype=np.float64)
        tcp_offset[2, 3] = self.tool_length
        T = T @ tcp_offset

        pos = T[:3, 3]
        R = T[:3, :3]
        return pos, R, T

    def joint_positions_mm(self, q):
        """Trả về vị trí 3D (mm, robot Global) của các khớp J1..J6, mặt bích và TCP để kiểm tra va chạm bàn."""
        positions = []
        if self.scene_chain is not None:
            T = np.eye(4, dtype=np.float64)
            for i, (position, initial_rotation, scale) in enumerate(self.scene_chain['joints']):
                T = T @ transform_matrix(position, initial_rotation, scale)
                angle = self.scene_chain['direction'] * q[i]
                c, s = math.cos(angle), math.sin(angle)
                joint_rotation = np.eye(4, dtype=np.float64)
                joint_rotation[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                T = T @ joint_rotation
                positions.append(T[:3, 3] * 1000.0)
            T = T @ transform_matrix(*self.scene_chain['flange'])
            positions.append(T[:3, 3] * 1000.0)
            T = T @ transform_matrix(*self.scene_chain['tcp'])
            positions.append(T[:3, 3] * 1000.0)
            return np.asarray(positions, dtype=np.float64)

        p_tcp, _, _ = self.forward_kinematics(q)
        return np.asarray([p_tcp], dtype=np.float64)

    def compute_jacobian_metrics(self, q, delta=1e-5):
        """Tính ma trận Jacobian 6x6 (tuyến tính theo m/rad, góc theo rad/rad), trị riêng nhỏ nhất σ_min và manipulability."""
        p0, R0, _ = self.forward_kinematics(q)
        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            qp = q.copy()
            qm = q.copy()
            qp[j] += delta
            qm[j] -= delta
            pp, Rp, _ = self.forward_kinematics(qp)
            pm, Rm, _ = self.forward_kinematics(qm)
            J[:3, j] = (pp - pm) / (2.0 * delta * 1000.0)  # m / rad
            dR = Rp @ Rm.T
            J[3:, j] = np.array([
                dR[2, 1] - dR[1, 2],
                dR[0, 2] - dR[2, 0],
                dR[1, 0] - dR[0, 1],
            ]) / (4.0 * delta)
        svals = np.linalg.svd(J, compute_uv=False)
        sigma_min = float(svals[-1])
        manipulability = float(np.prod(svals))
        return J, sigma_min, manipulability

    def inverse_kinematics(self, target_pos, target_R, q_init=None):
        """
        Động học nghịch: Tìm 6 góc khớp q = [q1, q2, q3, q4, q5, q6]
        sao cho GameObject tcp trùng với target_pos và hướng trùng với target_R.
        Kết hợp: Damped Least-Squares (DLS) Jacobian kết hợp Closed-Form Seed.
        Sai số ở đây là residual số của mô hình, không phải độ chính xác robot thật.
        """
        if q_init is None:
            # Seed khuỷu gập phù hợp với quỹ đạo trên quần và phép đổi frame
            # camera -> Unity -> Global. Seed cũ rơi vào nghiệm cục bộ sai.
            q = np.radians([-10.0, 65.0, 52.0, -48.0, -89.0, -9.0])
        else:
            q = np.array(q_init, dtype=np.float64).copy()

        # Target position & rotation
        p_des = np.array(target_pos, dtype=np.float64)
        R_des = np.array(target_R, dtype=np.float64)

        max_iter = 150
        damping = 0.005
        eps_pos = 0.05  # mm
        eps_rot = 0.002 # rad

        for it in range(max_iter):
            p_cur, R_cur, _ = self.forward_kinematics(q)

            # Sai số vị trí
            e_pos = p_des - p_cur

            # Sai số góc quay (vector Lie algebra log(R_des * R_cur^T))
            R_err = R_des @ R_cur.T
            # Vector góc từ ma trận quay
            rot_vec = np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1]
            ]) * 0.5
            e_rot = rot_vec

            err_pos_norm = np.linalg.norm(e_pos)
            err_rot_norm = np.linalg.norm(e_rot)

            if err_pos_norm < eps_pos and err_rot_norm < eps_rot:
                # Đã hội tụ đạt độ chính xác cao
                # Chuẩn hóa về [-pi, pi]
                q = (q + math.pi) % (2 * math.pi) - math.pi
                return q, True, err_pos_norm, err_rot_norm

            error = np.concatenate([e_pos, e_rot * 100.0]) # Cân bằng trọng số

            # Tính ma trận Jacobian bằng sai phân hữu hạn (Numerical Jacobian)
            J = np.zeros((6, 6), dtype=np.float64)
            delta = 1e-6
            for j in range(6):
                q_step = q.copy()
                q_step[j] += delta
                p_s, R_s, _ = self.forward_kinematics(q_step)
                dp = (p_s - p_cur) / delta
                dR = (R_s @ R_cur.T)
                drot = np.array([
                    dR[2, 1] - dR[1, 2],
                    dR[0, 2] - dR[2, 0],
                    dR[1, 0] - dR[0, 1]
                ]) * (0.5 / delta)
                J[:3, j] = dp
                J[3:, j] = drot * 100.0

            # Damped Least Squares: dq = J^T * (J * J^T + lambda^2 * I)^-1 * error
            JJT = J @ J.T
            damped_mat = JJT + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(damped_mat, error)

            # Giới hạn bước nhảy tối đa
            step_norm = np.linalg.norm(dq)
            if step_norm > 0.35:
                dq = dq * (0.35 / step_norm)

            q += dq

        # Trả về kết quả sau các bước lặp
        q = (q + math.pi) % (2 * math.pi) - math.pi
        p_final, _, _ = self.forward_kinematics(q)
        final_err = np.linalg.norm(p_des - p_final)
        return q, (final_err < 1.0), final_err, np.linalg.norm(e_rot)

    @staticmethod
    def rotation_matrix_from_pen_normal(micro_normal, feed_direction=np.array([1.0, 0.0, 0.0])):
        """
        TẠO MA TRẬN XOAY CỦA BÚT ẢO VUÔNG GÓC VỚI MẶT PHẲNG VI MÔ:
        - Trục Z của công cụ (Tool Z): Trùng với hướng cắm vuông góc vào mặt phẳng vi mô (-micro_normal).
        - Trục X của công cụ (Tool X): Hướng di chuyển vẽ của đường thẳng chiếu lên mặt phẳng.
        - Trục Y của công cụ (Tool Y): Vuông góc với cả 2 trục trên.
        """
        normal = np.array(micro_normal, dtype=np.float64)
        normal = normal / np.linalg.norm(normal)

        # Trục Z cắm vuông góc vào mặt vi mô
        z_tool = -normal
        z_tool /= np.linalg.norm(z_tool)

        # Trục X: Tiếp tuyến di chuyển chiếu lên mặt phẳng
        feed = np.array(feed_direction, dtype=np.float64)
        x_proj = feed - np.dot(feed, z_tool) * z_tool
        norm_x = np.linalg.norm(x_proj)
        if norm_x > 1e-4:
            x_tool = x_proj / norm_x
        else:
            x_tool = np.array([1.0, 0.0, 0.0])

        # Trục Y = Z x X
        y_tool = np.cross(z_tool, x_tool)
        y_tool /= np.linalg.norm(y_tool)

        R = np.column_stack([x_tool, y_tool, z_tool])
        return R

    @staticmethod
    def rotation_matrix_to_rpy(R):
        """Chuyển ma trận xoay sang góc Euler Roll, Pitch, Yaw (độ)."""
        # Chuẩn ZYX (Yaw-Pitch-Roll)
        pitch = math.atan2(-R[2, 0], math.sqrt(R[0, 0]**2 + R[1, 0]**2))
        yaw = math.atan2(R[1, 0], R[0, 0])
        roll = math.atan2(R[2, 1], R[2, 2])
        return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def load_unity_world_point_cloud(ply_path):
    """Read the already world-converted binary PLY used by Unity's loader."""
    with open(ply_path, 'rb') as f:
        vertex_count = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY thiếu end_header: {ply_path}")
            line = line.strip()
            if line.startswith(b'element vertex '):
                vertex_count = int(line.split()[-1])
            if line == b'end_header':
                break
        if vertex_count is None:
            raise ValueError(f"PLY thiếu element vertex: {ply_path}")
        data = np.fromfile(f, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                     ('r', 'u1'), ('g', 'u1'), ('b', 'u1')],
                           count=vertex_count)
    points = np.column_stack((data['x'], data['y'], data['z'])).astype(np.float64)
    return points[np.isfinite(points).all(axis=1)]


def load_unity_scene_frames(scene_path):
    """Read Global's world transform and PLY loader settings from the Unity scene."""
    with open(scene_path, 'r', encoding='utf-8') as f:
        scene_text = f.read()
    docs = re.split(r'(?=^--- !u!)', scene_text, flags=re.MULTILINE)

    global_game_object_id = None
    loader_doc = None
    manual_doc = None
    game_object_names = {}
    for doc in docs:
        header = re.match(r'--- !u!(\d+) &(\d+)', doc)
        if not header:
            continue
        if header.group(1) == '1':
            name = re.search(r'^  m_Name: (.*?)\s*$', doc, re.MULTILINE)
            if name:
                game_object_names[header.group(2)] = name.group(1)
            if name and name.group(1) == 'Global':
                global_game_object_id = header.group(2)
        if 'Assembly-CSharp::PLYDirectLoader' in doc:
            loader_doc = doc
        if 'Assembly-CSharp::manual' in doc:
            manual_doc = doc

    if global_game_object_id is None or loader_doc is None or manual_doc is None:
        raise ValueError(f"Không tìm thấy Global, PLYDirectLoader hoặc manual trong {scene_path}")

    def vector_from(doc, key):
        match = re.search(rf'^\s*{re.escape(key)}: \{{x: ([^,]+), y: ([^,]+), z: ([^}}]+)\}}', doc, re.MULTILINE)
        if not match:
            raise ValueError(f"Không đọc được {key} trong scene")
        return np.array([float(match.group(i)) for i in range(1, 4)], dtype=np.float64)

    camera_origin = vector_from(loader_doc, 'cameraOrigin')
    ply_match = re.search(r'^\s*plyFilePath: (.+?)\s*$', loader_doc, re.MULTILINE)
    if not ply_match:
        raise ValueError("Không đọc được plyFilePath trong scene")
    ply_path = ply_match.group(1).replace('\\', os.sep).replace('/', os.sep)

    transforms = {}
    global_transform_id = None
    for doc in docs:
        header = re.match(r'--- !u!(\d+) &(\d+)', doc)
        if not header or header.group(1) != '4':
            continue
        transform_id = header.group(2)
        game_object = re.search(r'^  m_GameObject: \{fileID: (\d+)\}', doc, re.MULTILINE)
        if not game_object:
            continue
        position = vector_from(doc, 'm_LocalPosition')
        scale = vector_from(doc, 'm_LocalScale')
        rotation_match = re.search(
            r'^  m_LocalRotation: \{x: ([^,]+), y: ([^,]+), z: ([^,]+), w: ([^}]+)\}',
            doc, re.MULTILINE)
        father = re.search(r'^  m_Father: \{fileID: (\d+)\}', doc, re.MULTILINE)
        if not rotation_match or not father:
            continue
        quaternion = np.array([float(rotation_match.group(i)) for i in range(1, 5)], dtype=np.float64)
        transforms[transform_id] = (game_object.group(1), position, quaternion, scale, father.group(1))
        if game_object.group(1) == global_game_object_id:
            global_transform_id = transform_id

    if global_transform_id is None:
        raise ValueError("Không tìm thấy Transform của GameObject Global")

    axis_block = re.search(r'^  axisTransforms:\n((?:  - .*\n){6})', manual_doc, re.MULTILINE)
    rotation_block = re.search(r'^  initialRotations:\n((?:  - .*\n){6})', manual_doc, re.MULTILINE)
    if not axis_block or not rotation_block:
        raise ValueError("Không đọc được sáu trục / offset góc từ manual trong scene")
    axis_ids = re.findall(r'- \{fileID: (\d+)\}', axis_block.group(1))
    initial_quaternions = [
        np.array([float(v) for v in q], dtype=np.float64)
        for q in re.findall(
            r'  - \{x: ([^,]+), y: ([^,]+), z: ([^,]+), w: ([^}]+)\}',
            rotation_block.group(1))
    ]
    if len(axis_ids) != 6 or len(initial_quaternions) != 6 or any(i not in transforms for i in axis_ids):
        raise ValueError("Cấu hình Transform của 6 trục trong scene không đầy đủ")

    joint_chain = [(transforms[i][1], initial_quaternions[n], transforms[i][3])
                   for n, i in enumerate(axis_ids)]
    flange_id = next((i for i, t in transforms.items()
                      if game_object_names.get(t[0]) == 'axis6' and t[4] == axis_ids[-1]), None)
    tcp_id = next((i for i, t in transforms.items()
                   if game_object_names.get(t[0]) == 'tcp' and t[4] == flange_id), None)
    if flange_id is None or tcp_id is None:
        raise ValueError("Không tìm được chuỗi axis6 -> tcp trong Hierarchy")
    flange = transforms[flange_id][1:4]
    tcp = transforms[tcp_id][1:4]
    invert_match = re.search(r'^  invertDirection: ([01])\s*$', manual_doc, re.MULTILINE)
    direction = -1.0 if invert_match and invert_match.group(1) == '1' else 1.0
    scene_chain = {'joints': joint_chain, 'flange': flange, 'tcp': tcp, 'direction': direction}

    def local_matrix(position, quaternion, scale):
        x, y, z, w = quaternion / np.linalg.norm(quaternion)
        rotation = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
        ], dtype=np.float64)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = rotation @ np.diag(scale)
        matrix[:3, 3] = position
        return matrix

    def world_matrix(transform_id, visited=None):
        if visited is None:
            visited = set()
        if transform_id == '0':
            return np.eye(4, dtype=np.float64)
        if transform_id in visited or transform_id not in transforms:
            raise ValueError("Hierarchy Transform của Global không hợp lệ")
        visited.add(transform_id)
        _, position, quaternion, scale, parent_id = transforms[transform_id]
        return world_matrix(parent_id, visited) @ local_matrix(position, quaternion, scale)

    return camera_origin, ply_path, world_matrix(global_transform_id), scene_chain


def project_to_cloud(points_world, cloud_world, max_distance_mm=25.0):
    """Snap noisy camera-derived waypoints to the exact surface vertices shown in Unity."""
    projected = np.empty_like(points_world, dtype=np.float64)
    errors_mm = np.empty(len(points_world), dtype=np.float64)
    chunk_size = 100000
    for i, point in enumerate(points_world):
        best_d2 = float('inf')
        best_point = None
        for start in range(0, len(cloud_world), chunk_size):
            chunk = cloud_world[start:start + chunk_size]
            delta = chunk - point
            d2 = np.einsum('ij,ij->i', delta, delta)
            local_index = int(np.argmin(d2))
            if d2[local_index] < best_d2:
                best_d2 = float(d2[local_index])
                best_point = chunk[local_index]
        errors_mm[i] = math.sqrt(best_d2) * 1000.0
        projected[i] = best_point

    if errors_mm.max() > max_distance_mm:
        raise ValueError(
            f"Có waypoint cách point cloud quá xa: max={errors_mm.max():.2f} mm "
            f"> {max_distance_mm:.1f} mm. Không ghi đè kết quả IK."
        )
    return projected, errors_mm


CR10A_JOINT_LIMITS_DEG = np.array([360.0, 360.0, 160.0, 360.0, 360.0, 360.0], dtype=np.float64)
CR10A_JOINT_SPEED_LIMITS_DEG_S = np.array([150.0, 150.0, 180.0, 223.0, 223.0, 223.0], dtype=np.float64)


def clamp_normal_tilt(normal, reference_up=None, max_tilt_deg=25.0):
    """Giới hạn góc nghiêng của pháp tuyến bề mặt không vượt quá θ_max so với trục thẳng đứng +Z."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if reference_up is None else np.asarray(reference_up, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    n = np.asarray(normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if not np.isfinite(n).all() or n_norm < 1e-9:
        return up.copy()
    n = n / n_norm
    if float(np.dot(n, up)) < 0.0:
        n = -n
    cos_angle = float(np.clip(np.dot(n, up), -1.0, 1.0))
    angle = math.acos(cos_angle)
    max_rad = math.radians(max(0.0, float(max_tilt_deg)))
    if angle <= max_rad or angle < 1e-9:
        return n
    tangent = n - cos_angle * up
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm < 1e-9:
        return up.copy()
    tangent /= tangent_norm
    clamped = math.cos(max_rad) * up + math.sin(max_rad) * tangent
    return clamped / max(float(np.linalg.norm(clamped)), 1e-12)


def smooth_normals_along_path(normals, segment_ids=None, window=5):
    """Làm mượt vector pháp tuyến cục bộ trong từng đoạn phun để cổ tay robot xoay êm."""
    normals = np.asarray(normals, dtype=np.float64)
    n_pts = len(normals)
    if n_pts == 0:
        return normals.copy()
    half = max(0, int(window) // 2)
    smoothed = np.zeros_like(normals)
    for i in range(n_pts):
        seg = None if segment_ids is None else segment_ids[i]
        acc = np.zeros(3, dtype=np.float64)
        for j in range(max(0, i - half), min(n_pts, i + half + 1)):
            if seg is not None and segment_ids[j] != seg:
                continue
            v = normals[j]
            if np.isfinite(v).all() and np.linalg.norm(v) > 1e-9:
                acc += v / np.linalg.norm(v)
        norm_len = float(np.linalg.norm(acc))
        smoothed[i] = acc / norm_len if norm_len > 1e-9 else np.array([0.0, 0.0, 1.0])
    return smoothed


def apply_spray_standoff(points_mm, normals, standoff_mm=0.0):
    """Dịch điểm TCP lùi khỏi bề mặt dọc theo pháp tuyến: p_TCP = p_surface + d * n."""
    pts = np.asarray(points_mm, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)
    if abs(float(standoff_mm)) < 1e-9:
        return pts.copy()
    norms = np.linalg.norm(nrms, axis=1, keepdims=True)
    unit_n = np.where(norms > 1e-9, nrms / np.maximum(norms, 1e-9), np.array([[0.0, 0.0, 1.0]]))
    return pts + float(standoff_mm) * unit_n


def rotation_from_gun_normal_scene(surface_normal_robot, tcp_local_rotation):
    """Tạo ma trận quay TCP sao cho trục súng (flange +Z) hướng dọc -surface_normal_robot."""
    n = np.asarray(surface_normal_robot, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-9:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / n_norm
    if n[2] < 0.0:
        n = -n
    z_flange = -n
    x_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(x_ref, z_flange))) > 0.95:
        x_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_flange = np.cross(z_flange, x_ref)
    y_flange /= max(float(np.linalg.norm(y_flange)), 1e-12)
    x_flange = np.cross(y_flange, z_flange)
    x_flange /= max(float(np.linalg.norm(x_flange)), 1e-12)
    R_flange = np.column_stack([x_flange, y_flange, z_flange])
    return R_flange @ tcp_local_rotation


SAFE_IK_SEEDS_DEG = (
    np.array([-10.0, 65.0, 52.0, -48.0, -89.0, -9.0], dtype=np.float64),
    np.array([0.0, 45.0, 75.0, -30.0, -90.0, 0.0], dtype=np.float64),
    np.array([15.0, 55.0, -55.0, 35.0, -90.0, 15.0], dtype=np.float64),
    np.array([-25.0, 35.0, 95.0, -40.0, -90.0, -20.0], dtype=np.float64),
    np.array([25.0, 70.0, 30.0, -15.0, -90.0, 20.0], dtype=np.float64),
)


def solve_ik_within_limits(ik_solver, target_pos, target_R, q_prev=None):
    """Giải IK ưu tiên nghiệm liên tục gần q_prev VÀ nằm hoàn toàn trong giới hạn khớp CR10A (±360°, J3 ±160°)."""
    candidates = []
    seeds = ([q_prev] if q_prev is not None else []) + [np.radians(s) for s in SAFE_IK_SEEDS_DEG]
    for seed_idx, seed in enumerate(seeds):
        q_sol, ok, _, _ = ik_solver.inverse_kinematics(target_pos, target_R, q_init=seed)
        p_fk, R_fk, _ = ik_solver.forward_kinematics(q_sol)
        err_pos = float(np.linalg.norm(p_fk - target_pos))
        err_rot_deg = math.degrees(math.acos(float(np.clip(
            (np.trace(target_R @ R_fk.T) - 1.0) / 2.0, -1.0, 1.0))))
        solved = bool(ok and err_pos < 1.0 and err_rot_deg < 0.5)
        in_limits = bool(np.all(np.abs(np.degrees(q_sol)) <= CR10A_JOINT_LIMITS_DEG))
        if solved and in_limits:
            if seed_idx == 0 and q_prev is not None:
                return q_sol, p_fk, R_fk, err_pos, err_rot_deg, True, True
            jump = float(np.linalg.norm(
                np.arctan2(np.sin(q_sol - q_prev), np.cos(q_sol - q_prev))
            )) if q_prev is not None else float(np.linalg.norm(q_sol))
            candidates.append((jump, q_sol, p_fk, R_fk, err_pos, err_rot_deg))
            if len(candidates) >= 2:
                break
        elif seed_idx == 0:
            fallback = (q_sol, p_fk, R_fk, err_pos, err_rot_deg, solved, in_limits)

    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, q_sol, p_fk, R_fk, err_pos, err_rot_deg = candidates[0]
        return q_sol, p_fk, R_fk, err_pos, err_rot_deg, True, True
    return fallback


def evaluate_ik_and_safety(
    surface_points_robot_mm,
    surface_normals_robot,
    spray_on_flags,
    segment_ids,
    ik_solver,
    tcp_local_rotation,
    standoff_mm=120.0,
    max_tilt_deg=25.0,
    orientation_mode="normal_clamped",
    target_tcp_speed_mm_s=180.0,
    table_z_mm=0.0,
    min_clearance_mm=15.0,
    min_sigma_threshold=0.012,
    return_trajectory=False,
):
    """
    Khâu 6 & 7: Dịch khoảng cách súng d, xoay theo pháp tuyến giới hạn θ_max, giải IK CR10A
    (multi-seed tránh giới hạn khớp J3 ±160°), kiểm tra kỳ dị (Jacobian σ_min), va chạm mặt bàn và V_cv.
    """
    n_pts = len(surface_points_robot_mm)
    if n_pts == 0:
        raise ValueError("Empty trajectory")

    pts_surf = np.asarray(surface_points_robot_mm, dtype=np.float64)
    nrms_raw = np.asarray(surface_normals_robot, dtype=np.float64)
    spray_on = np.asarray(spray_on_flags, dtype=bool)
    seg_ids = np.asarray(segment_ids, dtype=int)

    nrms_up = np.array([
        (v / max(float(np.linalg.norm(v)), 1e-12)) * (1.0 if v[2] >= 0.0 else -1.0)
        for v in nrms_raw
    ], dtype=np.float64)
    nrms_smooth = smooth_normals_along_path(nrms_up, seg_ids, window=5)
    nrms_clamped = np.array([
        clamp_normal_tilt(v, max_tilt_deg=max_tilt_deg) for v in nrms_smooth
    ], dtype=np.float64)

    if orientation_mode == "fixed_down":
        vertical_up = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n_pts, 1))
        target_positions = apply_spray_standoff(pts_surf, vertical_up, standoff_mm=standoff_mm)
    else:
        target_positions = apply_spray_standoff(pts_surf, nrms_clamped, standoff_mm=standoff_mm)
    fixed_down_R = np.diag([1.0, -1.0, -1.0]) @ tcp_local_rotation

    q_list = []
    p_fk_list = []
    rpy_list = []
    ik_ok_flags = []
    joint_limit_ok = True
    min_sigma = float("inf")
    min_clearance = float("inf")
    e_d_list = []
    e_theta_list = []
    fk_pos_errors = []
    fk_rot_errors = []

    q_prev = None
    for i in range(n_pts):
        if orientation_mode == "fixed_down":
            target_R = fixed_down_R
        else:
            target_R = rotation_from_gun_normal_scene(nrms_clamped[i], tcp_local_rotation)

        q_sol, p_fk, R_fk, err_pos, err_rot_deg, solved, in_limits = solve_ik_within_limits(
            ik_solver, target_positions[i], target_R, q_prev=q_prev
        )
        if solved and in_limits:
            q_prev = q_sol
        if not in_limits:
            joint_limit_ok = False

        ik_ok_flags.append(solved)
        fk_pos_errors.append(err_pos)
        fk_rot_errors.append(err_rot_deg)
        q_list.append(q_sol)
        p_fk_list.append(p_fk)
        rpy_list.append(ik_solver.rotation_matrix_to_rpy(target_R))

        link_pos = ik_solver.joint_positions_mm(q_sol)
        wrist_links = link_pos[2:] if len(link_pos) >= 3 else link_pos
        clearance = float(np.min(wrist_links[:, 2]) - table_z_mm)
        if clearance < min_clearance:
            min_clearance = clearance

        if i % 4 == 0 or i == n_pts - 1:
            _, sigma_min, _ = ik_solver.compute_jacobian_metrics(q_sol)
            if sigma_min < min_sigma:
                min_sigma = sigma_min

        R_flange_fk = R_fk @ tcp_local_rotation.T
        gun_axis = R_flange_fk[:, 2]
        gun_axis /= max(float(np.linalg.norm(gun_axis)), 1e-12)
        actual_dist = float(np.dot(pts_surf[i] - p_fk, gun_axis))
        e_d_list.append(abs(actual_dist - float(standoff_mm)))
        cos_theta = float(np.clip(np.dot(-gun_axis, nrms_up[i]), -1.0, 1.0))
        e_theta_list.append(math.degrees(math.acos(cos_theta)))

    q_arr = np.asarray(q_list, dtype=np.float64)
    p_arr = np.asarray(p_fk_list, dtype=np.float64)
    spray_speeds = []
    t_cycle = 0.0
    max_joint_rad_s = np.radians(CR10A_JOINT_SPEED_LIMITS_DEG_S)
    for i in range(1, n_pts):
        ds = float(np.linalg.norm(p_arr[i] - p_arr[i - 1]))
        dq = np.abs(np.arctan2(np.sin(q_arr[i] - q_arr[i - 1]), np.cos(q_arr[i] - q_arr[i - 1])))
        dt_joint = float(np.max(dq / max_joint_rad_s)) if np.any(dq > 1e-9) else 0.0
        dt_cart = ds / max(float(target_tcp_speed_mm_s), 1.0)
        dt = max(dt_cart, dt_joint, 1e-4)
        t_cycle += dt
        if spray_on[i] and spray_on[i - 1] and seg_ids[i] == seg_ids[i - 1] and ds > 0.5:
            spray_speeds.append(ds / dt)

    if len(spray_speeds) >= 2 and np.mean(spray_speeds) > 1e-6:
        v_mean = float(np.mean(spray_speeds))
        v_cv_percent = float(np.std(spray_speeds) / v_mean * 100.0)
    else:
        v_mean = float(target_tcp_speed_mm_s)
        v_cv_percent = 0.0

    ik_pass_ratio = float(np.mean(ik_ok_flags))
    singularity_ok = bool(min_sigma >= min_sigma_threshold)
    collision_ok = bool(min_clearance >= min_clearance_mm)
    feasible = bool(ik_pass_ratio >= 1.0 and joint_limit_ok and singularity_ok and collision_ok)

    result = {
        "feasible": feasible,
        "ik_pass_ratio": ik_pass_ratio,
        "ik_solved_count": int(np.sum(ik_ok_flags)),
        "waypoint_count": n_pts,
        "fk_pos_error_max_mm": float(np.max(fk_pos_errors)),
        "joint_limits_ok": joint_limit_ok,
        "singularity_ok": singularity_ok,
        "min_jacobian_sigma": float(min_sigma if np.isfinite(min_sigma) else 0.0),
        "collision_ok": collision_ok,
        "min_table_clearance_mm": float(min_clearance),
        "e_d_mean_mm": float(np.mean(e_d_list)),
        "e_d_max_mm": float(np.max(e_d_list)),
        "e_theta_mean_deg": float(np.mean(e_theta_list)),
        "e_theta_max_deg": float(np.max(e_theta_list)),
        "v_tcp_mean_mm_s": v_mean,
        "v_cv_percent": v_cv_percent,
        "t_cycle_s": float(t_cycle),
        "standoff_mm": float(standoff_mm),
        "max_tilt_deg": float(max_tilt_deg),
        "orientation_mode": orientation_mode,
    }
    if return_trajectory:
        result["trajectory"] = {
            "q_rad": q_arr,
            "target_pos_mm": target_positions,
            "clamped_normals": nrms_clamped,
            "rpy_deg": np.asarray(rpy_list, dtype=np.float64),
            "fk_pos_errors": np.asarray(fk_pos_errors, dtype=np.float64),
            "fk_rot_errors": np.asarray(fk_rot_errors, dtype=np.float64),
            "ik_ok": np.asarray(ik_ok_flags, dtype=bool),
        }
    return result


def test_trajectory_ik(csv_path="output_drawing/pcl_151_pen_trajectory.csv",
                      out_ik_csv="output_coordinates/pcl_151_unity_ik.csv",
                      scene_path="dobot_cr10a/Assets/Scenes/SampleScene.unity",
                      input_frame="camera_zivid",
                      orientation_mode="path_tangent",
                      standoff_mm=0.0,
                      max_tilt_deg=25.0):
    """Solve IK for targets in the current Unity robot Global frame."""
    # Coordinate scope is Unity simulation, never the measured physical base.
    if input_frame not in {"camera_zivid", "unity_robot_global"}:
        raise ValueError("Only camera_zivid or unity_robot_global inputs are supported here.")
    if orientation_mode not in {"path_tangent", "fixed_down", "normal_clamped"}:
        raise ValueError("orientation_mode must be path_tangent, fixed_down or normal_clamped.")
    print("=" * 65)
    print("KIỂM THỬ ĐỘNG HỌC NGHỊCH (INVERSE KINEMATICS) CHO DOBOT CR10A")
    print("=" * 65)

    if not os.path.exists(csv_path):
        print(f"[!] Không tìm thấy file quỹ đạo: {csv_path}")
        return

    # Đọc các điểm quỹ đạo
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    print(f"[*] Đã nạp {len(rows)} waypoint từ {csv_path}")

    ik_results = []
    q_prev = None
    success_count = 0

    # Read the exact camera-origin, point-cloud path, and robot Global transform
    # from the Unity scene so the offline IK uses the same frames as the runtime.
    if not os.path.exists(scene_path):
        print(f"[!] Không tìm thấy scene Unity để lấy hệ tọa độ: {scene_path}")
        return
    try:
        camera_origin_m, scene_cloud_path, global_to_world, scene_chain = load_unity_scene_frames(scene_path)
    except (OSError, ValueError) as exc:
        print(f"[!] Không đọc được cấu hình tọa độ từ scene: {exc}")
        return
    ik_solver = DobotCR10AKinematics(scene_chain=scene_chain)
    tcp_local_rotation = (
        transform_matrix(*scene_chain["tcp"])[:3, :3]
        if isinstance(scene_chain, dict) and "tcp" in scene_chain
        else np.eye(3, dtype=np.float64)
    )
    fixed_target_rotation = None
    if orientation_mode == "fixed_down":
        # Match the proven full-outline mode used by this project: flange +Z
        # points toward robot Global -Z while the fixed tcp child transform is
        # composed exactly once.  This avoids wrist flips around a closed path.
        fixed_target_rotation = np.diag([1.0, -1.0, -1.0]) @ tcp_local_rotation
    mapping = unity_scene_transform_mm(camera_origin_m, global_to_world)
    scene_id = unity_transform_id(mapping)
    if not rows:
        raise ValueError("The trajectory contains no points.")
    for row in rows:
        if row.get("frame_id", input_frame) != input_frame or row.get("unit", "mm") != "mm":
            raise ValueError("CSV frame or unit does not match --input-frame and mm.")
        if input_frame == "unity_robot_global" and row.get("transform_id") != scene_id:
            raise ValueError("Scene changed or transform_id is missing. Re-run audit-unity and apply.")
    input_points = np.array([[float(row[k]) for k in ("x_mm", "y_mm", "z_mm")]
                             for row in rows], dtype=np.float64)
    input_normals = np.array([[float(row[k]) for k in ("normal_x", "normal_y", "normal_z")]
                              for row in rows], dtype=np.float64)
    if input_frame == "camera_zivid":
        points_robot_global_mm = apply_points(input_points, mapping, allow_reflection=True)
        normals_robot_global = apply_normals(input_normals, mapping, allow_reflection=True)
    else:
        # The converter already changed the frame. Never apply that transform twice.
        points_robot_global_mm = input_points
        normals_robot_global = apply_normals(input_normals, np.eye(4))
        if not np.isfinite(input_points).all():
            raise ValueError("Input points contain NaN or infinity.")

    if orientation_mode == "normal_clamped" or abs(float(standoff_mm)) > 1e-9:
        seg_ids = [int(row.get("segment_id", 0)) for row in rows]
        nrms_up = np.array([
            (v / max(float(np.linalg.norm(v)), 1e-12)) * (1.0 if v[2] >= 0.0 else -1.0)
            for v in normals_robot_global
        ], dtype=np.float64)
        nrms_smooth = smooth_normals_along_path(nrms_up, seg_ids, window=5)
        normals_robot_global = np.array([
            clamp_normal_tilt(v, max_tilt_deg=max_tilt_deg) for v in nrms_smooth
        ], dtype=np.float64)
        points_robot_global_mm = apply_spray_standoff(
            points_robot_global_mm, normals_robot_global, standoff_mm=standoff_mm
        )
    print("[*] UNITY SIMULATION ONLY. No snap-to-cloud and no measured robot-base calibration.")

    closed_path = (len(points_robot_global_mm) >= 4 and
                   np.linalg.norm(points_robot_global_mm[0] - points_robot_global_mm[-1]) < 1e-6)
    closed_unique_count = len(points_robot_global_mm) - 1 if closed_path else len(points_robot_global_mm)

    for idx, row in enumerate(rows):
        target_pos = points_robot_global_mm[idx]
        micro_normal_robot = normals_robot_global[idx]

        # Use the path tangent as the pen feed direction in robot Global.
        if closed_path and (idx == 0 or idx == len(rows) - 1):
            # The last CSV row repeats the first point.  Use a centred tangent
            # across the seam so the first and last TCP orientations match.
            feed_direction = points_robot_global_mm[1] - points_robot_global_mm[closed_unique_count - 1]
        elif idx == 0:
            feed_direction = points_robot_global_mm[min(1, len(rows) - 1)] - target_pos
        elif idx == len(rows) - 1:
            feed_direction = target_pos - points_robot_global_mm[idx - 1]
        else:
            feed_direction = points_robot_global_mm[idx + 1] - points_robot_global_mm[idx - 1]
        if np.linalg.norm(feed_direction) < 1e-8:
            feed_direction = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        # TCP orientation is built from the local surface normal and path tangent.
        if fixed_target_rotation is not None:
            target_R = fixed_target_rotation
        elif orientation_mode == "normal_clamped":
            target_R = rotation_from_gun_normal_scene(micro_normal_robot, tcp_local_rotation)
        else:
            target_R = ik_solver.rotation_matrix_from_pen_normal(
                micro_normal_robot, feed_direction=feed_direction)
        roll, pitch, yaw = ik_solver.rotation_matrix_to_rpy(target_R)

        # Giải IK
        q_sol, success, err_pos, err_rot = ik_solver.inverse_kinematics(target_pos, target_R, q_init=q_prev)
        # The inherited solver's fallback only checks position. Recheck orientation
        # by FK so a 180-degree rotation error cannot pass its skew-vector test.
        p_check, r_check, _ = ik_solver.forward_kinematics(q_sol)
        err_pos = float(np.linalg.norm(p_check - target_pos))
        err_rot_deg = math.degrees(math.acos(float(np.clip(
            (np.trace(target_R @ r_check.T) - 1.0) / 2.0, -1.0, 1.0))))
        success = bool(success and err_pos < 1.0 and err_rot_deg < 0.5)

        if success:
            success_count += 1
            q_prev = q_sol

        q_deg = [math.degrees(a) for a in q_sol]

        ik_results.append({
            'index': idx,
            'dist_mm': row['distance_mm'],
            'x_mm': round(target_pos[0], 3),
            'y_mm': round(target_pos[1], 3),
            'z_mm': round(target_pos[2], 3),
            'roll_deg': round(roll, 2),
            'pitch_deg': round(pitch, 2),
            'yaw_deg': round(yaw, 2),
            'j1_deg': round(q_deg[0], 2),
            'j2_deg': round(q_deg[1], 2),
            'j3_deg': round(q_deg[2], 2),
            'j4_deg': round(q_deg[3], 2),
            'j5_deg': round(q_deg[4], 2),
            'j6_deg': round(q_deg[5], 2),
            'j1_rad': round(q_sol[0], 4),
            'j2_rad': round(q_sol[1], 4),
            'j3_rad': round(q_sol[2], 4),
            'j4_rad': round(q_sol[3], 4),
            'j5_rad': round(q_sol[4], 4),
            'j6_rad': round(q_sol[5], 4),
            'err_pos_mm': round(err_pos, 4),
            'err_rot_deg': round(err_rot_deg, 6),
            'status': 'SUCCESS' if success else 'WARNING',
            'frame_id': 'unity_robot_global',
            'unit': 'mm',
            'coordinate_scope': 'unity_scene_only',
            'transform_id': scene_id
        })

    # Không ghi đè quỹ đạo đang dùng nếu phép đổi hệ tọa độ hoặc IK còn sai.
    if success_count != len(rows):
        print(f"\n[!] HỦY ghi CSV: chỉ giải được {success_count}/{len(rows)} waypoint. "
              "Cần kiểm tra tọa độ scene, TCP mô phỏng và khả năng giải IK.")
        return

    # Lưu kết quả IK số của mô hình Unity, không phải số đo robot thật.
    Path(out_ik_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_ik_csv, 'w', newline='', encoding='utf-8') as f:
        keys = ik_results[0].keys()
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(ik_results)

    print(f"\n[+] KẾT QUẢ GIẢI ĐỘNG HỌC NGHỊCH DOBOT CR10A:")
    print(f"    - Tổng số điểm:         {len(rows)} waypoint")
    print(f"    - Số điểm giải đạt:     {success_count} / {len(rows)} ({success_count/len(rows)*100:.1f}%)")
    print(f"    - Sai số vị trí TB:     {np.mean([r['err_pos_mm'] for r in ik_results]):.4f} mm")
    print(f"    - Sai số vị trí max:    {np.max([r['err_pos_mm'] for r in ik_results]):.4f} mm")
    print(f"    - File kết quả góc khớp: {out_ik_csv}")
    print("=" * 65)

    # In mẫu 5 điểm đầu và điểm giữa
    print("\n[MẪU GÓC KHỚP TẠI CÁC ĐIỂM ĐẦU, TÂM VÀ CUỐI]:")
    sample_indices = [0, len(rows)//4, len(rows)//2, 3*len(rows)//4, len(rows)-1]
    for si in sample_indices:
        r = ik_results[si]
        print(f" Điểm {r['index']:2d} (s={r['dist_mm']}mm): TCP=[{r['x_mm']:.1f}, {r['y_mm']:.1f}, {r['z_mm']:.1f}]mm | RPY=[{r['roll_deg']}°, {r['pitch_deg']}°, {r['yaw_deg']}°]")
        print(f"    -> Joints (J1..J6 deg): [{r['j1_deg']}°, {r['j2_deg']}°, {r['j3_deg']}°, {r['j4_deg']}°, {r['j5_deg']}°, {r['j6_deg']}°] (Err: {r['err_pos_mm']}mm)")


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Unity-only IK with explicit input frame and no snapping.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-frame", choices=["camera_zivid", "unity_robot_global"], required=True)
    parser.add_argument("--scene", type=Path, default=root / "dobot_cr10a/Assets/Scenes/SampleScene.unity")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orientation-mode", choices=["path_tangent", "fixed_down"],
                        default="path_tangent")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new name to preserve earlier evidence.")
    try:
        test_trajectory_ik(str(args.input), str(args.output), str(args.scene),
                           args.input_frame, args.orientation_mode)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, str(exc) + "\n")
    if not args.output.exists():
        parser.exit(2, "No IK CSV was written; inspect the diagnostics above.\n")

