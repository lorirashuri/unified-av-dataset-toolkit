"""
坐标系统转换模块
提供自动驾驶中常用的坐标系统变换功能
支持雷达坐标系 ↔ 相机坐标系 ↔ 图像坐标系之间的转换
"""

import numpy as np
from typing import Tuple


class CoordinateTransformer:
    """
    坐标系统转换器

    支持的坐标系：
    - 雷达坐标系 (LiDAR): x向前, y向左, z向上
    - 相机坐标系 (Camera): x向右, y向下, z向前
    - 图像坐标系 (Image): u向右, v向下 (像素坐标)
    """

    @staticmethod
    def velo_to_cam(
        points_velo: np.ndarray,
        velo_to_cam: np.ndarray,
    ) -> np.ndarray:
        """
        雷达坐标系 → 相机坐标系

        Args:
            points_velo: 雷达坐标系下的点 (N, 3), (N, 4) 或 单个点 [x, y, z, (intensity)]
            velo_to_cam: 变换矩阵 (4x4)

        Returns:
            相机坐标系下的点 (N, 3) 或单个点 [x, y, z]
        """
        points_velo = np.asarray(points_velo, dtype=np.float64)
        original_ndim = points_velo.ndim
        if points_velo.ndim == 1:
            points_velo = points_velo[np.newaxis, :]

        n = points_velo.shape[0]
        points_homo = np.hstack([points_velo[:, :3], np.ones((n, 1), dtype=np.float64)])
        points_cam = (velo_to_cam @ points_homo.T).T
        points_cam = points_cam[:, :3]

        if original_ndim == 1:
            return points_cam[0]
        return points_cam

    @staticmethod
    def cam_to_velo(
        points_cam: np.ndarray,
        velo_to_cam: np.ndarray = None,
    ) -> np.ndarray:
        """
        相机坐标系 → 雷达坐标系，或返回变换矩阵的逆矩阵。

        Args:
            points_cam: 相机坐标系下的点 (N, 3), (N, 4) 或 单个点 [x, y, z]，
                或者当 velo_to_cam 为 None 时传入 4x4 变换矩阵。
            velo_to_cam: 雷达到相机的变换矩阵 (4x4)，None 时返回 points_cam 的逆矩阵。

        Returns:
            雷达坐标系下的点 (N, 3) 或单个点 [x, y, z]，
            或 4x4 逆变换矩阵。
        """
        if velo_to_cam is None:
            if points_cam.ndim == 2 and points_cam.shape == (4, 4):
                return np.linalg.inv(points_cam)
            raise ValueError(
                "When velo_to_cam is None, points_cam must be a 4x4 transformation matrix."
            )

        points_cam = np.asarray(points_cam, dtype=np.float64)
        original_ndim = points_cam.ndim
        if points_cam.ndim == 1:
            points_cam = points_cam[np.newaxis, :]

        cam_to_velo = np.linalg.inv(velo_to_cam)
        n = points_cam.shape[0]
        points_homo = np.hstack([points_cam[:, :3], np.ones((n, 1), dtype=np.float64)])
        points_velo = (cam_to_velo @ points_homo.T).T
        points_velo = points_velo[:, :3]

        if original_ndim == 1:
            return points_velo[0]
        return points_velo

    @staticmethod
    def cam_to_image(
        points_cam: np.ndarray,
        intrinsic: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        相机坐标系 → 图像坐标系（投影）

        Args:
            points_cam: 相机坐标系下的点 (N, 3) [x, y, z]
            intrinsic: 相机内参矩阵 (3x3)

        Returns:
            points_2d: 图像像素坐标 (N, 2) [u, v]
            depths: 深度值 (N,) [z]
        """
        # 投影：u = fx * x/z + cx, v = fy * y/z + cy
        depths = points_cam[:, 2]
        # 避免除零
        valid = depths > 0
        points_2d = np.zeros((points_cam.shape[0], 2))

        if np.any(valid):
            points_norm = points_cam[valid, :2] / depths[valid, np.newaxis]
            points_2d[valid] = (intrinsic[:2, :2] @ points_norm.T).T + intrinsic[:2, 2]

        return points_2d, depths

    @staticmethod
    def project_3d_box_to_2d(
        center_cam: np.ndarray,
        dimensions: np.ndarray,
        rotation_y: float,
        intrinsic: np.ndarray,
    ) -> np.ndarray:
        """
        将3D边界框投影到2D图像平面

        Args:
            center_cam: 3D框中心 (相机坐标系) [x, y, z]
            dimensions: 3D框尺寸 [h, w, l]
            rotation_y: 绕Y轴旋转角
            intrinsic: 相机内参矩阵 (3x3)

        Returns:
            2D边界框 [x1, y1, x2, y2]
        """
        h, w, l = dimensions
        # 8个角点（以中心为原点，朝向x轴正方向）
        x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
        y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
        z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]

        corners_3d = np.array([x_corners, y_corners, z_corners])  # (3, 8)

        # 绕Y轴旋转
        rot_y = np.array([
            [np.cos(rotation_y), 0, np.sin(rotation_y)],
            [0, 1, 0],
            [-np.sin(rotation_y), 0, np.cos(rotation_y)]
        ])
        corners_3d = rot_y @ corners_3d

        # 平移到中心位置（注意：KITTI中center是底面中心，y方向需要加h/2）
        corners_3d[0, :] += center_cam[0]
        corners_3d[1, :] += center_cam[1]
        corners_3d[2, :] += center_cam[2]

        # 投影到2D
        corners_2d, depths = CoordinateTransformer.cam_to_image(
            corners_3d.T, intrinsic
        )

        # 只保留正面的点
        valid = depths > 0
        if not np.any(valid):
            return np.array([0, 0, 0, 0])

        valid_corners = corners_2d[valid]
        x1 = np.min(valid_corners[:, 0])
        y1 = np.min(valid_corners[:, 1])
        x2 = np.max(valid_corners[:, 0])
        y2 = np.max(valid_corners[:, 1])

        return np.array([x1, y1, x2, y2])

    @staticmethod
    def calculate_alpha(center_cam: np.ndarray, rotation_y: float) -> float:
        """
        计算观察角alpha

        alpha = observation angle of object, ranging [-pi..pi]
        alpha = -arctan2(x, z) + rotation_y

        Args:
            center_cam: 3D框中心 (相机坐标系) [x, y, z]
            rotation_y: 绕Y轴旋转角

        Returns:
            alpha角 [-pi, pi]
        """
        alpha = -np.arctan2(center_cam[0], center_cam[2]) + rotation_y

        # 限制在[-pi, pi]范围内
        while alpha > np.pi:
            alpha -= 2 * np.pi
        while alpha < -np.pi:
            alpha += 2 * np.pi

        return alpha

    @staticmethod
    def undistort_points(
        points: np.ndarray,
        intrinsic: np.ndarray,
        distortion: np.ndarray,
        new_intrinsic: np.ndarray = None,
    ) -> np.ndarray:
        """
        对2D点进行去畸变

        Args:
            points: 原始2D点 (N, 2) [u, v]
            intrinsic: 相机内参矩阵 (3x3)
            distortion: 畸变系数 [k1, k2, p1, p2, k3, ...]
            new_intrinsic: 新的内参矩阵，None则使用原内参

        Returns:
            去畸变后的2D点 (N, 2)
        """
        import cv2

        if new_intrinsic is None:
            new_intrinsic = intrinsic

        points_float = points.astype(np.float32).reshape(-1, 1, 2)
        undistorted = cv2.undistortPoints(
            points_float, intrinsic, distortion, P=new_intrinsic
        )
        return undistorted.reshape(-1, 2)
