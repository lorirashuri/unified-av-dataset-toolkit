"""
标定参数处理模块
提供相机标定、雷达-相机外参等标定数据的加载和处理功能
"""

import numpy as np
from typing import Dict, Tuple
from pathlib import Path
import json


class CalibrationData:
    """
    标定数据容器

    统一管理相机内参、畸变系数、外参等标定信息
    支持从多种格式加载标定数据
    """

    def __init__(
        self,
        intrinsic: np.ndarray = None,
        distortion: np.ndarray = None,
        cam_to_velo: np.ndarray = None,
        velo_to_cam: np.ndarray = None,
    ):
        """
        初始化标定数据

        Args:
            intrinsic: 相机内参矩阵 (3x3)
            distortion: 畸变系数 (1xN)
            cam_to_velo: 相机到雷达变换矩阵 (4x4)
            velo_to_cam: 雷达到相机变换矩阵 (4x4)，与cam_to_velo互逆
        """
        self.intrinsic = intrinsic
        self.distortion = distortion

        # 确保外参完整（至少有一个方向）
        if cam_to_velo is not None and velo_to_cam is None:
            self.cam_to_velo = cam_to_velo
            self.velo_to_cam = np.linalg.inv(cam_to_velo)
        elif velo_to_cam is not None and cam_to_velo is None:
            self.velo_to_cam = velo_to_cam
            self.cam_to_velo = np.linalg.inv(velo_to_cam)
        else:
            self.cam_to_velo = cam_to_velo
            self.velo_to_cam = velo_to_cam

    @classmethod
    def from_json(cls, json_path: str, camera_key: str = "cam01") -> "CalibrationData":
        """
        从JSON文件加载标定数据（ONCE/Argoverse风格）

        Args:
            json_path: JSON文件路径
            camera_key: 相机键名

        Returns:
            CalibrationData对象
        """
        with open(json_path, "r") as f:
            data = json.load(f)

        calib_data = data.get(camera_key, data)

        intrinsic = np.array(calib_data.get("cam_intrinsic", calib_data.get("intrinsic", [])))
        distortion = np.array(calib_data.get("distortion", []))
        cam_to_velo = np.array(calib_data.get("cam_to_velo", []))

        if intrinsic.size == 0:
            intrinsic = None
        if distortion.size == 0:
            distortion = None
        if cam_to_velo.size == 0:
            cam_to_velo = None

        return cls(
            intrinsic=intrinsic,
            distortion=distortion,
            cam_to_velo=cam_to_velo if cam_to_velo.size > 0 else None,
        )

    @classmethod
    def from_kitti_calib(cls, calib_path: str) -> "CalibrationData":
        """
        从KITTI格式标定文件加载

        Args:
            calib_path: KITTI标定文件路径

        Returns:
            CalibrationData对象
        """
        calib_data = {}
        with open(calib_path, "r") as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                key, value = line.split(":", 1)
                calib_data[key.strip()] = np.array(
                    [float(x) for x in value.strip().split()]
                )

        # P2作为内参
        P2 = calib_data.get("P2", np.zeros(12)).reshape(3, 4)
        intrinsic = P2[:3, :3]

        # Tr_velo_to_cam
        Tr_velo_to_cam = calib_data.get("Tr_velo_to_cam", np.zeros(12)).reshape(3, 4)
        # 扩展为4x4
        velo_to_cam = np.eye(4)
        velo_to_cam[:3, :4] = Tr_velo_to_cam

        return cls(
            intrinsic=intrinsic,
            velo_to_cam=velo_to_cam,
        )

    def get_undistort_params(
        self, image_size: Tuple[int, int], alpha: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算去畸变参数

        Args:
            image_size: 图像尺寸 (w, h)
            alpha: 缩放因子 (0~1)，1=保留所有像素，0=裁剪黑色区域

        Returns:
            new_intrinsic: 新的内参矩阵
            roi: 有效区域 (x, y, w, h)
        """
        import cv2

        w, h = image_size
        new_intrinsic, roi = cv2.getOptimalNewCameraMatrix(
            self.intrinsic, self.distortion, (w, h), alpha, (w, h)
        )
        return new_intrinsic, roi
