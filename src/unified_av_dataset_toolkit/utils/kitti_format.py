"""
KITTI标注格式处理模块
提供KITTI 3D目标检测标注格式的读写、数据结构定义等通用功能
支持KITTI标准格式：type truncation occlusion alpha bbox(4) dimensions(3) location(3) rotation_y score
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from pathlib import Path


@dataclass
class KITTIObject:
    """
    KITTI格式3D目标数据结构

    Attributes:
        obj_type: 目标类别 (Car, Pedestrian, Cyclist, Truck, Van, Tram, Misc, DontCare)
        truncation: 截断率 (0~1)
        occlusion: 遮挡等级 (0=完全可见, 1=部分遮挡, 2=大部分遮挡, 3=未知)
        alpha: 观察角 [-pi, pi]
        bbox: 2D边界框 [x1, y1, x2, y2] (像素坐标)
        dimensions: 3D尺寸 [h, w, l] (米)
        location: 3D位置 [x, y, z] (相机坐标系，米)
        rotation_y: 绕相机Y轴的旋转角 [-pi, pi]
        score: 置信度分数 (可选，检测结果用)
    """
    obj_type: str
    truncation: float
    occlusion: int
    alpha: float
    bbox: np.ndarray  # [x1, y1, x2, y2]
    dimensions: np.ndarray  # [h, w, l]
    location: np.ndarray  # [x, y, z]
    rotation_y: float
    score: float = 0.0

    def to_kitti_line(self) -> str:
        """转换为KITTI格式标注行"""
        return (
            f"{self.obj_type} {self.truncation:.2f} {self.occlusion:d} {self.alpha:.6f} "
            f"{self.bbox[0]:.2f} {self.bbox[1]:.2f} {self.bbox[2]:.2f} {self.bbox[3]:.2f} "
            f"{self.dimensions[0]:.2f} {self.dimensions[1]:.2f} {self.dimensions[2]:.2f} "
            f"{self.location[0]:.2f} {self.location[1]:.2f} {self.location[2]:.2f} "
            f"{self.rotation_y:.6f} {self.score:.2f}"
        )

    @classmethod
    def from_kitti_line(cls, line: str) -> Optional["KITTIObject"]:
        """从KITTI格式标注行解析对象"""
        parts = line.strip().split()
        if len(parts) < 15:
            return None

        try:
            obj_type = parts[0]
            truncation = float(parts[1])
            occlusion = int(parts[2])
            alpha = float(parts[3])
            bbox = np.array([float(parts[4]), float(parts[5]),
                             float(parts[6]), float(parts[7])], dtype=np.float32)
            dimensions = np.array([float(parts[8]), float(parts[9]),
                                   float(parts[10])], dtype=np.float32)
            location = np.array([float(parts[11]), float(parts[12]),
                                 float(parts[13])], dtype=np.float32)
            rotation_y = float(parts[14])
            score = float(parts[15]) if len(parts) > 15 else 0.0

            return cls(
                obj_type=obj_type,
                truncation=truncation,
                occlusion=occlusion,
                alpha=alpha,
                bbox=bbox,
                dimensions=dimensions,
                location=location,
                rotation_y=rotation_y,
                score=score,
            )
        except (ValueError, IndexError):
            return None


@dataclass
class KITTICalibration:
    """
    KITTI格式标定数据结构

    Attributes:
        P0-P3: 相机投影矩阵 (3x4)，P2为左侧彩色相机
        R0_rect: 矫正矩阵 (3x3)
        Tr_velo_to_cam: 雷达到相机变换矩阵 (3x4)
        Tr_imu_to_velo: IMU到雷达变换矩阵 (3x4)
    """
    P0: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    P3: np.ndarray
    R0_rect: np.ndarray
    Tr_velo_to_cam: np.ndarray
    Tr_imu_to_velo: np.ndarray

    def to_kitti_format(self) -> str:
        """转换为KITTI标定文件格式字符串"""
        lines = []
        lines.append(f"P0: {' '.join(map(str, self.P0.reshape(-1)))}")
        lines.append(f"P1: {' '.join(map(str, self.P1.reshape(-1)))}")
        lines.append(f"P2: {' '.join(map(str, self.P2.reshape(-1)))}")
        lines.append(f"P3: {' '.join(map(str, self.P3.reshape(-1)))}")
        lines.append(f"R0_rect: {' '.join(map(str, self.R0_rect.reshape(-1)))}")
        lines.append(f"Tr_velo_to_cam: {' '.join(map(str, self.Tr_velo_to_cam.reshape(-1)))}")
        lines.append(f"Tr_imu_to_velo: {' '.join(map(str, self.Tr_imu_to_velo.reshape(-1)))}")
        return "\n".join(lines)

    @classmethod
    def from_intrinsic_and_extrinsic(
        cls,
        intrinsic: np.ndarray,
        velo_to_cam: np.ndarray,
    ) -> "KITTICalibration":
        """
        从相机内参和雷达到相机外参构建KITTI标定对象

        Args:
            intrinsic: 相机内参矩阵 (3x3)
            velo_to_cam: 雷达到相机变换矩阵 (4x4 或 3x4)
        """
        # 确保velo_to_cam是3x4
        if velo_to_cam.shape == (4, 4):
            velo_to_cam_3x4 = velo_to_cam[:3, :4]
        else:
            velo_to_cam_3x4 = velo_to_cam

        # P0-P1置0（单目场景）
        P0 = np.zeros((3, 4))
        P1 = np.zeros((3, 4))

        # P2: 内参矩阵扩展为3x4
        P2 = np.zeros((3, 4))
        P2[:3, :3] = intrinsic

        P3 = np.zeros((3, 4))

        # R0_rect: 单位矩阵
        R0_rect = np.eye(3)

        # Tr_imu_to_velo: 置0
        Tr_imu_to_velo = np.zeros((3, 4))

        return cls(
            P0=P0,
            P1=P1,
            P2=P2,
            P3=P3,
            R0_rect=R0_rect,
            Tr_velo_to_cam=velo_to_cam_3x4,
            Tr_imu_to_velo=Tr_imu_to_velo,
        )


def read_kitti_label(label_path: str) -> List[KITTIObject]:
    """
    读取KITTI格式标注文件

    Args:
        label_path: 标注文件路径

    Returns:
        KITTIObject对象列表
    """
    objects = []
    label_path = Path(label_path)
    if not label_path.exists():
        return objects

    with open(label_path, "r") as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            obj = KITTIObject.from_kitti_line(line)
            if obj is not None:
                objects.append(obj)
    return objects


def write_kitti_label(label_path: str, objects: List[KITTIObject]) -> None:
    """
    写入KITTI格式标注文件

    Args:
        label_path: 标注文件保存路径
        objects: KITTIObject对象列表
    """
    label_path = Path(label_path)
    label_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [obj.to_kitti_line() for obj in objects]
    with open(label_path, "w") as f:
        f.write("\n".join(lines))
