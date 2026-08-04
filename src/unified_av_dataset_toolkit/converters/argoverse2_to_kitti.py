"""
Argoverse2 → KITTI 格式转换器

将Argoverse2数据集的3D目标检测标注转换为KITTI标准格式
支持类别映射、坐标变换、标定转换等功能
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .base import BaseConverter
from ..utils.kitti_format import KITTIObject, KITTICalibration, write_kitti_label
from ..utils.coordinate import CoordinateTransformer
from ..utils.io import ensure_dir, load_json


class Argoverse2ToKITTI(BaseConverter):
    """
    Argoverse2 → KITTI 3D目标检测格式转换器

    功能：
    - 读取Argoverse2的JSON标注和标定文件
    - 转换3D框坐标（雷达→相机坐标系）
    - 映射类别到KITTI标准类别
    - 生成KITTI格式的标注和标定文件

    输入目录结构：
        input_dir/
        ├── correspondence.json      # 帧对应关系
        └── {scene_id}/
            ├── calibration/         # 标定文件（txt格式）
            └── annotations/         # 标注文件

    输出目录结构：
        output_dir/
        ├── image_2/                 # 图像（可选，需另行准备）
        ├── label_2/                 # KITTI格式标注
        └── calib/                   # KITTI格式标定
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        correspondence_file: str = None,
        category_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        初始化Argoverse2→KITTI转换器

        Args:
            input_dir: Argoverse2数据集根目录
            output_dir: 输出KITTI格式数据的根目录
            correspondence_file: 帧对应关系JSON文件路径，None则在input_dir下查找
            category_mapping: 自定义类别映射表，None则使用默认映射
        """
        super().__init__(input_dir, output_dir, category_mapping)

        # 加载对应关系
        if correspondence_file is None:
            correspondence_file = self.input_dir / "correspondence.json"
        self.correspondence_file = Path(correspondence_file)
        self.correspondence = self._load_correspondence()

        # 创建输出目录结构
        self._create_output_structure(["label_2", "calib", "image_2"])

        self.logger.info(
            f"Argoverse2→KITTI 转换器初始化完成 | "
            f"输入: {self.input_dir} | 输出: {self.output_dir} | "
            f"场景数: {len(self.correspondence)}"
        )

    def _default_category_mapping(self) -> Dict[str, str]:
        """Argoverse2 → KITTI 默认类别映射"""
        return {
            "REGULAR_VEHICLE": "Car",
            "PEDESTRIAN": "Pedestrian",
            "LARGE_VEHICLE": "Truck",
            "WHEELED_DEVICE": "Cyclist",
            "BUS": "Misc",
            "BOX_TRUCK": "Truck",
            "TRUCK": "Truck",
            "BICYCLIST": "Cyclist",
            "MOTORCYCLIST": "Cyclist",
            "VEHICULAR_TRAILER": "Truck",
            "TRUCK_CAB": "Truck",
            "SCHOOL_BUS": "Misc",
            "ARTICULATED_BUS": "Misc",
            "MESSAGE_BOARD_TRAILER": "Truck",
            "WHEELED_RIDER": "Cyclist",
        }

    def _load_correspondence(self) -> Dict:
        """加载帧对应关系文件"""
        if not self.correspondence_file.exists():
            self.logger.warning(f"对应关系文件不存在: {self.correspondence_file}")
            return {}

        self.logger.info(f"加载对应关系文件: {self.correspondence_file}")
        with open(self.correspondence_file, "r") as f:
            data = json.load(f)
        self.logger.info(f"成功加载，共 {len(data)} 个样本")
        return data

    def _load_calibration(self, scene_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载标定文件

        Args:
            scene_id: 场景ID

        Returns:
            intrinsic: 相机内参矩阵 (3x3)
            velo_to_cam: 雷达到相机变换矩阵 (4x4)
        """
        calib_dir = self.input_dir / scene_id / "calibration"
        if not calib_dir.exists():
            self.logger.warning(f"标定目录不存在: {calib_dir}")
            return None, None

        # 查找标定文件（支持多种命名）
        calib_files = list(calib_dir.glob("*.txt"))
        if not calib_files:
            self.logger.warning(f"未找到标定文件: {calib_dir}")
            return None, None

        # 读取第一个标定文件（简化处理，实际可能有多个相机）
        calib_file = calib_files[0]
        calib_data = {}
        with open(calib_file, "r") as f:
            for line in f.readlines():
                line = line.strip()
                if not line or ":" not in line:
                    continue
                key, value = line.split(":", 1)
                values = [float(x) for x in value.strip().split()]
                calib_data[key.strip()] = values

        # 解析内参（假设为3x3矩阵，展平为9个值）
        intrinsic = np.eye(3)
        if "intrinsic" in calib_data and len(calib_data["intrinsic"]) >= 9:
            intrinsic = np.array(calib_data["intrinsic"][:9]).reshape(3, 3)

        # 解析外参（假设为4x4矩阵，展平为16个值）
        velo_to_cam = np.eye(4)
        if "extrinsic" in calib_data and len(calib_data["extrinsic"]) >= 16:
            velo_to_cam = np.array(calib_data["extrinsic"][:16]).reshape(4, 4)

        return intrinsic, velo_to_cam

    def _convert_box_3d(
        self,
        box_3d: np.ndarray,
        velo_to_cam: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        将3D框从雷达坐标系转换到相机坐标系

        Args:
            box_3d: [cx, cy, cz, l, w, h, heading] (雷达坐标系)
            velo_to_cam: 雷达到相机变换矩阵 (4x4)

        Returns:
            location: 3D框中心 (相机坐标系) [x, y, z]
            dimensions: 3D框尺寸 [h, w, l] (KITTI顺序)
            rotation_y: 绕相机Y轴的旋转角
        """
        cx, cy, cz, l, w, h, heading = box_3d

        # 中心点坐标变换
        center_velo = np.array([cx, cy, cz, 1.0])
        center_cam = velo_to_cam @ center_velo
        center_cam = center_cam[:3] / center_cam[3]

        # KITTI中location是底面中心，y方向需要加h/2（相机坐标系y向下）
        center_cam[1] += h / 2

        # 尺寸转换：雷达(l, w, h) → KITTI(h, w, l)
        dimensions = np.array([h, w, l], dtype=np.float32)

        # 旋转角转换：绕z轴的偏航角 → 绕相机y轴的旋转角
        # 由于坐标系变换，偏航角需要调整
        rotation_y = -np.pi / 2 - heading

        return center_cam, dimensions, rotation_y

    def _convert_annotations(
        self,
        annotations: List[Dict],
        intrinsic: np.ndarray,
        velo_to_cam: np.ndarray,
    ) -> List[KITTIObject]:
        """
        将Argoverse2标注转换为KITTI格式对象列表

        Args:
            annotations: Argoverse2标注列表
            intrinsic: 相机内参矩阵 (3x3)
            velo_to_cam: 雷达到相机变换矩阵 (4x4)

        Returns:
            KITTIObject对象列表
        """
        kitti_objects = []

        for anno in annotations:
            # 类别映射
            category = anno.get("category", "")
            mapped_category = self.map_category(category)
            if mapped_category is None:
                continue

            # 3D框坐标变换
            box_3d = np.array([
                anno.get("center", {}).get("x", 0),
                anno.get("center", {}).get("y", 0),
                anno.get("center", {}).get("z", 0),
                anno.get("length", 0),
                anno.get("width", 0),
                anno.get("height", 0),
                anno.get("heading", 0),
            ])

            location, dimensions, rotation_y = self._convert_box_3d(
                box_3d, velo_to_cam
            )

            # 计算alpha角
            alpha = CoordinateTransformer.calculate_alpha(location, rotation_y)

            # 计算2D框（投影）
            bbox_2d = CoordinateTransformer.project_3d_box_to_2d(
                location, dimensions, rotation_y, intrinsic
            )

            # 截断率和遮挡（Argoverse2中可能有，没有则设默认值）
            truncation = anno.get("truncation", 0.0)
            occlusion = anno.get("occlusion", 0)

            # 创建KITTI对象
            kitti_obj = KITTIObject(
                obj_type=mapped_category,
                truncation=truncation,
                occlusion=occlusion,
                alpha=alpha,
                bbox=bbox_2d,
                dimensions=dimensions,
                location=location,
                rotation_y=rotation_y,
            )
            kitti_objects.append(kitti_obj)

        return kitti_objects

    def convert(self) -> None:
        """执行Argoverse2→KITTI完整转换"""
        self.logger.info("开始转换 Argoverse2 → KITTI...")

        total_scenes = len(self.correspondence)
        converted_scenes = 0
        total_frames = 0

        for scene_id, frame_info in self.correspondence.items():
            # 加载标定
            intrinsic, velo_to_cam = self._load_calibration(scene_id)
            if intrinsic is None or velo_to_cam is None:
                self.logger.warning(f"跳过场景 {scene_id}: 无法加载标定")
                continue

            # 创建KITTI标定对象并保存
            kitti_calib = KITTICalibration.from_intrinsic_and_extrinsic(
                intrinsic, velo_to_cam
            )
            calib_save_path = self.output_dir / "calib" / f"{scene_id}.txt"
            calib_save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(calib_save_path, "w") as f:
                f.write(kitti_calib.to_kitti_format())

            # 处理标注（简化：假设标注在annotations目录下）
            anno_dir = self.input_dir / scene_id / "annotations"
            if anno_dir.exists():
                anno_files = list(anno_dir.glob("*.json"))
                for anno_file in anno_files:
                    frame_id = anno_file.stem

                    # 加载标注
                    with open(anno_file, "r") as f:
                        anno_data = json.load(f)

                    annotations = anno_data.get("annotations", [])
                    if not annotations:
                        continue

                    # 转换标注
                    kitti_objects = self._convert_annotations(
                        annotations, intrinsic, velo_to_cam
                    )

                    # 保存KITTI标注
                    label_save_path = self.output_dir / "label_2" / f"{frame_id}.txt"
                    write_kitti_label(str(label_save_path), kitti_objects)

                    total_frames += 1

            converted_scenes += 1
            self.log_progress(converted_scenes, total_scenes, prefix="场景转换")

        self.logger.info(
            f"转换完成！共处理 {converted_scenes}/{total_scenes} 个场景，"
            f"{total_frames} 帧"
        )
        self.logger.info(f"输出目录: {self.output_dir}")
