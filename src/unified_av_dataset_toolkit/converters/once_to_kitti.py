"""
ONCE → KITTI 格式转换器

将ONCE（One millioN sCenEs）数据集的3D目标检测标注转换为KITTI标准格式
支持图像去畸变、2D框去畸变、3D坐标变换、标定转换等功能
"""

import json
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .base import BaseConverter
from ..utils.kitti_format import KITTIObject, KITTICalibration, write_kitti_label
from ..utils.coordinate import CoordinateTransformer
from ..utils.calibration import CalibrationData
from ..utils.io import ensure_dir


class ONCE2KITTI(BaseConverter):
    """
    ONCE → KITTI 3D目标检测格式转换器

    功能：
    - 读取ONCE数据集的JSON标注（含标定、2D框、3D框）
    - 对图像和2D框进行去畸变处理
    - 转换3D框坐标（雷达→相机坐标系）
    - 映射类别到KITTI标准类别
    - 生成KITTI格式的标注、标定和图像

    输入目录结构：
        input_root/
        ├── train/
        │   └── {scene_id}/
        │       ├── cam01/           # 相机图像
        │       └── {scene_id}.json  # 标注文件
        └── val/
            └── ...

    输出目录结构：
        output_root/
        ├── images/                  # 去畸变后的图像
        ├── label/                   # KITTI格式标注
        └── calib/                   # KITTI格式标定
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        camera_name: str = "cam01",
        category_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        初始化ONCE→KITTI转换器

        Args:
            input_dir: ONCE数据集根目录（包含train/val子目录）
            output_dir: 输出KITTI格式数据的根目录
            camera_name: 使用的相机名称（默认cam01）
            category_mapping: 自定义类别映射表，None则使用默认映射
        """
        super().__init__(input_dir, output_dir, category_mapping)

        self.camera_name = camera_name

        # 创建输出目录结构
        self._create_output_structure(["images", "label", "calib"])

        self.logger.info(
            f"ONCE→KITTI 转换器初始化完成 | "
            f"输入: {self.input_dir} | 输出: {self.output_dir} | "
            f"相机: {camera_name}"
        )

    def _default_category_mapping(self) -> Dict[str, str]:
        """ONCE → KITTI 默认类别映射"""
        return {
            "Car": "Car",
            "Truck": "Truck",
            "Bus": "Car",  # KITTI中没有Bus类别，映射为Car
            "Pedestrian": "Pedestrian",
            "Motorcyclist": "Cyclist",
            "Tricyclist": "Cyclist",
            "Barrier": "DontCare",
            "Traffic_Cone": "DontCare",
            "Cyclist": "Cyclist",
        }

    def _load_calibration(self, calib_data: Dict) -> CalibrationData:
        """
        从ONCE标注中加载标定参数

        Args:
            calib_data: 标定数据字典

        Returns:
            CalibrationData对象
        """
        cam_data = calib_data.get(self.camera_name, {})

        intrinsic = np.array(cam_data.get("cam_intrinsic", []))
        distortion = np.array(cam_data.get("distortion", []))
        cam_to_velo = np.array(cam_data.get("cam_to_velo", []))

        return CalibrationData(
            intrinsic=intrinsic if intrinsic.size > 0 else None,
            distortion=distortion if distortion.size > 0 else None,
            cam_to_velo=cam_to_velo if cam_to_velo.size > 0 else None,
        )

    def _undistort_image_and_bboxes(
        self,
        image_path: Path,
        bboxes: List[np.ndarray],
        calib: CalibrationData,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """
        对图像和2D框进行去畸变处理

        Args:
            image_path: 图像文件路径
            bboxes: 原始2D框列表，每个框为 [x1, y1, x2, y2]
            calib: 标定数据

        Returns:
            undistorted_img: 去畸变后的图像
            new_intrinsic: 去畸变后的内参矩阵
            undistorted_bboxes: 去畸变后的2D框列表
        """
        img = cv2.imread(str(image_path))
        if img is None:
            self.logger.warning(f"无法读取图像: {image_path}")
            return None, None, []

        h, w = img.shape[:2]

        # 计算去畸变参数
        new_intrinsic, _ = calib.get_undistort_params((w, h), alpha=1.0)

        # 去畸变图像
        undistorted_img = cv2.undistort(
            img, calib.intrinsic, calib.distortion, None, new_intrinsic
        )

        # 对每个2D框的四个角点进行去畸变
        undistorted_bboxes = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox

            # 四个角点
            points = np.array([
                [[x1, y1]],
                [[x2, y1]],
                [[x1, y2]],
                [[x2, y2]],
            ], dtype=np.float32)

            undistorted_points = cv2.undistortPoints(
                points, calib.intrinsic, calib.distortion, P=new_intrinsic
            )
            undistorted_points = undistorted_points.reshape(-1, 2)

            # 计算去畸变后的边界框
            x1_new = np.min(undistorted_points[:, 0])
            y1_new = np.min(undistorted_points[:, 1])
            x2_new = np.max(undistorted_points[:, 0])
            y2_new = np.max(undistorted_points[:, 1])

            undistorted_bboxes.append(
                np.array([x1_new, y1_new, x2_new, y2_new], dtype=np.float32)
            )

        return undistorted_img, new_intrinsic, undistorted_bboxes

    def _convert_box_3d(
        self,
        box_3d: List[float],
        calib: CalibrationData,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        将3D框从雷达坐标系转换到相机坐标系

        Args:
            box_3d: [cx, cy, cz, l, w, h, theta] (雷达坐标系)
            calib: 标定数据

        Returns:
            location: 3D框中心 (相机坐标系) [x, y, z]
            dimensions: 3D框尺寸 [h, w, l] (KITTI顺序)
            rotation_y: 绕相机Y轴的旋转角
        """
        cx, cy, cz, l, w, h, theta = box_3d

        # 中心点坐标变换：雷达 → 相机
        center_velo = np.array([cx, cy, cz, 1.0])
        center_cam = calib.velo_to_cam @ center_velo
        center_cam = center_cam[:3] / center_cam[3]

        # KITTI中location是底面中心，y方向需要加h/2（相机坐标系y向下）
        center_cam[1] += h / 2

        # 尺寸转换：雷达(l, w, h) → KITTI(h, w, l)
        dimensions = np.array([h, w, l], dtype=np.float32)

        # 旋转角转换：绕z轴的偏航角 → 绕相机y轴的旋转角
        # ONCE雷达坐标系: x向左, y向后, z向上
        # 相机坐标系: x向右, y向下, z向前
        rotation_y = -(np.pi / 4) - theta

        return center_cam, dimensions, rotation_y

    def _process_frame(
        self,
        frame: Dict,
        scene_id: str,
        scene_path: Path,
        calib: CalibrationData,
    ) -> bool:
        """
        处理单帧数据

        Args:
            frame: 帧数据字典
            scene_id: 场景ID
            scene_path: 场景目录路径
            calib: 标定数据

        Returns:
            是否成功处理
        """
        frame_id = frame.get("frame_id", "")

        # 检查是否有标注
        if "annos" not in frame:
            self.logger.debug(f"帧 {frame_id} 无标注，跳过")
            return False

        annos = frame["annos"]

        # 构建图像路径
        img_path = scene_path / self.camera_name / f"{frame_id}.jpg"
        if not img_path.exists():
            self.logger.warning(f"图像不存在: {img_path}")
            return False

        # 收集有效2D框
        original_bboxes = []
        valid_indices = []

        for i in range(len(annos.get("names", []))):
            class_name = annos["names"][i]
            bbox_2d = annos["boxes_2d"].get(self.camera_name, [[]])[i]

            # 检查2D框是否有效（没有-1）
            if any(coord == -1 for coord in bbox_2d):
                continue

            # 只处理支持的类别
            if self.map_category(class_name) is None:
                continue

            original_bboxes.append(np.array(bbox_2d, dtype=np.float32))
            valid_indices.append(i)

        if not valid_indices:
            self.logger.debug(f"帧 {frame_id} 无有效标注，跳过")
            return False

        # 去畸变
        undistorted_img, new_intrinsic, undistorted_bboxes = self._undistort_image_and_bboxes(
            img_path, original_bboxes, calib
        )
        if undistorted_img is None:
            return False

        # 创建输出目录
        output_scene_dir = self.output_dir / "images" / scene_id / self.camera_name
        output_scene_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "label" / scene_id / self.camera_name).mkdir(parents=True, exist_ok=True)
        (self.output_dir / "calib" / scene_id / self.camera_name).mkdir(parents=True, exist_ok=True)

        # 保存去畸变后的图像
        output_img_path = self.output_dir / "images" / scene_id / self.camera_name / f"{frame_id}.jpg"
        cv2.imwrite(str(output_img_path), undistorted_img)

        # 处理标注
        kitti_objects = []

        for idx, valid_idx in enumerate(valid_indices):
            class_name = annos["names"][valid_idx]
            bbox_2d = undistorted_bboxes[idx]
            box_3d = annos["boxes_3d"][valid_idx]

            # 3D坐标变换
            location, dimensions, rotation_y = self._convert_box_3d(box_3d, calib)

            # 计算alpha角
            alpha = CoordinateTransformer.calculate_alpha(location, rotation_y)

            # 截断率和遮挡（ONCE中没有这些信息，设为默认值）
            truncation = 0.0
            occlusion = 0

            # 创建KITTI对象
            kitti_obj = KITTIObject(
                obj_type=self.map_category(class_name),
                truncation=truncation,
                occlusion=occlusion,
                alpha=alpha,
                bbox=bbox_2d,
                dimensions=dimensions,
                location=location,
                rotation_y=rotation_y,
            )
            kitti_objects.append(kitti_obj)

        # 保存标注
        label_path = self.output_dir / "label" / scene_id / self.camera_name / f"{frame_id}.txt"
        write_kitti_label(str(label_path), kitti_objects)

        # 保存标定
        kitti_calib = KITTICalibration.from_intrinsic_and_extrinsic(
            new_intrinsic, calib.velo_to_cam
        )
        calib_path = self.output_dir / "calib" / scene_id / self.camera_name / f"{frame_id}.txt"
        with open(calib_path, "w") as f:
            f.write(kitti_calib.to_kitti_format())

        return True

    def _process_scene(self, scene_path: Path, split: str) -> int:
        """
        处理单个场景

        Args:
            scene_path: 场景目录路径
            split: 数据集划分（train/val）

        Returns:
            处理的帧数
        """
        scene_id = scene_path.name
        json_path = scene_path / f"{scene_id}.json"

        if not json_path.exists():
            self.logger.warning(f"标注文件不存在: {json_path}")
            return 0

        self.logger.info(f"处理场景: {scene_id} ({split})")

        # 加载JSON数据
        with open(json_path, "r") as f:
            data = json.load(f)

        # 加载标定
        calib = self._load_calibration(data.get("calib", {}))
        if calib.intrinsic is None:
            self.logger.warning(f"场景 {scene_id} 无法加载标定，跳过")
            return 0

        # 处理每一帧
        frames = data.get("frames", [])
        processed_frames = 0

        for frame in frames:
            if self._process_frame(frame, scene_id, scene_path, calib):
                processed_frames += 1

        self.logger.info(f"场景 {scene_id} 处理完成，共 {processed_frames} 帧")
        return processed_frames

    def convert(self, splits: List[str] = None) -> None:
        """
        执行ONCE→KITTI完整转换

        Args:
            splits: 要处理的数据集划分，默认处理train和val
        """
        if splits is None:
            splits = ["train", "val"]

        self.logger.info("开始转换 ONCE → KITTI...")
        total_frames = 0
        total_scenes = 0

        for split in splits:
            split_path = self.input_dir / split
            if not split_path.exists():
                self.logger.warning(f"{split} 目录不存在，跳过")
                continue

            self.logger.info(f"处理 {split} 划分...")
            scene_dirs = [d for d in split_path.iterdir() if d.is_dir()]

            for scene_dir in scene_dirs:
                frames = self._process_scene(scene_dir, split)
                total_frames += frames
                total_scenes += 1

        self.logger.info(
            f"转换完成！共处理 {total_scenes} 个场景，{total_frames} 帧"
        )
        self.logger.info(f"输出目录: {self.output_dir}")
