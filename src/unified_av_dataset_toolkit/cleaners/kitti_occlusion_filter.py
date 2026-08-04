"""
KITTI标注遮挡过滤工具

基于x-z欧式距离排序，计算2D遮挡率，过滤严重遮挡的目标
支持按类别设置不同的遮挡阈值
"""

import numpy as np
import shutil
from pathlib import Path
from typing import List, Dict, Tuple
import logging

from ..utils.kitti_format import KITTIObject, read_kitti_label, write_kitti_label
from ..utils.io import ensure_dir


class KITTIOcclusionFilter:
    """
    KITTI标注遮挡过滤器

    原理：
    1. 按x-z欧式距离从小到大排序（距离越小越近）
    2. 遍历每个目标，计算其被近处目标的遮挡率
    3. 若遮挡率超过阈值，则过滤该目标

    特点：
    - 按类别设置不同遮挡阈值
    - 支持x-z欧式距离排序（更准确的远近判断）
    - 保留原始KITTI格式输出
    """

    # 默认遮挡率阈值（按类别）
    DEFAULT_THRESHOLDS = {
        "Pedestrian": 0.70,
        "Cyclist": 0.75,
        "Car": 0.80,
        "Van": 0.80,
        "Truck": 0.85,
        "Tram": 0.85,
        "Misc": 0.85,
        "default": 0.75,
    }

    def __init__(
        self,
        category_thresholds: Dict[str, float] = None,
        verbose: bool = False,
    ):
        """
        初始化遮挡过滤器

        Args:
            category_thresholds: 各类别的遮挡阈值字典，None则使用默认值
            verbose: 是否打印详细信息
        """
        self.thresholds = self.DEFAULT_THRESHOLDS.copy()
        if category_thresholds:
            self.thresholds.update(category_thresholds)
        self.verbose = verbose

        self.logger = logging.getLogger("KITTIOcclusionFilter")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s: %(message)s",
                datefmt="%H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    def get_threshold(self, category: str) -> float:
        """
        获取指定类别的遮挡阈值

        Args:
            category: 类别名

        Returns:
            遮挡阈值
        """
        return self.thresholds.get(category, self.thresholds["default"])

    @staticmethod
    def calculate_occlusion_rate(
        occluded_bbox: np.ndarray,
        occluder_bbox: np.ndarray,
    ) -> float:
        """
        计算被遮挡框被遮挡物框的遮挡率

        Args:
            occluded_bbox: 被遮挡框 [x1, y1, x2, y2]（远处目标）
            occluder_bbox: 遮挡物框 [x1, y1, x2, y2]（近处目标）

        Returns:
            遮挡率 (0~1)
        """
        x1_min, y1_min, x1_max, y1_max = occluded_bbox
        x2_min, y2_min, x2_max, y2_max = occluder_bbox

        # 计算交集面积
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        inter_area = max(0.0, inter_x_max - inter_x_min) * max(0.0, inter_y_max - inter_y_min)

        # 计算被遮挡框面积（加绝对值，防标注异常）
        occluded_width = abs(x1_max - x1_min)
        occluded_height = abs(y1_max - y1_min)
        occluded_area = occluded_width * occluded_height

        # 避免除零
        if occluded_area <= 1e-9:
            return 0.0

        return inter_area / occluded_area

    @staticmethod
    def calculate_distance(obj: KITTIObject) -> float:
        """
        计算目标到相机的x-z平面欧式距离

        Args:
            obj: KITTI目标对象

        Returns:
            距离（米）
        """
        x = obj.location[0]
        z = obj.location[2]
        return np.sqrt(x**2 + z**2)

    def filter_objects(self, objects: List[KITTIObject]) -> Tuple[List[KITTIObject], List[Dict]]:
        """
        过滤严重遮挡的目标

        Args:
            objects: KITTI目标列表

        Returns:
            filtered_objects: 过滤后的目标列表
            filtered_records: 被过滤目标的详细记录
        """
        if not objects:
            return [], []

        # 按x-z欧式距离从小到大排序（距离越小越近）
        objects_with_dist = [(obj, self.calculate_distance(obj)) for obj in objects]
        objects_sorted = sorted(objects_with_dist, key=lambda x: x[1])

        if self.verbose:
            self.logger.info("排序后目标（近→远）：")
            for i, (obj, dist) in enumerate(objects_sorted):
                self.logger.info(
                    f"  第{i+1}个：{obj.obj_type}，距离={dist:.1f}m "
                    f"(x={obj.location[0]:.1f}m, z={obj.location[2]:.1f}m)"
                )

        kept_objects = []
        filtered_records = []

        for current_obj, current_dist in objects_sorted:
            current_type = current_obj.obj_type
            current_bbox = current_obj.bbox
            threshold = self.get_threshold(current_type)

            # 检查是否被近处目标严重遮挡
            is_occluded = False
            occluder_info = None

            for kept_obj, kept_dist in kept_objects:
                occlusion_rate = self.calculate_occlusion_rate(
                    occluded_bbox=current_bbox,
                    occluder_bbox=kept_obj.bbox,
                )

                if occlusion_rate >= threshold:
                    is_occluded = True
                    occluder_info = {
                        "type": kept_obj.obj_type,
                        "distance": kept_dist,
                        "occlusion_rate": occlusion_rate,
                    }
                    break

            if is_occluded:
                filtered_records.append({
                    "type": current_type,
                    "distance": current_dist,
                    "x": current_obj.location[0],
                    "z": current_obj.location[2],
                    "occluder_type": occluder_info["type"],
                    "occluder_distance": occluder_info["distance"],
                    "occlusion_rate": occluder_info["occlusion_rate"],
                    "threshold": threshold,
                })
                continue

            kept_objects.append((current_obj, current_dist))

        # 提取目标对象
        result_objects = [obj for obj, _ in kept_objects]

        if self.verbose and filtered_records:
            self.logger.info(f"过滤结果（共{len(filtered_records)}个）：")
            for i, rec in enumerate(filtered_records, 1):
                self.logger.info(
                    f"  {i}. {rec['type']}（距离={rec['distance']:.1f}m）"
                    f"被 {rec['occluder_type']}（距离={rec['occluder_distance']:.1f}m）遮挡，"
                    f"遮挡率{rec['occlusion_rate']:.2f}≥阈值{rec['threshold']}"
                )

        return result_objects, filtered_records

    def process_file(
        self,
        input_path: str,
        output_path: str,
    ) -> Tuple[int, int]:
        """
        处理单个标注文件

        Args:
            input_path: 输入标注文件路径
            output_path: 输出标注文件路径

        Returns:
            original_count: 原始目标数
            filtered_count: 过滤后目标数
        """
        objects = read_kitti_label(input_path)
        if not objects:
            # 空文件直接复制
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(input_path, output_path)
            return 0, 0

        filtered_objects, _ = self.filter_objects(objects)
        write_kitti_label(output_path, filtered_objects)

        return len(objects), len(filtered_objects)

    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        copy_calib: bool = True,
    ) -> Dict:
        """
        批量处理目录下的所有标注文件

        Args:
            input_dir: 输入根目录（包含场景文件夹，每个场景下有label_2和calib）
            output_dir: 输出根目录
            copy_calib: 是否同时拷贝calib文件夹

        Returns:
            统计信息字典
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        ensure_dir(str(output_dir))

        # 获取所有场景文件夹
        scene_dirs = [d for d in input_dir.iterdir() if d.is_dir()]
        if not scene_dirs:
            # 直接是label目录的情况
            label_dir = input_dir / "label_2"
            if label_dir.exists():
                scene_dirs = [input_dir]

        total_scenes = len(scene_dirs)
        total_original = 0
        total_filtered = 0
        total_files = 0

        for scene_idx, scene_dir in enumerate(scene_dirs, 1):
            scene_name = scene_dir.name
            input_label_dir = scene_dir / "label_2"

            if not input_label_dir.exists():
                # 尝试直接在场景目录下找txt文件
                label_files = list(scene_dir.glob("*.txt"))
                if not label_files:
                    self.logger.warning(
                        f"场景 {scene_name} 缺少 label_2 文件夹，跳过"
                    )
                    continue
                input_label_dir = scene_dir

            # 创建输出目录
            output_scene_dir = output_dir / scene_name
            output_label_dir = output_scene_dir / "label_2"
            ensure_dir(str(output_label_dir))

            # 拷贝calib文件夹
            if copy_calib:
                input_calib_dir = scene_dir / "calib"
                if input_calib_dir.exists():
                    output_calib_dir = output_scene_dir / "calib"
                    if output_calib_dir.exists():
                        shutil.rmtree(output_calib_dir)
                    shutil.copytree(input_calib_dir, output_calib_dir)

            # 处理标注文件
            label_files = list(input_label_dir.glob("*.txt"))
            for label_file in label_files:
                output_file = output_label_dir / label_file.name
                original, filtered = self.process_file(str(label_file), str(output_file))
                total_original += original
                total_filtered += filtered
                total_files += 1

            if scene_idx % 10 == 0 or scene_idx == total_scenes:
                self.logger.info(
                    f"处理进度: {scene_idx}/{total_scenes} 个场景"
                )

        stats = {
            "total_scenes": total_scenes,
            "total_files": total_files,
            "total_original_objects": total_original,
            "total_filtered_objects": total_filtered,
            "filter_ratio": (total_original - total_filtered) / total_original if total_original > 0 else 0,
        }

        self.logger.info(
            f"处理完成！场景数: {stats['total_scenes']}, "
            f"文件数: {stats['total_files']}, "
            f"原始目标: {stats['total_original_objects']}, "
            f"过滤后: {stats['total_filtered_objects']}, "
            f"过滤比例: {stats['filter_ratio']:.1%}"
        )

        return stats
