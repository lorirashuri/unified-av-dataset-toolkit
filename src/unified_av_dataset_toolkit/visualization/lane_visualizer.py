"""
3D车道线可视化工具

支持将3D车道线投影到2D图像上进行可视化
支持多种颜色、线宽配置
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from ..utils.coordinate import CoordinateTransformer


# 默认颜色配置
DEFAULT_COLORS = [
    (0, 0, 255),      # 红色
    (0, 255, 0),      # 绿色
    (255, 0, 0),      # 蓝色
    (0, 255, 255),    # 黄色
    (255, 0, 255),    # 品红
    (255, 255, 0),    # 青色
    (128, 0, 255),    # 紫色
    (0, 128, 255),    # 橙色
]


class LaneVisualizer:
    """
    3D车道线可视化器

    功能：
    - 将3D车道线投影到2D图像
    - 支持多种颜色配置
    - 支持车道线类型着色
    - 支持缺失标注提示
    - 批量可视化
    """

    def __init__(
        self,
        line_color: Tuple[int, int, int] = (0, 0, 255),
        line_thickness: int = 2,
        use_type_color: bool = False,
        show_title: bool = True,
    ):
        """
        初始化车道线可视化器

        Args:
            line_color: 默认车道线颜色 (BGR)
            line_thickness: 线宽
            use_type_color: 是否按车道线类型使用不同颜色
            show_title: 是否显示标题
        """
        self.line_color = line_color
        self.line_thickness = line_thickness
        self.use_type_color = use_type_color
        self.show_title = show_title

    def project_3d_to_2d(
        self,
        points_3d: np.ndarray,
        intrinsic: np.ndarray,
    ) -> np.ndarray:
        """
        将3D点投影到2D图像平面

        Args:
            points_3d: 3D点 (N, 3) [x, y, z]
            intrinsic: 相机内参矩阵 (3x3)

        Returns:
            2D像素坐标 (N, 2) [u, v]
        """
        points_2d, _ = CoordinateTransformer.cam_to_image(points_3d, intrinsic)
        return points_2d.astype(np.int32)

    def get_lane_color(self, lane_idx: int, lane_type: int = None) -> Tuple[int, int, int]:
        """
        获取车道线颜色

        Args:
            lane_idx: 车道线索引
            lane_type: 车道线类型

        Returns:
            颜色 (BGR)
        """
        if self.use_type_color and lane_type is not None:
            color_idx = lane_type % len(DEFAULT_COLORS)
            return DEFAULT_COLORS[color_idx]
        else:
            color_idx = lane_idx % len(DEFAULT_COLORS)
            return DEFAULT_COLORS[color_idx]

    def draw_lane(
        self,
        img: np.ndarray,
        points_3d: np.ndarray,
        intrinsic: np.ndarray,
        color: Tuple[int, int, int] = None,
    ) -> np.ndarray:
        """
        在图像上绘制单条3D车道线

        Args:
            img: 图像
            points_3d: 3D车道线点 (N, 3)
            intrinsic: 相机内参矩阵 (3x3)
            color: 颜色，None则使用默认颜色

        Returns:
            绘制后的图像
        """
        if color is None:
            color = self.line_color

        if len(points_3d) < 2:
            return img

        # 投影到2D
        points_2d = self.project_3d_to_2d(points_3d, intrinsic)

        # 筛选在图像范围内的点
        h, w = img.shape[:2]
        valid_points = []
        for (u, v) in points_2d:
            if 0 <= u < w and 0 <= v < h:
                valid_points.append((int(u), int(v)))

        if len(valid_points) < 2:
            return img

        # 绘制车道线
        for i in range(len(valid_points) - 1):
            cv2.line(
                img,
                valid_points[i],
                valid_points[i + 1],
                color,
                self.line_thickness,
            )

        return img

    def visualize_lanes(
        self,
        image: np.ndarray,
        lanes: List[Dict],
        intrinsic: np.ndarray,
        title: str = "",
    ) -> np.ndarray:
        """
        可视化多条车道线

        Args:
            image: 原始图像
            lanes: 车道线列表，每条包含points_3d和type
            intrinsic: 相机内参矩阵 (3x3)
            title: 标题文本

        Returns:
            可视化后的图像
        """
        result = image.copy()

        for lane_idx, lane in enumerate(lanes):
            points_3d = np.array(lane.get("points_3d", lane.get("points", [])))
            lane_type = lane.get("type", 0)

            color = self.get_lane_color(lane_idx, lane_type)
            result = self.draw_lane(result, points_3d, intrinsic, color)

        # 绘制标题
        if self.show_title and title:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2

            # 半透明背景
            (text_w, text_h), _ = cv2.getTextSize(title, font, font_scale, thickness)
            overlay = result.copy()
            cv2.rectangle(overlay, (0, 0), (text_w + 20, text_h + 20), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)

            cv2.putText(
                result, title, (10, text_h + 10),
                font, font_scale, (255, 255, 255), thickness
            )

        return result

    def visualize_from_file(
        self,
        image_path: str,
        annotation_path: str,
        output_path: str = None,
        title: str = "",
    ) -> Optional[np.ndarray]:
        """
        从文件加载并可视化车道线

        Args:
            image_path: 图像文件路径
            annotation_path: 标注文件路径（JSON格式，包含lanes和calibration）
            output_path: 保存路径，None则不保存
            title: 标题

        Returns:
            可视化后的图像，失败返回None
        """
        # 读取图像
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        # 读取标注
        if not Path(annotation_path).exists():
            # 标注文件不存在，显示Missing
            result = img.copy()
            if self.show_title:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2

                overlay = result.copy()
                cv2.rectangle(overlay, (0, 0), (250, 60), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, result, 0.3, 0, result)

                if title:
                    cv2.putText(result, title, (10, 30), font, font_scale, (255, 255, 255), thickness)
                cv2.putText(result, "(Missing)", (10, 55), font, 0.6, (0, 0, 255), thickness)
            return result

        with open(annotation_path, "r") as f:
            annotation = json.load(f)

        # 提取内参
        intrinsic = np.array(annotation.get("calibration", annotation.get("intrinsic", [])))
        if intrinsic.size == 0:
            return img

        if intrinsic.shape == (9,):
            intrinsic = intrinsic.reshape(3, 3)

        # 提取车道线
        lanes = annotation.get("lanes", annotation.get("lane_lines", []))

        # 可视化
        result = self.visualize_lanes(img, lanes, intrinsic, title)

        # 保存
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, result)

        return result

    def batch_visualize(
        self,
        image_dir: str,
        annotation_dir: str,
        output_dir: str,
        image_suffix: str = ".jpg",
    ) -> int:
        """
        批量可视化车道线

        Args:
            image_dir: 图像目录
            annotation_dir: 标注目录
            output_dir: 输出目录
            image_suffix: 图像后缀

        Returns:
            处理的图像数量
        """
        image_dir = Path(image_dir)
        annotation_dir = Path(annotation_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = list(image_dir.glob(f"*{image_suffix}"))
        count = 0

        for img_file in image_files:
            anno_file = annotation_dir / f"{img_file.stem}.json"
            output_file = output_dir / f"{img_file.stem}_vis{img_file.suffix}"

            result = self.visualize_from_file(
                str(img_file),
                str(anno_file),
                str(output_file),
                title=img_file.stem,
            )

            if result is not None:
                count += 1

        return count
