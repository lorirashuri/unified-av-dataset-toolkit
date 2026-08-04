"""
KITTI格式3D目标检测可视化工具

支持2D框绘制、3D框投影、截断率计算、多模式切换
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

from ..utils.kitti_format import KITTIObject, KITTICalibration, read_kitti_label
from ..utils.coordinate import CoordinateTransformer


# 可视化样式配置
DEFAULT_STYLE = {
    "bbox2d_color": (0, 170, 255),      # 2D框颜色（橙黄）
    "bbox2d_thickness": 2,
    "text_color": (0, 170, 255),        # 文本颜色
    "box3d_edge_color": (0, 255, 0),    # 3D框边线颜色（绿色）
    "box3d_edge_thickness": 2,
    "front_face_color": (0, 255, 255),  # 前表面颜色（青色）
    "front_face_alpha": 0.35,           # 前表面透明度
    "trunc_text_color": (0, 0, 255),    # 截断率文本颜色（红色）
}


class KITTIVisualizer:
    """
    KITTI格式3D目标检测可视化器

    功能：
    - 绘制2D边界框
    - 投影并绘制3D边界框
    - 计算并显示截断率
    - 修正2D框为可见区域
    - 过滤无效目标
    - 多种可视化模式切换

    模式：
    - visualize: 纯可视化模式
    - convert: 转换标注模式（计算截断率、修正2D框）
    """

    def __init__(
        self,
        style: dict = None,
        show_3d: bool = True,
        show_2d: bool = True,
        show_label: bool = True,
        show_truncation: bool = False,
    ):
        """
        初始化可视化器

        Args:
            style: 样式配置字典，None则使用默认样式
            show_3d: 是否显示3D框
            show_2d: 是否显示2D框
            show_label: 是否显示类别标签
            show_truncation: 是否显示截断率
        """
        self.style = style or DEFAULT_STYLE.copy()
        self.show_3d = show_3d
        self.show_2d = show_2d
        self.show_label = show_label
        self.show_truncation = show_truncation

    def draw_2d_box(
        self,
        img: np.ndarray,
        bbox: np.ndarray,
        color: Tuple[int, int, int] = None,
        thickness: int = None,
    ) -> np.ndarray:
        """
        绘制2D边界框

        Args:
            img: 图像
            bbox: [x1, y1, x2, y2]
            color: 颜色
            thickness: 线宽

        Returns:
            绘制后的图像
        """
        color = color or self.style["bbox2d_color"]
        thickness = thickness or self.style["bbox2d_thickness"]

        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        return img

    def draw_3d_box(
        self,
        img: np.ndarray,
        obj: KITTIObject,
        intrinsic: np.ndarray,
    ) -> np.ndarray:
        """
        绘制3D边界框（投影到2D图像）

        Args:
            img: 图像
            obj: KITTI目标对象
            intrinsic: 相机内参矩阵 (3x3)

        Returns:
            绘制后的图像
        """
        h, w, l = obj.dimensions
        center = obj.location
        ry = obj.rotation_y

        # 8个角点（以底面中心为原点，朝向x轴正方向）
        x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
        y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
        z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]

        corners_3d = np.array([x_corners, y_corners, z_corners])  # (3, 8)

        # 绕Y轴旋转
        rot_y = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        corners_3d = rot_y @ corners_3d

        # 平移到中心位置
        corners_3d[0, :] += center[0]
        corners_3d[1, :] += center[1]
        corners_3d[2, :] += center[2]

        # 投影到2D
        corners_2d, depths = CoordinateTransformer.cam_to_image(
            corners_3d.T, intrinsic
        )

        # 只绘制正面的点
        if not np.any(depths > 0):
            return img

        # 绘制边线
        edge_color = self.style["box3d_edge_color"]
        edge_thick = self.style["box3d_edge_thickness"]

        # 12条边
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # 底面
            (4, 5), (5, 6), (6, 7), (7, 4),  # 顶面
            (0, 4), (1, 5), (2, 6), (3, 7),  # 竖线
        ]

        for i, j in edges:
            if depths[i] > 0 and depths[j] > 0:
                pt1 = tuple(corners_2d[i].astype(int))
                pt2 = tuple(corners_2d[j].astype(int))
                cv2.line(img, pt1, pt2, edge_color, edge_thick)

        # 绘制前表面（半透明填充）
        front_face = [0, 1, 5, 4]  # 前面的四个点
        if all(depths[i] > 0 for i in front_face):
            front_pts = np.array([corners_2d[i] for i in front_face], dtype=np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [front_pts], self.style["front_face_color"])
            alpha = self.style["front_face_alpha"]
            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

        return img

    def draw_label(
        self,
        img: np.ndarray,
        obj: KITTIObject,
        position: Tuple[int, int] = None,
    ) -> np.ndarray:
        """
        绘制类别标签

        Args:
            img: 图像
            obj: KITTI目标对象
            position: 标签位置，None则使用2D框左上角

        Returns:
            绘制后的图像
        """
        if position is None:
            position = (int(obj.bbox[0]), int(obj.bbox[1]) - 5)

        text = obj.obj_type
        if self.show_truncation:
            text += f" {obj.truncation:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        # 文本背景
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        bg_x1 = position[0]
        bg_y1 = position[1] - text_h - 5
        bg_x2 = position[0] + text_w + 10
        bg_y2 = position[1]

        cv2.rectangle(img, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        cv2.putText(
            img, text, (position[0] + 5, position[1] - 5),
            font, font_scale, self.style["text_color"], thickness
        )

        return img

    def compute_truncation(
        self,
        obj: KITTIObject,
        intrinsic: np.ndarray,
        img_shape: Tuple[int, int],
    ) -> Tuple[float, np.ndarray]:
        """
        计算目标的截断率和可见2D边界框

        Args:
            obj: KITTI目标对象
            intrinsic: 相机内参矩阵 (3x3)
            img_shape: 图像尺寸 (h, w)

        Returns:
            truncation: 截断率 (0~1)
            visible_bbox: 可见2D框 [x1, y1, x2, y2]
        """
        img_h, img_w = img_shape

        # 投影3D框得到完整2D框
        full_bbox = CoordinateTransformer.project_3d_box_to_2d(
            obj.location, obj.dimensions, obj.rotation_y, intrinsic
        )

        # 可见区域（与图像边界的交集）
        visible_x1 = max(full_bbox[0], 0)
        visible_y1 = max(full_bbox[1], 0)
        visible_x2 = min(full_bbox[2], img_w)
        visible_y2 = min(full_bbox[3], img_h)

        visible_bbox = np.array([visible_x1, visible_y1, visible_x2, visible_y2])

        # 计算截断率
        full_area = max(0, full_bbox[2] - full_bbox[0]) * max(0, full_bbox[3] - full_bbox[1])
        visible_area = max(0, visible_x2 - visible_x1) * max(0, visible_y2 - visible_y1)

        if full_area <= 0:
            return 0.0, visible_bbox

        truncation = 1.0 - (visible_area / full_area)
        truncation = max(0.0, min(1.0, truncation))

        return truncation, visible_bbox

    def visualize(
        self,
        image_path: str,
        label_path: str,
        calib: KITTICalibration,
        output_path: str = None,
    ) -> np.ndarray:
        """
        可视化单张图像的标注

        Args:
            image_path: 图像路径
            label_path: 标注文件路径
            calib: KITTI标定数据
            output_path: 保存路径，None则不保存

        Returns:
            可视化后的图像
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")

        # 读取标注
        objects = read_kitti_label(label_path)

        # 获取内参
        intrinsic = calib.P2[:3, :3]

        # 绘制每个目标
        for obj in objects:
            if obj.obj_type == "DontCare":
                continue

            if self.show_2d:
                img = self.draw_2d_box(img, obj.bbox)

            if self.show_3d:
                img = self.draw_3d_box(img, obj, intrinsic)

            if self.show_label:
                img = self.draw_label(img, obj)

        # 保存
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, img)

        return img

    def convert_annotations(
        self,
        image_path: str,
        label_path: str,
        calib: KITTICalibration,
        output_path: str = None,
    ) -> List[KITTIObject]:
        """
        转换标注：计算截断率、修正2D框为可见区域

        Args:
            image_path: 图像路径
            label_path: 标注文件路径
            calib: KITTI标定数据
            output_path: 输出标注路径，None则不保存

        Returns:
            转换后的KITTI对象列表
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")

        img_h, img_w = img.shape[:2]
        intrinsic = calib.P2[:3, :3]

        # 读取标注
        objects = read_kitti_label(label_path)
        converted_objects = []

        for obj in objects:
            if obj.obj_type == "DontCare":
                converted_objects.append(obj)
                continue

            # 计算截断率和可见2D框
            truncation, visible_bbox = self.compute_truncation(
                obj, intrinsic, (img_h, img_w)
            )

            # 创建新对象
            new_obj = KITTIObject(
                obj_type=obj.obj_type,
                truncation=truncation,
                occlusion=obj.occlusion,
                alpha=obj.alpha,
                bbox=visible_bbox,
                dimensions=obj.dimensions,
                location=obj.location,
                rotation_y=obj.rotation_y,
                score=obj.score,
            )
            converted_objects.append(new_obj)

        # 保存
        if output_path:
            from ..utils.kitti_format import write_kitti_label
            write_kitti_label(output_path, converted_objects)

        return converted_objects
