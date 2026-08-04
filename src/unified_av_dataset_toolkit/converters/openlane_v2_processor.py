"""
OpenLane-V2 车道线处理模块

提供OpenLane-V2数据集的车道线标注处理、过滤、格式转换功能
支持重叠过滤、类型过滤、水平车道线过滤等多种预处理操作

注意：本模块依赖OpenLane-V2官方SDK，需另行安装：
pip install openlanev2
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from scipy.cluster.hierarchy import fclusterdata

from .base import BaseConverter
from ..utils.io import ensure_dir, load_json, save_json


class OpenLaneV2Processor(BaseConverter):
    """
    OpenLane-V2 车道线数据处理器

    功能：
    - 车道线重叠过滤（聚类+拟合）
    - 车道线类型过滤
    - 水平车道线过滤（3D/2D两种模式）
    - 帧ID与图像路径对应关系生成
    - 车道线标注格式转换

    配置参数：
    - enable_overlap_filter: 是否开启重叠过滤
    - lane_type_filter: 是否开启车道线类型过滤
    - horizontal_filter_mode: 水平过滤模式 ('3d' 或 '2d')
    - horizontal_slope_threshold: 水平车道线斜率阈值
    - horizontal_distance_threshold: 3D过滤距离阈值（米）
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        enable_overlap_filter: bool = True,
        lane_type_filter: bool = True,
        horizontal_filter_mode: str = "3d",
        horizontal_slope_threshold: float = 0.18,
        horizontal_distance_threshold: float = 20.0,
    ):
        """
        初始化OpenLane-V2处理器

        Args:
            input_dir: OpenLane-V2数据集根目录
            output_dir: 输出结果根目录
            enable_overlap_filter: 是否开启重叠过滤
            lane_type_filter: 是否开启车道线类型过滤
            horizontal_filter_mode: 水平过滤模式 ('3d' 或 '2d')
            horizontal_slope_threshold: 水平车道线斜率阈值
            horizontal_distance_threshold: 3D过滤距离阈值（米）
        """
        super().__init__(input_dir, output_dir)

        # 过滤参数
        self.enable_overlap_filter = enable_overlap_filter
        self.lane_type_filter = lane_type_filter
        self.horizontal_filter_mode = horizontal_filter_mode
        self.horizontal_slope_threshold = horizontal_slope_threshold
        self.horizontal_distance_threshold = horizontal_distance_threshold

        # 初始化日志
        self.logger = logging.getLogger("OpenLaneV2Processor")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(asctime)s] %(levelname)s: %(message)s",
                datefmt="%H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        self.logger.info(
            f"OpenLane-V2 处理器初始化完成 | "
            f"重叠过滤: {enable_overlap_filter} | "
            f"类型过滤: {lane_type_filter} | "
            f"水平过滤模式: {horizontal_filter_mode}"
        )

    def _default_category_mapping(self) -> Dict[str, str]:
        """OpenLane-V2 类别映射（车道线类型）"""
        return {
            0: "unknown",
            1: "dashed_white",
            2: "solid_white",
            3: "dashed_yellow",
            4: "solid_yellow",
            5: "double_white",
            6: "double_yellow",
            7: "road_edge",
            8: "road_curb",
        }

    def filter_by_type(self, lanes: List[Dict]) -> List[Dict]:
        """
        按车道线类型过滤

        过滤掉type=0的未知类型车道线

        Args:
            lanes: 车道线列表

        Returns:
            过滤后的车道线列表
        """
        if not self.lane_type_filter:
            return lanes

        filtered = []
        for lane in lanes:
            lane_type = lane.get("type", 0)
            # 过滤type=0的线
            if lane_type == 0:
                continue
            filtered.append(lane)

        self.logger.debug(f"类型过滤: {len(lanes)} → {len(filtered)}")
        return filtered

    def filter_horizontal_lanes_2d(self, lanes: List[Dict]) -> List[Dict]:
        """
        2D模式水平车道线过滤

        根据2D投影的斜率判断是否为水平车道线

        Args:
            lanes: 车道线列表

        Returns:
            过滤后的车道线列表
        """
        filtered = []
        for lane in lanes:
            points = np.array(lane.get("points_2d", lane.get("points", [])))
            if len(points) < 2:
                continue

            # 计算斜率（取首尾点）
            dx = abs(points[-1, 0] - points[0, 0])
            dy = abs(points[-1, 1] - points[0, 1])

            if dy < 1e-6:
                # 完全水平
                continue

            slope = dx / dy
            if slope > self.horizontal_slope_threshold:
                # 斜率过大，认为是水平/横向车道线，过滤
                continue

            filtered.append(lane)

        return filtered

    def filter_horizontal_lanes_3d(self, lanes: List[Dict]) -> List[Dict]:
        """
        3D模式水平车道线过滤

        根据3D空间中的方向和距离判断是否为水平车道线

        Args:
            lanes: 车道线列表

        Returns:
            过滤后的车道线列表
        """
        filtered = []
        for lane in lanes:
            points = np.array(lane.get("points_3d", lane.get("points", [])))
            if len(points) < 2:
                continue

            # 计算车道线在x-y平面的方向向量
            start_point = points[0]
            end_point = points[-1]
            dx = abs(end_point[0] - start_point[0])
            dy = abs(end_point[1] - start_point[1])

            # 计算车道线到相机的平均距离（z坐标）
            avg_distance = np.mean(points[:, 2]) if points.shape[1] > 2 else 0

            if avg_distance > self.horizontal_distance_threshold:
                # 远处的车道线，用更严格的斜率阈值
                threshold = self.horizontal_slope_threshold * 0.5
            else:
                threshold = self.horizontal_slope_threshold

            if dy < 1e-6:
                continue

            slope = dx / dy
            if slope > threshold:
                continue

            filtered.append(lane)

        return filtered

    def filter_horizontal_lanes(self, lanes: List[Dict]) -> List[Dict]:
        """
        水平车道线过滤（根据配置选择模式）

        Args:
            lanes: 车道线列表

        Returns:
            过滤后的车道线列表
        """
        if self.horizontal_filter_mode == "3d":
            result = self.filter_horizontal_lanes_3d(lanes)
        else:
            result = self.filter_horizontal_lanes_2d(lanes)

        self.logger.debug(f"水平过滤: {len(lanes)} → {len(result)}")
        return result

    def filter_overlapping_lanes(self, lanes: List[Dict]) -> List[Dict]:
        """
        重叠车道线过滤

        使用层次聚类将相似的车道线分组，每组只保留一条

        Args:
            lanes: 车道线列表

        Returns:
            过滤后的车道线列表
        """
        if not self.enable_overlap_filter or len(lanes) < 2:
            return lanes

        # 提取每条车道线的特征向量（用于聚类）
        # 简化：使用首尾点的坐标作为特征
        features = []
        valid_lanes = []

        for lane in lanes:
            points = np.array(lane.get("points_3d", lane.get("points", [])))
            if len(points) < 2:
                continue

            # 特征：起点x, 起点y, 终点x, 终点y
            feature = np.array([
                points[0, 0], points[0, 1],
                points[-1, 0], points[-1, 1],
            ])
            features.append(feature)
            valid_lanes.append(lane)

        if len(valid_lanes) < 2:
            return valid_lanes

        features = np.array(features)

        # 层次聚类
        # 距离阈值：根据数据范围调整
        try:
            clusters = fclusterdata(features, t=2.0, criterion="distance", method="average")
        except Exception as e:
            self.logger.warning(f"聚类失败: {e}")
            return valid_lanes

        # 每个聚类只保留一条（保留点数最多的）
        cluster_dict = {}
        for i, cluster_id in enumerate(clusters):
            if cluster_id not in cluster_dict:
                cluster_dict[cluster_id] = []
            cluster_dict[cluster_id].append(i)

        result = []
        for cluster_id, indices in cluster_dict.items():
            if len(indices) == 1:
                result.append(valid_lanes[indices[0]])
            else:
                # 保留点数最多的车道线
                best_idx = max(indices, key=lambda i: len(
                    valid_lanes[i].get("points_3d", valid_lanes[i].get("points", []))
                ))
                result.append(valid_lanes[best_idx])

        self.logger.debug(f"重叠过滤: {len(valid_lanes)} → {len(result)}")
        return result

    def process_lanes(self, lanes: List[Dict]) -> List[Dict]:
        """
        执行完整的车道线过滤流程

        Args:
            lanes: 原始车道线列表

        Returns:
            处理后的车道线列表
        """
        # 1. 类型过滤
        lanes = self.filter_by_type(lanes)

        # 2. 水平车道线过滤
        lanes = self.filter_horizontal_lanes(lanes)

        # 3. 重叠过滤
        lanes = self.filter_overlapping_lanes(lanes)

        return lanes

    def generate_frame_image_map(
        self,
        data_dict_path: str,
        collection_name: str = "data_dict",
        save_path: str = None,
    ) -> Dict:
        """
        生成帧ID与图像路径的对应表

        Args:
            data_dict_path: data_dict.json文件路径
            collection_name: 数据集collection名称
            save_path: 对应表保存路径，None则不保存

        Returns:
            帧ID与图像路径的对应字典
        """
        try:
            from openlanev2.lanesegment.dataset import Collection
            from openlanev2.lanesegment.io import io
        except ImportError:
            self.logger.error(
                "需要安装OpenLane-V2 SDK: pip install openlanev2"
            )
            return {}

        self.logger.info(f"加载data_dict: {data_dict_path}")
        if not Path(data_dict_path).exists():
            self.logger.error(f"data_dict不存在: {data_dict_path}")
            return {}

        data_dict = io.json_load(data_dict_path)

        # 加载数据集
        collection = Collection(str(self.input_dir), str(self.input_dir), collection_name)

        # 初始化对应表
        frame_image_map = {}
        total_frames = 0
        missing_frames = 0

        for split, seq_dict in data_dict.items():
            self.logger.info(f"处理split: {split}")
            for seq, ts_file_list in seq_dict.items():
                self.logger.info(f"处理seq: {seq} (共{len(ts_file_list)}个帧)")
                for ts_file in ts_file_list:
                    ts = ts_file.replace(".json", "")
                    frame_id = (split, seq, ts)
                    frame_key = f"{split}_{seq}_{ts}"
                    total_frames += 1

                    # 检查帧是否存在
                    if frame_id not in collection.frames:
                        self.logger.warning(f"帧不存在: {frame_id}")
                        frame_image_map[frame_key] = {"status": "frame_not_found"}
                        missing_frames += 1
                        continue

                    # 收集该帧的所有相机图像路径
                    frame = collection.get_frame_via_identifier(frame_id)
                    camera_paths = {}
                    cameras = frame.get_camera_list()

                    for cam in cameras:
                        try:
                            img_path = frame.get_image_path(cam)
                            if Path(img_path).exists():
                                camera_paths[cam] = img_path
                            else:
                                camera_paths[cam] = f"path_not_found: {img_path}"
                        except Exception as e:
                            camera_paths[cam] = f"error: {str(e)}"

                    frame_image_map[frame_key] = camera_paths

                    if total_frames % 100 == 0:
                        self.logger.info(f"已处理{total_frames}帧，缺失{missing_frames}帧")

        # 保存对应表
        if save_path:
            save_json(frame_image_map, save_path)
            self.logger.info(f"对应表已保存: {save_path}")

        self.logger.info(
            f"对应表生成完成 | 总帧数: {total_frames} | 缺失帧数: {missing_frames}"
        )
        return frame_image_map

    def convert(self) -> None:
        """
        执行OpenLane-V2车道线处理（主入口）

        遍历所有帧，执行车道线过滤并保存结果
        """
        self.logger.info("开始处理 OpenLane-V2 车道线数据...")

        # 尝试使用官方SDK加载数据
        try:
            from openlanev2.lanesegment.dataset import Collection
            from openlanev2.lanesegment.io import io
        except ImportError:
            self.logger.error(
                "需要安装OpenLane-V2 SDK: pip install openlanev2\n"
                "安装后才能使用完整的处理功能"
            )
            return

        # 查找data_dict文件
        data_dict_path = self.input_dir / "data" / "data_dict.json"
        if not data_dict_path.exists():
            self.logger.warning(f"未找到data_dict: {data_dict_path}")
            self.logger.info("尝试查找其他data_dict文件...")
            data_dict_files = list((self.input_dir / "data").glob("data_dict*.json"))
            if data_dict_files:
                data_dict_path = data_dict_files[0]
                self.logger.info(f"使用: {data_dict_path}")
            else:
                self.logger.error("未找到任何data_dict文件")
                return

        data_dict = io.json_load(str(data_dict_path))
        collection = Collection(str(self.input_dir), str(self.input_dir), data_dict_path.stem)

        total_frames = 0
        processed_frames = 0

        for split, seq_dict in data_dict.items():
            for seq, ts_file_list in seq_dict.items():
                for ts_file in ts_file_list:
                    ts = ts_file.replace(".json", "")
                    frame_id = (split, seq, ts)
                    total_frames += 1

                    if frame_id not in collection.frames:
                        continue

                    frame = collection.get_frame_via_identifier(frame_id)

                    # 获取车道线标注
                    try:
                        annotations = frame.get_annotations()
                        lanes = annotations.get("lane_lines", [])
                    except Exception as e:
                        self.logger.warning(f"获取标注失败 {frame_id}: {e}")
                        continue

                    # 处理车道线
                    processed_lanes = self.process_lanes(lanes)

                    # 保存处理结果
                    output_path = self.output_dir / split / seq / f"{ts}.json"
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                    result = {
                        "frame_id": f"{split}_{seq}_{ts}",
                        "original_count": len(lanes),
                        "processed_count": len(processed_lanes),
                        "lane_lines": processed_lanes,
                    }

                    save_json(result, str(output_path))
                    processed_frames += 1

                    if processed_frames % 50 == 0:
                        self.logger.info(
                            f"处理进度: {processed_frames}/{total_frames} 帧"
                        )

        self.logger.info(
            f"处理完成！共处理 {processed_frames}/{total_frames} 帧"
        )
        self.logger.info(f"输出目录: {self.output_dir}")
