"""
Unified AV Dataset Toolkit - 统一自动驾驶数据集工具箱

将多种自动驾驶数据集（Argoverse2、ONCE、OpenLane-V2等）统一转换为标准格式（KITTI等），
同时支持3D目标检测和3D车道线两类标注，助力复合训练任务。

主要功能：
- 格式转换：Argoverse2→KITTI、ONCE→KITTI、OpenLane-V2处理
- 数据清洗：KITTI标注遮挡过滤
- 可视化：3D目标检测可视化、3D车道线可视化
- 通用工具：KITTI格式读写、坐标变换、标定处理
"""

__version__ = "0.1.0"
__author__ = "Unified AV Dataset Toolkit Contributors"

from .converters import (
    BaseConverter,
    Argoverse2ToKITTI,
    ONCE2KITTI,
    OpenLaneV2Processor,
)
from .cleaners import KITTIOcclusionFilter
from .visualization import KITTIVisualizer, LaneVisualizer
from .utils import (
    KITTIObject,
    KITTICalibration,
    read_kitti_label,
    write_kitti_label,
    CoordinateTransformer,
    CalibrationData,
)

__all__ = [
    "__version__",
    # Converters
    "BaseConverter",
    "Argoverse2ToKITTI",
    "ONCE2KITTI",
    "OpenLaneV2Processor",
    # Cleaners
    "KITTIOcclusionFilter",
    # Visualization
    "KITTIVisualizer",
    "LaneVisualizer",
    # Utils
    "KITTIObject",
    "KITTICalibration",
    "read_kitti_label",
    "write_kitti_label",
    "CoordinateTransformer",
    "CalibrationData",
]
