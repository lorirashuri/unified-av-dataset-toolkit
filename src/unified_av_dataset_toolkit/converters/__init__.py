"""
格式转换器模块
提供多种自动驾驶数据集到标准格式（KITTI等）的转换功能
支持3D目标检测和3D车道线两类标注
"""

from .base import BaseConverter
from .argoverse2_to_kitti import Argoverse2ToKITTI
from .once_to_kitti import ONCE2KITTI
from .openlane_v2_processor import OpenLaneV2Processor

__all__ = [
    "BaseConverter",
    "Argoverse2ToKITTI",
    "ONCE2KITTI",
    "OpenLaneV2Processor",
]
