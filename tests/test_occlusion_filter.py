"""
遮挡过滤工具单元测试
"""

import pytest
import numpy as np

from unified_av_dataset_toolkit.cleaners.kitti_occlusion_filter import KITTIOcclusionFilter
from unified_av_dataset_toolkit.utils.kitti_format import KITTIObject


class TestKITTIOcclusionFilter:
    """KITTI遮挡过滤器测试"""

    def test_calculate_occlusion_rate_no_overlap(self):
        """测试无遮挡情况"""
        occluded = np.array([100, 100, 200, 200])
        occluder = np.array([300, 100, 400, 200])

        rate = KITTIOcclusionFilter.calculate_occlusion_rate(occluded, occluder)
        assert rate == pytest.approx(0.0)

    def test_calculate_occlusion_rate_full_overlap(self):
        """测试完全遮挡情况"""
        occluded = np.array([100, 100, 200, 200])
        occluder = np.array([50, 50, 250, 250])

        rate = KITTIOcclusionFilter.calculate_occlusion_rate(occluded, occluder)
        assert rate == pytest.approx(1.0)

    def test_calculate_occlusion_rate_partial_overlap(self):
        """测试部分遮挡情况"""
        occluded = np.array([100, 100, 200, 200])
        occluder = np.array([150, 100, 250, 200])

        rate = KITTIOcclusionFilter.calculate_occlusion_rate(occluded, occluder)
        # 交集宽度=50, 被遮挡宽度=100, 高度相同
        # 遮挡率 = 50*100 / 100*100 = 0.5
        assert rate == pytest.approx(0.5)

    def test_calculate_distance(self):
        """测试距离计算"""
        obj = KITTIObject(
            obj_type="Car",
            truncation=0.0,
            occlusion=0,
            alpha=0.0,
            bbox=np.array([0, 0, 100, 100], dtype=float),
            dimensions=np.array([1.5, 1.8, 4.0]),
            location=np.array([3.0, 1.0, 4.0]),  # x=3, z=4
            rotation_y=0.0,
        )

        dist = KITTIOcclusionFilter.calculate_distance(obj)
        # sqrt(3^2 + 4^2) = 5
        assert dist == pytest.approx(5.0)

    def test_filter_objects_no_occlusion(self):
        """测试无遮挡时不过滤"""
        filter = KITTIOcclusionFilter()

        objects = [
            KITTIObject(
                obj_type="Car",
                truncation=0.0,
                occlusion=0,
                alpha=0.0,
                bbox=np.array([100, 100, 200, 200], dtype=float),
                dimensions=np.array([1.5, 1.8, 4.0]),
                location=np.array([0.0, 1.0, 10.0]),
                rotation_y=0.0,
            ),
            KITTIObject(
                obj_type="Car",
                truncation=0.0,
                occlusion=0,
                alpha=0.0,
                bbox=np.array([300, 100, 400, 200], dtype=float),
                dimensions=np.array([1.5, 1.8, 4.0]),
                location=np.array([5.0, 1.0, 15.0]),
                rotation_y=0.0,
            ),
        ]

        filtered, records = filter.filter_objects(objects)
        assert len(filtered) == 2
        assert len(records) == 0

    def test_filter_objects_with_occlusion(self):
        """测试有遮挡时过滤"""
        filter = KITTIOcclusionFilter(
            category_thresholds={"Car": 0.5}  # 降低阈值方便测试
        )

        # 近处的车完全遮挡远处的车
        objects = [
            KITTIObject(
                obj_type="Car",
                truncation=0.0,
                occlusion=0,
                alpha=0.0,
                bbox=np.array([100, 100, 300, 400], dtype=float),
                dimensions=np.array([1.5, 1.8, 4.0]),
                location=np.array([0.0, 1.0, 5.0]),  # 近处
                rotation_y=0.0,
            ),
            KITTIObject(
                obj_type="Car",
                truncation=0.0,
                occlusion=0,
                alpha=0.0,
                bbox=np.array([150, 150, 250, 350], dtype=float),
                dimensions=np.array([1.5, 1.8, 4.0]),
                location=np.array([0.0, 1.0, 15.0]),  # 远处
                rotation_y=0.0,
            ),
        ]

        filtered, records = filter.filter_objects(objects)
        assert len(filtered) == 1  # 远处的被过滤
        assert len(records) == 1
        assert records[0]["occlusion_rate"] >= 0.5

    def test_filter_empty_list(self):
        """测试空列表"""
        filter = KITTIOcclusionFilter()
        filtered, records = filter.filter_objects([])
        assert len(filtered) == 0
        assert len(records) == 0

    def test_get_threshold(self):
        """测试获取阈值"""
        filter = KITTIOcclusionFilter()

        assert filter.get_threshold("Pedestrian") == pytest.approx(0.70)
        assert filter.get_threshold("Car") == pytest.approx(0.80)
        assert filter.get_threshold("Unknown") == pytest.approx(0.75)  # default
