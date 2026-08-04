"""
坐标变换工具单元测试
"""

import pytest
import numpy as np

from unified_av_dataset_toolkit.utils.coordinate import CoordinateTransformer


class TestCoordinateTransformer:
    """坐标变换器测试"""

    def test_cam_to_image_single_point(self):
        """测试单点点投影"""
        intrinsic = np.array([
            [1000, 0, 500],
            [0, 1000, 250],
            [0, 0, 1],
        ], dtype=np.float64)

        # 相机坐标系中的点 (x=0, y=0, z=10) → 应该投影到图像中心
        point_3d = np.array([[0.0, 0.0, 10.0]])
        points_2d, depths = CoordinateTransformer.cam_to_image(point_3d, intrinsic)

        assert points_2d.shape == (1, 2)
        assert depths.shape == (1,)
        assert points_2d[0, 0] == pytest.approx(500.0)  # u = cx
        assert points_2d[0, 1] == pytest.approx(250.0)  # v = cy
        assert depths[0] == pytest.approx(10.0)

    def test_cam_to_image_multiple_points(self):
        """测试多点投影"""
        intrinsic = np.array([
            [1000, 0, 500],
            [0, 1000, 250],
            [0, 0, 1],
        ], dtype=np.float64)

        points_3d = np.array([
            [0.0, 0.0, 10.0],
            [1.0, 0.5, 20.0],
            [-2.0, -1.0, 5.0],
        ])

        points_2d, depths = CoordinateTransformer.cam_to_image(points_3d, intrinsic)

        assert points_2d.shape == (3, 2)
        assert depths.shape == (3,)

        # 验证第一个点（中心）
        assert points_2d[0, 0] == pytest.approx(500.0)
        assert points_2d[0, 1] == pytest.approx(250.0)

        # 验证第二个点
        # u = fx * x/z + cx = 1000 * 1/20 + 500 = 50 + 500 = 550
        assert points_2d[1, 0] == pytest.approx(550.0)
        # v = fy * y/z + cy = 1000 * 0.5/20 + 250 = 25 + 250 = 275
        assert points_2d[1, 1] == pytest.approx(275.0)

    def test_calculate_alpha(self):
        """测试alpha角计算"""
        # 目标在正前方 (x=0, z=10)，rotation_y=0 → alpha 应该为 0
        location = np.array([0.0, 1.0, 10.0])
        rotation_y = 0.0
        alpha = CoordinateTransformer.calculate_alpha(location, rotation_y)
        assert alpha == pytest.approx(0.0, abs=1e-6)

        # 目标在右侧 (x=5, z=10)，rotation_y=0
        # theta = arctan(x/z) = arctan(0.5) ≈ 0.4636
        # alpha = rotation_y - theta = -0.4636
        location = np.array([5.0, 1.0, 10.0])
        rotation_y = 0.0
        alpha = CoordinateTransformer.calculate_alpha(location, rotation_y)
        expected = -np.arctan2(5.0, 10.0)
        assert alpha == pytest.approx(expected, abs=1e-6)

    def test_velo_to_cam(self):
        """测试雷达→相机坐标变换"""
        # 简单的单位变换（平移）
        velo_to_cam = np.eye(4)
        velo_to_cam[:3, 3] = [1.0, -2.0, 3.0]  # 平移向量

        point_velo = np.array([0.0, 0.0, 0.0, 1.0])
        point_cam = CoordinateTransformer.velo_to_cam(point_velo, velo_to_cam)

        assert point_cam[0] == pytest.approx(1.0)
        assert point_cam[1] == pytest.approx(-2.0)
        assert point_cam[2] == pytest.approx(3.0)

    def test_cam_to_velo_inverse(self):
        """测试相机→雷达到雷达→相机的逆变换"""
        velo_to_cam = np.array([
            [0.0, -1.0, 0.0, 0.5],
            [0.0, 0.0, -1.0, -0.2],
            [1.0, 0.0, 0.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ])

        cam_to_velo = CoordinateTransformer.cam_to_velo(velo_to_cam)

        # 验证：velo_to_cam @ cam_to_velo 应该是单位矩阵
        result = velo_to_cam @ cam_to_velo
        assert np.allclose(result, np.eye(4), atol=1e-10)
