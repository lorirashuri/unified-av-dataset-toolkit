"""
KITTI格式工具单元测试
"""

import pytest
import numpy as np
import tempfile
import os

from unified_av_dataset_toolkit.utils.kitti_format import (
    KITTIObject,
    KITTICalibration,
    read_kitti_label,
    write_kitti_label,
)


class TestKITTIObject:
    """KITTIObject 数据类测试"""

    def test_create_object(self):
        """测试创建KITTI对象"""
        obj = KITTIObject(
            obj_type="Car",
            truncation=0.0,
            occlusion=0,
            alpha=0.5,
            bbox=np.array([100, 200, 300, 400]),
            dimensions=np.array([1.5, 1.8, 4.0]),  # h, w, l
            location=np.array([1.0, 2.0, 10.0]),
            rotation_y=0.3,
        )

        assert obj.obj_type == "Car"
        assert obj.truncation == 0.0
        assert obj.occlusion == 0
        assert obj.alpha == pytest.approx(0.5)
        assert len(obj.bbox) == 4
        assert len(obj.dimensions) == 3
        assert len(obj.location) == 3

    def test_to_kitti_line(self):
        """测试转换为KITTI格式行"""
        obj = KITTIObject(
            obj_type="Car",
            truncation=0.0,
            occlusion=0,
            alpha=0.5,
            bbox=np.array([100.0, 200.0, 300.0, 400.0]),
            dimensions=np.array([1.5, 1.8, 4.0]),
            location=np.array([1.0, 2.0, 10.0]),
            rotation_y=0.3,
        )

        line = obj.to_kitti_line()
        parts = line.split()

        assert parts[0] == "Car"
        assert float(parts[1]) == pytest.approx(0.0)
        assert int(parts[2]) == 0
        assert float(parts[3]) == pytest.approx(0.5)
        # bbox
        assert float(parts[4]) == pytest.approx(100.0)
        assert float(parts[5]) == pytest.approx(200.0)
        assert float(parts[6]) == pytest.approx(300.0)
        assert float(parts[7]) == pytest.approx(400.0)
        # dimensions (h, w, l)
        assert float(parts[8]) == pytest.approx(1.5)
        assert float(parts[9]) == pytest.approx(1.8)
        assert float(parts[10]) == pytest.approx(4.0)
        # location (x, y, z)
        assert float(parts[11]) == pytest.approx(1.0)
        assert float(parts[12]) == pytest.approx(2.0)
        assert float(parts[13]) == pytest.approx(10.0)
        # rotation_y
        assert float(parts[14]) == pytest.approx(0.3)

    def test_from_kitti_line(self):
        """测试从KITTI格式行解析"""
        line = "Car 0.00 0 0.50 100.00 200.00 300.00 400.00 1.50 1.80 4.00 1.00 2.00 10.00 0.30"

        obj = KITTIObject.from_kitti_line(line)

        assert obj.obj_type == "Car"
        assert obj.truncation == pytest.approx(0.0)
        assert obj.occlusion == 0
        assert obj.alpha == pytest.approx(0.5)
        assert obj.bbox[0] == pytest.approx(100.0)
        assert obj.dimensions[0] == pytest.approx(1.5)
        assert obj.location[0] == pytest.approx(1.0)
        assert obj.rotation_y == pytest.approx(0.3)

    def test_roundtrip(self):
        """测试往返转换（to → from）"""
        original = KITTIObject(
            obj_type="Pedestrian",
            truncation=0.1,
            occlusion=1,
            alpha=-0.5,
            bbox=np.array([50.5, 100.2, 150.8, 300.3]),
            dimensions=np.array([1.7, 0.6, 0.8]),
            location=np.array([-2.0, 1.5, 15.0]),
            rotation_y=-0.2,
        )

        line = original.to_kitti_line()
        parsed = KITTIObject.from_kitti_line(line)

        assert parsed.obj_type == original.obj_type
        assert parsed.truncation == pytest.approx(original.truncation, abs=1e-4)
        assert parsed.occlusion == original.occlusion
        assert parsed.alpha == pytest.approx(original.alpha, abs=1e-4)
        assert np.allclose(parsed.bbox, original.bbox, atol=1e-2)
        assert np.allclose(parsed.dimensions, original.dimensions, atol=1e-2)
        assert np.allclose(parsed.location, original.location, atol=1e-2)
        assert parsed.rotation_y == pytest.approx(original.rotation_y, abs=1e-4)


class TestKITTICalibration:
    """KITTICalibration 数据类测试"""

    def test_from_intrinsic_and_extrinsic(self):
        """测试从内参和外参创建"""
        intrinsic = np.eye(3) * 100
        intrinsic[0, 2] = 500
        intrinsic[1, 2] = 250

        velo_to_cam = np.eye(4)
        velo_to_cam[:3, 3] = [0.5, -0.2, 0.8]

        calib = KITTICalibration.from_intrinsic_and_extrinsic(intrinsic, velo_to_cam)

        assert calib.P2.shape == (3, 4)
        assert calib.Tr_velo_to_cam.shape == (3, 4)
        assert calib.R0_rect.shape == (3, 3)

    def test_to_kitti_format(self):
        """测试转换为KITTI格式字符串"""
        intrinsic = np.eye(3) * 100
        intrinsic[0, 2] = 500
        intrinsic[1, 2] = 250

        velo_to_cam = np.eye(4)

        calib = KITTICalibration.from_intrinsic_and_extrinsic(intrinsic, velo_to_cam)
        text = calib.to_kitti_format()

        # 检查包含所有必要的行
        assert "P0:" in text
        assert "P1:" in text
        assert "P2:" in text
        assert "P3:" in text
        assert "R0_rect:" in text
        assert "Tr_velo_to_cam:" in text
        assert "Tr_imu_to_velo:" in text


class TestKITTILabelIO:
    """KITTI标注文件读写测试"""

    def test_write_and_read(self):
        """测试写入和读取标注文件"""
        objects = [
            KITTIObject(
                obj_type="Car",
                truncation=0.0,
                occlusion=0,
                alpha=0.5,
                bbox=np.array([100, 200, 300, 400], dtype=float),
                dimensions=np.array([1.5, 1.8, 4.0]),
                location=np.array([1.0, 2.0, 10.0]),
                rotation_y=0.3,
            ),
            KITTIObject(
                obj_type="Pedestrian",
                truncation=0.1,
                occlusion=1,
                alpha=-0.2,
                bbox=np.array([50, 100, 100, 300], dtype=float),
                dimensions=np.array([1.7, 0.6, 0.8]),
                location=np.array([-2.0, 1.5, 15.0]),
                rotation_y=-0.1,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_label.txt")

            # 写入
            write_kitti_label(filepath, objects)

            # 读取
            read_objects = read_kitti_label(filepath)

            assert len(read_objects) == 2
            assert read_objects[0].obj_type == "Car"
            assert read_objects[1].obj_type == "Pedestrian"

    def test_empty_file(self):
        """测试空文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "empty.txt")

            # 写入空列表
            write_kitti_label(filepath, [])

            # 读取
            objects = read_kitti_label(filepath)
            assert len(objects) == 0
