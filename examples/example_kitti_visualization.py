"""
示例：KITTI 3D目标检测可视化

演示如何可视化KITTI格式的3D目标检测标注
"""

from unified_av_dataset_toolkit import KITTIVisualizer
from unified_av_dataset_toolkit.utils import KITTICalibration


def main():
    # 配置路径
    image_path = "./data/kitti/image_2/000001.png"
    label_path = "./data/kitti/label_2/000001.txt"
    calib_path = "./data/kitti/calib/000001.txt"
    output_path = "./output/vis_000001.jpg"

    # 读取标定
    calib = KITTICalibration.from_kitti_calib(calib_path)

    # 创建可视化器
    visualizer = KITTIVisualizer(
        show_3d=True,        # 显示3D框
        show_2d=True,        # 显示2D框
        show_label=True,     # 显示类别标签
        show_truncation=False,  # 显示截断率
    )

    # 可视化并保存
    result = visualizer.visualize(
        image_path=image_path,
        label_path=label_path,
        calib=calib,
        output_path=output_path,
    )

    print(f"可视化完成！保存到: {output_path}")

    # 也可以只转换标注（计算截断率、修正2D框）
    # converted_objects = visualizer.convert_annotations(
    #     image_path=image_path,
    #     label_path=label_path,
    #     calib=calib,
    #     output_path="./output/label_2/000001.txt",
    # )
    # print(f"转换完成！共处理 {len(converted_objects)} 个目标")


if __name__ == "__main__":
    main()
