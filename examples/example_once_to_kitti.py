"""
示例：ONCE → KITTI 格式转换

演示如何使用Python API将ONCE数据集转换为KITTI格式
"""

from unified_av_dataset_toolkit import ONCE2KITTI


def main():
    # 配置路径
    input_dir = "./data/once"
    output_dir = "./output/kitti_from_once"

    # 创建转换器
    converter = ONCE2KITTI(
        input_dir=input_dir,
        output_dir=output_dir,
        camera_name="cam01",  # 使用的相机
    )

    # 自定义类别映射（可选）
    # converter.category_mapping = {
    #     "Car": "Car",
    #     "Truck": "Truck",
    #     # ...
    # }

    # 执行转换（指定数据集划分）
    converter.convert(splits=["train", "val"])

    print(f"转换完成！输出目录: {output_dir}")


if __name__ == "__main__":
    main()
