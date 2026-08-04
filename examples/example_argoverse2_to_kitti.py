"""
示例：Argoverse2 → KITTI 格式转换

演示如何使用Python API将Argoverse2数据集转换为KITTI格式
"""

from unified_av_dataset_toolkit import Argoverse2ToKITTI


def main():
    # 配置路径
    input_dir = "./data/argoverse2"
    output_dir = "./output/kitti_from_argo"

    # 创建转换器
    converter = Argoverse2ToKITTI(
        input_dir=input_dir,
        output_dir=output_dir,
        # correspondence_file="./data/argoverse2/correspondence.json",  # 可选：指定对应关系文件
    )

    # 自定义类别映射（可选）
    # converter.category_mapping = {
    #     "REGULAR_VEHICLE": "Car",
    #     "PEDESTRIAN": "Pedestrian",
    #     # ...
    # }

    # 执行转换
    converter.convert()

    print(f"转换完成！输出目录: {output_dir}")


if __name__ == "__main__":
    main()
