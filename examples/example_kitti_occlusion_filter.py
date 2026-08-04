"""
示例：KITTI标注遮挡过滤

演示如何使用遮挡过滤器清洗KITTI格式标注
"""

from unified_av_dataset_toolkit import KITTIOcclusionFilter


def main():
    # 配置路径
    input_dir = "./data/kitti"
    output_dir = "./output/kitti_cleaned"

    # 创建过滤器
    cleaner = KITTIOcclusionFilter(
        # 自定义遮挡阈值（可选）
        # category_thresholds={
        #     "Pedestrian": 0.70,
        #     "Car": 0.80,
        #     "Truck": 0.85,
        #     "default": 0.75,
        # },
        verbose=True,  # 显示详细信息
    )

    # 批量处理目录
    stats = cleaner.process_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        copy_calib=True,  # 同时拷贝标定文件
    )

    # 打印统计信息
    print("\n" + "=" * 50)
    print("清洗统计：")
    print(f"  场景数: {stats['total_scenes']}")
    print(f"  文件数: {stats['total_files']}")
    print(f"  原始目标数: {stats['total_original_objects']}")
    print(f"  过滤后目标数: {stats['total_filtered_objects']}")
    print(f"  过滤比例: {stats['filter_ratio']:.1%}")
    print("=" * 50)


if __name__ == "__main__":
    main()
