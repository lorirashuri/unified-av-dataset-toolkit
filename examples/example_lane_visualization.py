"""
示例：3D车道线可视化

演示如何将3D车道线投影到2D图像上进行可视化
"""

from unified_av_dataset_toolkit import LaneVisualizer


def main():
    # 配置路径
    image_path = "./data/lane/frame_0001.jpg"
    annotation_path = "./data/lane/frame_0001.json"
    output_path = "./output/lane_vis_0001.jpg"

    # 创建可视化器
    visualizer = LaneVisualizer(
        line_color=(0, 0, 255),    # 默认颜色（红色）
        line_thickness=2,          # 线宽
        use_type_color=True,       # 按车道线类型使用不同颜色
        show_title=True,           # 显示标题
    )

    # 可视化单张图像
    result = visualizer.visualize_from_file(
        image_path=image_path,
        annotation_path=annotation_path,
        output_path=output_path,
        title="Lane Visualization",
    )

    if result is not None:
        print(f"可视化完成！保存到: {output_path}")
    else:
        print("可视化失败")

    # 批量可视化
    # count = visualizer.batch_visualize(
    #     image_dir="./data/lane/images",
    #     annotation_dir="./data/lane/annotations",
    #     output_dir="./output/lane_vis",
    # )
    # print(f"批量可视化完成！共处理 {count} 张图像")


if __name__ == "__main__":
    main()
