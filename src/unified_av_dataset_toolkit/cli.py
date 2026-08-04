"""
统一命令行接口（CLI）

提供统一的命令行入口，支持格式转换、数据清洗、可视化等功能
使用方式：
    uavdt convert argoverse2 --input ./argo --output ./kitti
    uavdt clean occlusion --input ./kitti --output ./kitti_cleaned
    uavdt visualize kitti --image ./img.jpg --label ./label.txt --calib ./calib.txt
"""

import argparse
import sys
from pathlib import Path


def create_parser() -> argparse.ArgumentParser:
    """创建命令行解析器"""
    parser = argparse.ArgumentParser(
        prog="uavdt",
        description="Unified AV Dataset Toolkit - 统一自动驾驶数据集工具箱",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 格式转换
  uavdt convert argoverse2 --input ./argo --output ./kitti
  uavdt convert once --input ./once --output ./kitti
  uavdt convert openlanev2 --input ./openlanev2 --output ./processed

  # 数据清洗
  uavdt clean occlusion --input ./kitti --output ./kitti_cleaned

  # 可视化
  uavdt visualize kitti --image ./img.jpg --label ./label.txt --calib ./calib.txt
  uavdt visualize lane --image ./img.jpg --annotation ./lane.json
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # ==================== convert 命令 ====================
    convert_parser = subparsers.add_parser("convert", help="数据集格式转换")
    convert_subparsers = convert_parser.add_subparsers(dest="dataset", help="源数据集")

    # Argoverse2 → KITTI
    argo_parser = convert_subparsers.add_parser(
        "argoverse2", help="Argoverse2 → KITTI"
    )
    argo_parser.add_argument("--input", required=True, help="Argoverse2数据集根目录")
    argo_parser.add_argument("--output", required=True, help="输出KITTI格式目录")
    argo_parser.add_argument(
        "--correspondence", default=None, help="对应关系JSON文件路径"
    )

    # ONCE → KITTI
    once_parser = convert_subparsers.add_parser("once", help="ONCE → KITTI")
    once_parser.add_argument("--input", required=True, help="ONCE数据集根目录")
    once_parser.add_argument("--output", required=True, help="输出KITTI格式目录")
    once_parser.add_argument(
        "--camera", default="cam01", help="相机名称（默认cam01）"
    )
    once_parser.add_argument(
        "--splits", nargs="+", default=["train", "val"], help="数据集划分"
    )

    # OpenLane-V2 处理
    openlane_parser = convert_subparsers.add_parser(
        "openlanev2", help="OpenLane-V2车道线处理"
    )
    openlane_parser.add_argument("--input", required=True, help="OpenLane-V2数据集根目录")
    openlane_parser.add_argument("--output", required=True, help="输出目录")
    openlane_parser.add_argument(
        "--no-overlap-filter", action="store_true", help="禁用重叠过滤"
    )
    openlane_parser.add_argument(
        "--no-type-filter", action="store_true", help="禁用类型过滤"
    )
    openlane_parser.add_argument(
        "--horizontal-mode", choices=["2d", "3d"], default="3d", help="水平过滤模式"
    )

    # ==================== clean 命令 ====================
    clean_parser = subparsers.add_parser("clean", help="数据清洗")
    clean_subparsers = clean_parser.add_subparsers(dest="method", help="清洗方法")

    # 遮挡过滤
    occlusion_parser = clean_subparsers.add_parser(
        "occlusion", help="KITTI标注遮挡过滤"
    )
    occlusion_parser.add_argument("--input", required=True, help="输入数据集目录")
    occlusion_parser.add_argument("--output", required=True, help="输出目录")
    occlusion_parser.add_argument(
        "--no-copy-calib", action="store_true", help="不拷贝标定文件"
    )
    occlusion_parser.add_argument(
        "--verbose", action="store_true", help="显示详细信息"
    )

    # ==================== visualize 命令 ====================
    vis_parser = subparsers.add_parser("visualize", help="可视化")
    vis_subparsers = vis_parser.add_subparsers(dest="type", help="可视化类型")

    # KITTI可视化
    kitti_vis_parser = vis_subparsers.add_parser(
        "kitti", help="KITTI 3D目标检测可视化"
    )
    kitti_vis_parser.add_argument("--image", required=True, help="图像路径")
    kitti_vis_parser.add_argument("--label", required=True, help="标注文件路径")
    kitti_vis_parser.add_argument("--calib", required=True, help="标定文件路径")
    kitti_vis_parser.add_argument("--output", default=None, help="输出图像路径")
    kitti_vis_parser.add_argument(
        "--no-3d", action="store_true", help="不显示3D框"
    )
    kitti_vis_parser.add_argument(
        "--show-truncation", action="store_true", help="显示截断率"
    )

    # 车道线可视化
    lane_vis_parser = vis_subparsers.add_parser(
        "lane", help="3D车道线可视化"
    )
    lane_vis_parser.add_argument("--image", required=True, help="图像路径")
    lane_vis_parser.add_argument("--annotation", required=True, help="标注JSON文件路径")
    lane_vis_parser.add_argument("--output", default=None, help="输出图像路径")
    lane_vis_parser.add_argument(
        "--thickness", type=int, default=2, help="线宽"
    )

    # ==================== info 命令 ====================
    info_parser = subparsers.add_parser("info", help="显示版本和信息")

    return parser


def cmd_convert(args) -> int:
    """执行格式转换命令"""
    from .converters import Argoverse2ToKITTI, ONCE2KITTI, OpenLaneV2Processor

    dataset = args.dataset

    if dataset == "argoverse2":
        converter = Argoverse2ToKITTI(
            input_dir=args.input,
            output_dir=args.output,
            correspondence_file=args.correspondence,
        )
        converter.convert()

    elif dataset == "once":
        converter = ONCE2KITTI(
            input_dir=args.input,
            output_dir=args.output,
            camera_name=args.camera,
        )
        converter.convert(splits=args.splits)

    elif dataset == "openlanev2":
        processor = OpenLaneV2Processor(
            input_dir=args.input,
            output_dir=args.output,
            enable_overlap_filter=not args.no_overlap_filter,
            lane_type_filter=not args.no_type_filter,
            horizontal_filter_mode=args.horizontal_mode,
        )
        processor.convert()

    else:
        print(f"错误：不支持的数据集: {dataset}")
        return 1

    return 0


def cmd_clean(args) -> int:
    """执行数据清洗命令"""
    from .cleaners import KITTIOcclusionFilter

    method = args.method

    if method == "occlusion":
        cleaner = KITTIOcclusionFilter(verbose=args.verbose)
        stats = cleaner.process_directory(
            input_dir=args.input,
            output_dir=args.output,
            copy_calib=not args.no_copy_calib,
        )
        print(f"\n清洗统计：")
        print(f"  场景数: {stats['total_scenes']}")
        print(f"  文件数: {stats['total_files']}")
        print(f"  原始目标数: {stats['total_original_objects']}")
        print(f"  过滤后目标数: {stats['total_filtered_objects']}")
        print(f"  过滤比例: {stats['filter_ratio']:.1%}")

    else:
        print(f"错误：不支持的清洗方法: {method}")
        return 1

    return 0


def cmd_visualize(args) -> int:
    """执行可视化命令"""
    from .visualization import KITTIVisualizer, LaneVisualizer
    from .utils.kitti_format import KITTICalibration
    import cv2

    vis_type = args.type

    if vis_type == "kitti":
        # 读取标定
        calib = KITTICalibration.from_kitti_calib(args.calib)

        visualizer = KITTIVisualizer(
            show_3d=not args.no_3d,
            show_truncation=args.show_truncation,
        )

        result = visualizer.visualize(
            image_path=args.image,
            label_path=args.label,
            calib=calib,
            output_path=args.output,
        )

        if args.output:
            print(f"可视化结果已保存: {args.output}")
        else:
            cv2.imshow("KITTI Visualization", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    elif vis_type == "lane":
        visualizer = LaneVisualizer(line_thickness=args.thickness)

        result = visualizer.visualize_from_file(
            image_path=args.image,
            annotation_path=args.annotation,
            output_path=args.output,
        )

        if result is None:
            print("错误：可视化失败")
            return 1

        if args.output:
            print(f"可视化结果已保存: {args.output}")
        else:
            cv2.imshow("Lane Visualization", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    else:
        print(f"错误：不支持的可视化类型: {vis_type}")
        return 1

    return 0


def cmd_info(args) -> int:
    """显示版本信息"""
    from . import __version__

    print(f"Unified AV Dataset Toolkit v{__version__}")
    print()
    print("支持的数据集转换：")
    print("  - Argoverse2 → KITTI (3D目标检测)")
    print("  - ONCE → KITTI (3D目标检测)")
    print("  - OpenLane-V2 处理 (3D车道线)")
    print()
    print("支持的数据清洗：")
    print("  - KITTI标注遮挡过滤")
    print()
    print("支持的可视化：")
    print("  - KITTI 3D目标检测可视化")
    print("  - 3D车道线可视化")
    print()
    print("使用 'uavdt --help' 查看更多帮助")

    return 0


def main(argv=None) -> int:
    """主入口函数"""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "convert":
        if args.dataset is None:
            print("错误：请指定源数据集")
            print("可用数据集: argoverse2, once, openlanev2")
            return 1
        return cmd_convert(args)

    elif args.command == "clean":
        if args.method is None:
            print("错误：请指定清洗方法")
            print("可用方法: occlusion")
            return 1
        return cmd_clean(args)

    elif args.command == "visualize":
        if args.type is None:
            print("错误：请指定可视化类型")
            print("可用类型: kitti, lane")
            return 1
        return cmd_visualize(args)

    elif args.command == "info":
        return cmd_info(args)

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
