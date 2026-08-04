# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-XX-XX

### Added

- **格式转换**
  - Argoverse2 → KITTI 3D目标检测格式转换
  - ONCE → KITTI 3D目标检测格式转换（支持图像/2D框去畸变）
  - OpenLane-V2 3D车道线处理（重叠过滤、类型过滤、水平过滤）

- **数据清洗**
  - KITTI标注遮挡过滤（基于x-z距离排序）
  - 按类别设置不同遮挡阈值

- **可视化**
  - KITTI 3D目标检测可视化（2D框 + 3D框投影）
  - 3D车道线可视化（投影到2D图像）
  - 截断率计算与显示

- **通用工具**
  - KITTI格式读写（dataclass封装）
  - 坐标系统转换（雷达↔相机↔图像）
  - 标定参数处理（内参、外参、畸变）
  - 文件IO工具

- **工程化**
  - 统一命令行接口（CLI）：`uavdt`
  - 模块化架构，统一转换器基类
  - 完整的类型注解和文档字符串
  - 单元测试框架
  - GitHub Actions CI 配置
  - 示例脚本集合

### Changed

- 重构原始脚本为模块化架构
- 统一代码风格和命名规范
- 移除硬编码路径，支持参数化配置

### Fixed

- 修复坐标变换中的方向问题
- 修复2D框去畸变计算逻辑
- 修复遮挡率计算边界情况
