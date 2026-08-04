# Unified AV Dataset Toolkit

> **统一自动驾驶数据集工具箱** — 将多种小众/不常见的自动驾驶数据集统一转换为标准格式（KITTI等），同时支持 **3D目标检测** 和 **3D车道线** 两类标注，助力复合训练任务。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

---

## ✨ 特性

### 🔄 格式转换
- **Argoverse2 → KITTI**：3D目标检测标注格式转换
- **ONCE → KITTI**：支持图像/2D框去畸变、3D坐标变换
- **OpenLane-V2 处理**：3D车道线标注过滤与预处理

### 🧹 数据清洗
- **KITTI标注遮挡过滤**：基于x-z距离排序，智能过滤严重遮挡目标
- 按类别设置不同遮挡阈值
- 保留原始KITTI格式输出

### 🎨 可视化
- **KITTI 3D目标检测可视化**：2D框 + 3D框投影 + 类别标签
- **3D车道线可视化**：将3D车道线投影到2D图像
- 支持截断率计算与显示

### 🛠️ 通用工具
- KITTI格式读写（dataclass封装）
- 坐标系统转换（雷达↔相机↔图像）
- 标定参数处理（内参、外参、畸变）
- 文件IO工具

---

## 📦 安装

### 方式一：源码安装（推荐）

```bash
git clone https://github.com/your-username/unified-av-dataset-toolkit.git
cd unified-av-dataset-toolkit
pip install -e .
```

### 方式二：直接使用

```bash
pip install numpy opencv-python scipy tqdm
export PYTHONPATH=/path/to/unified-av-dataset-toolkit/src:$PYTHONPATH
```

### 可选依赖

```bash
# OpenLane-V2 支持（需单独安装官方SDK）
pip install openlanev2

# 开发依赖
pip install -e ".[dev]"
```

---

## 🚀 快速开始

### 命令行使用（CLI）

安装后可直接使用 `uavdt` 命令：

```bash
# 查看版本和支持的功能
uavdt info

# Argoverse2 → KITTI
uavdt convert argoverse2 --input ./argoverse2_data --output ./kitti_output

# ONCE → KITTI
uavdt convert once --input ./once_data --output ./kitti_output

# OpenLane-V2 车道线处理
uavdt convert openlanev2 --input ./openlanev2_data --output ./processed

# KITTI标注遮挡过滤
uavdt clean occlusion --input ./kitti_data --output ./kitti_cleaned

# KITTI 3D目标可视化
uavdt visualize kitti --image ./000001.jpg --label ./000001.txt --calib ./000001.txt

# 3D车道线可视化
uavdt visualize lane --image ./frame.jpg --annotation ./lane.json
```

### Python API 使用

```python
from unified_av_dataset_toolkit import Argoverse2ToKITTI, ONCE2KITTI
from unified_av_dataset_toolkit import KITTIOcclusionFilter
from unified_av_dataset_toolkit import KITTIVisualizer, LaneVisualizer

# 1. Argoverse2 → KITTI 转换
converter = Argoverse2ToKITTI(
    input_dir="./argoverse2_data",
    output_dir="./kitti_output",
)
converter.convert()

# 2. ONCE → KITTI 转换
converter = ONCE2KITTI(
    input_dir="./once_data",
    output_dir="./kitti_output",
    camera_name="cam01",
)
converter.convert()

# 3. KITTI标注遮挡过滤
cleaner = KITTIOcclusionFilter()
stats = cleaner.process_directory(
    input_dir="./kitti_data",
    output_dir="./kitti_cleaned",
)
print(f"过滤比例: {stats['filter_ratio']:.1%}")

# 4. KITTI 可视化
from unified_av_dataset_toolkit.utils import KITTICalibration
calib = KITTICalibration.from_kitti_calib("./calib/000001.txt")

visualizer = KITTIVisualizer(show_3d=True)
result = visualizer.visualize(
    image_path="./image_2/000001.png",
    label_path="./label_2/000001.txt",
    calib=calib,
    output_path="./vis_000001.jpg",
)
```

更多示例请查看 [`examples/`](./examples) 目录。

---

## 📁 项目结构

```
unified-av-dataset-toolkit/
├── src/
│   └── unified_av_dataset_toolkit/
│       ├── __init__.py          # 包入口，导出所有公共API
│       ├── cli.py               # 统一命令行接口
│       ├── converters/          # 格式转换器
│       │   ├── base.py          # 转换器基类
│       │   ├── argoverse2_to_kitti.py
│       │   ├── once_to_kitti.py
│       │   └── openlane_v2_processor.py
│       ├── cleaners/            # 数据清洗工具
│       │   └── kitti_occlusion_filter.py
│       ├── visualization/       # 可视化工具
│       │   ├── kitti_visualizer.py
│       │   └── lane_visualizer.py
│       └── utils/               # 通用工具
│           ├── kitti_format.py  # KITTI格式读写
│           ├── coordinate.py    # 坐标系统转换
│           ├── calibration.py   # 标定参数处理
│           └── io.py            # 文件IO工具
├── examples/                    # 使用示例脚本
├── tests/                       # 单元测试
├── docs/                        # 文档
├── scripts/                     # 辅助脚本
├── pyproject.toml               # 项目配置
├── README.md
├── CHANGELOG.md
├── LICENSE
└── .gitignore
```

---

## 📊 支持的数据集

| 数据集 | 类型 | 目标格式 | 状态 |
|--------|------|----------|------|
| Argoverse 2 | 3D目标检测 | KITTI | ✅ 已支持 |
| ONCE | 3D目标检测 | KITTI | ✅ 已支持 |
| OpenLane-V2 | 3D车道线 | 自定义JSON | ✅ 已支持 |

> 计划支持：nuScenes、Waymo、ApolloScape、KITTI-360 等

---

## 🎯 为什么选择这个工具箱？

### 1. 统一接口，降低学习成本
所有数据集转换器遵循统一的基类接口，学会一个就会用所有。

### 2. 3D目标 + 3D车道线，复合训练友好
同时支持两类标注，适合多任务学习、复合训练场景。

### 3. 代码质量高，工程规范
- 面向对象设计，模块化架构
- 完整的类型注解（typing）
- 详细的文档字符串（docstring）
- 统一的错误处理和日志系统

### 4. 开箱即用的CLI
无需写代码，命令行一键转换。

---

## 🧪 开发

### 运行测试

```bash
pip install -e ".[dev]"
pytest tests/
```

### 代码检查

```bash
# 代码风格检查
ruff check src/

# 代码格式化
black src/
isort src/
```

---

## 📝 路线图

- [ ] 支持 nuScenes → KITTI 转换
- [ ] 支持 Waymo → KITTI 转换
- [ ] 数据集统计分析工具
- [ ] 数据增强工具
- [ ] 可视化GUI界面
- [ ] 完整的单元测试覆盖
- [ ] 详细的API文档

---

## 🤝 贡献

欢迎贡献代码、报告问题或提出新功能建议！

1. Fork 本仓库
2. 创建你的特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交你的改动 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启一个 Pull Request

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

---

## ⚠️ 免责声明

本工具仅用于学术研究和开发用途。使用时请遵守各数据集的使用协议和许可证。
