"""
转换器基类
定义所有数据集转换器的统一接口
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional
import logging


class BaseConverter(ABC):
    """
    数据集转换器基类

    所有具体的数据集转换器都应继承此类，
    实现统一的转换接口，方便调用和扩展。

    Attributes:
        input_dir: 输入数据集根目录
        output_dir: 输出结果根目录
        logger: 日志记录器
        category_mapping: 类别映射表 {原类别: 目标类别}
    """

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        category_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        初始化转换器

        Args:
            input_dir: 输入数据集根目录
            output_dir: 输出结果根目录
            category_mapping: 类别映射表，None则使用默认映射
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.category_mapping = category_mapping or self._default_category_mapping()

        # 初始化日志
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "[%(asctime)s] %(name)s - %(levelname)s: %(message)s",
                datefmt="%H:%M:%S",
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def _default_category_mapping(self) -> Dict[str, str]:
        """
        返回默认的类别映射表

        Returns:
            {原类别名: 目标类别名}
        """
        pass

    @abstractmethod
    def convert(self) -> None:
        """
        执行转换（主入口）

        子类必须实现此方法，完成从源格式到目标格式的完整转换。
        """
        pass

    def map_category(self, source_category: str) -> Optional[str]:
        """
        将源数据集中的类别名映射到目标类别名

        Args:
            source_category: 源类别名

        Returns:
            目标类别名，若不在映射表中则返回None
        """
        return self.category_mapping.get(source_category)

    def _create_output_structure(self, subdirs: list) -> None:
        """
        创建输出目录结构

        Args:
            subdirs: 子目录列表
        """
        for subdir in subdirs:
            (self.output_dir / subdir).mkdir(parents=True, exist_ok=True)

    def log_progress(self, current: int, total: int, prefix: str = "") -> None:
        """
        打印进度信息

        Args:
            current: 当前进度
            total: 总数
            prefix: 前缀文字
        """
        if total > 0:
            percent = current / total * 100
            self.logger.info(f"{prefix} 进度: {current}/{total} ({percent:.1f}%)")
