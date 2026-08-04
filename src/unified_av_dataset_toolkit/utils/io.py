"""
文件IO工具模块
提供通用的文件读写、目录操作等工具函数
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional


def ensure_dir(path: str) -> Path:
    """
    确保目录存在，不存在则创建

    Args:
        path: 目录路径

    Returns:
        Path对象
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_files(
    directory: str,
    suffix: str = None,
    recursive: bool = False,
) -> List[Path]:
    """
    列出目录下的文件

    Args:
        directory: 目录路径
        suffix: 文件后缀过滤（如 '.txt'），None表示不过滤
        recursive: 是否递归子目录

    Returns:
        文件路径列表
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    if recursive:
        files = list(directory.rglob("*"))
    else:
        files = list(directory.glob("*"))

    # 只保留文件
    files = [f for f in files if f.is_file()]

    # 按后缀过滤
    if suffix:
        files = [f for f in files if f.suffix == suffix]

    return sorted(files)


def load_json(json_path: str) -> Dict[str, Any]:
    """
    加载JSON文件

    Args:
        json_path: JSON文件路径

    Returns:
        解析后的字典
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], json_path: str, indent: int = 2) -> None:
    """
    保存JSON文件

    Args:
        data: 要保存的数据
        json_path: 保存路径
        indent: 缩进空格数
    """
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def get_file_stem(path: str) -> str:
    """
    获取文件名（不含后缀）

    Args:
        path: 文件路径

    Returns:
        文件名（不含后缀）
    """
    return Path(path).stem


def get_parent_dir(path: str) -> Path:
    """
    获取父目录

    Args:
        path: 文件路径

    Returns:
        父目录Path对象
    """
    return Path(path).parent


def safe_filename(name: str) -> str:
    """
    生成安全的文件名（替换非法字符）

    Args:
        name: 原始文件名

    Returns:
        安全的文件名
    """
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        name = name.replace(char, "_")
    return name
