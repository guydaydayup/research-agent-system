"""
文件处理工具
"""

import os
import json
from typing import Dict, Any, List, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


def ensure_dir(filepath: str) -> str:
    """确保目录存在"""
    dir_path = os.path.dirname(filepath)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    return filepath


def save_json(data: Any, filepath: str, indent: int = 2):
    """保存JSON文件"""
    ensure_dir(filepath)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    logger.info(f"JSON文件已保存 | path={filepath}")


def load_json(filepath: str) -> Optional[Dict[str, Any]]:
    """加载JSON文件"""
    if not os.path.exists(filepath):
        logger.warning(f"文件不存在: {filepath}")
        return None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"JSON加载失败: {filepath} | error={e}")
        return None


def save_text(content: str, filepath: str):
    """保存文本文件"""
    ensure_dir(filepath)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"文本文件已保存 | path={filepath}")


def list_files(directory: str, extensions: Optional[List[str]] = None) -> List[str]:
    """列出目录中的文件"""
    if not os.path.exists(directory):
        return []
    files = []
    for f in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, f)):
            if extensions is None or any(f.endswith(ext) for ext in extensions):
                files.append(os.path.join(directory, f))
    return sorted(files)
