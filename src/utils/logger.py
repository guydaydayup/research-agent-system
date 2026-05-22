"""
日志工具 - 统一日志管理
支持控制台和文件输出，使用rich美化终端显示
"""

import os
import sys
import logging
from datetime import datetime

from rich.console import Console
from rich.logging import RichHandler

console = Console()


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    获取日志记录器
    
    Args:
        name: 日志名称
        level: 日志级别
        
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    logger = logging.getLogger(name)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Rich控制台Handler
    console_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=True,
    )
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        logging.Formatter("%(message)s", datefmt="[%X]")
    )
    logger.addHandler(console_handler)

    # 文件Handler
    log_dir = "output"
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(
        os.path.join(log_dir, "system.log"),
        encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    )
    logger.addHandler(file_handler)

    return logger


def log_execution_summary(
    total_time: float,
    steps_completed: int,
    total_steps: int,
    llm_calls: int,
    llm_tokens: int
):
    """输出执行摘要"""
    from rich.table import Table

    table = Table(title="📋 执行摘要", show_header=True, header_style="bold magenta")
    table.add_column("指标", style="cyan")
    table.add_column("值", style="green")

    table.add_row("总执行时间", f"{total_time:.1f} 秒")
    table.add_row("完成步骤", f"{steps_completed}/{total_steps}")
    table.add_row("LLM调用次数", str(llm_calls))
    table.add_row("Token消耗总量", f"{llm_tokens:,}")

    console.print(table)
