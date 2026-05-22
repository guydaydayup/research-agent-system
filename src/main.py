"""
主入口 - 系统启动与演示
"""

import os
import sys
import argparse
import time
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()


def print_banner():
    """打印系统横幅"""
    banner = Text()
    banner.append("╔══════════════════════════════════════════════════════╗\n", style="bold cyan")
    banner.append("║  多Agent协同智能科研分析与数据研判系统 v1.0.0        ║\n", style="bold cyan")
    banner.append("║  Multi-Agent Collaborative Research Analysis System  ║\n", style="bold cyan")
    banner.append("╚══════════════════════════════════════════════════════╝\n", style="bold cyan")
    console.print(banner)


def run_pipeline_demo(research_topic: str, config_path: str = None):
    """
    运行流水线演示
    
    Args:
        research_topic: 研究主题
        config_path: 配置文件路径
    """
    print_banner()
    console.print(f"\n[bold green]研究方向:[/bold green] {research_topic}")
    console.print(f"[bold green]启动时间:[/bold green] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    from src.core.pipeline import Pipeline
    from src.utils.logger import log_execution_summary

    try:
        # 初始化流水线
        console.print("[yellow]⏳ 正在初始化系统...[/yellow]")
        pipeline = Pipeline(config_path)

        # 显示系统信息
        info = pipeline.get_system_info()
        console.print(f"[green]✓ LLM引擎:[/green] {info['llm_stats']['model']}")
        console.print(f"[green]✓ 已注册Agent:[/green] {len(info['pipeline_status']['registered_agents'])}个")
        console.print(f"[green]✓ 流水线步骤:[/green] {info['pipeline_status']['total_steps']}步\n")

        # 显示工作流
        console.print(Panel(
            "[bold cyan]Agent工作流:[/bold cyan]\n"
            "  ① 文献检索Agent → 批量采集、去重、萃取\n"
            "  ② 数据解析运算Agent → 清洗、统计、建模\n"
            "  ③ 逻辑推演Agent → 跨文献溯源、因果推导、漏洞校验\n"
            "  ④ 文稿整编Agent → 整合、校对、报告生成",
            title="流水线架构",
            border_style="blue"
        ))

        console.print(f"\n[yellow]⏳ 开始执行科研分析流水线...[/yellow]\n")

        # 执行流水线
        start_time = time.time()
        result = pipeline.run(
            research_topic=research_topic,
            literature_keywords=[research_topic],
            output_format="markdown"
        )
        elapsed = time.time() - start_time

        # 显示执行摘要
        console.print(f"\n[bold green]✓ 流水线执行完成[/bold green]\n")

        log_execution_summary(
            total_time=elapsed,
            steps_completed=result.steps_completed,
            total_steps=result.total_steps,
            llm_calls=info['llm_stats']['total_calls'],
            llm_tokens=info['llm_stats']['total_tokens_used']
        )

        # 显示各Agent执行结果
        for agent_name, output in result.agent_outputs.items():
            status = "[green]✓ 成功[/green]" if output.success else "[red]✗ 失败[/red]"
            console.print(f"  {agent_name}: {status} - {output.message}")

        if result.error:
            console.print(f"\n[red]错误信息: {result.error}[/red]")

        return result

    except Exception as e:
        console.print(f"\n[red]✗ 系统异常: {str(e)}[/red]")
        import traceback
        traceback.print_exc()
        return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="多Agent协同智能科研分析与数据研判系统"
    )
    parser.add_argument(
        "--topic", "-t",
        type=str,
        default="大语言模型在医学影像诊断中的应用研究",
        help="研究主题/方向"
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/config.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="运行测试模式"
    )

    args = parser.parse_args()

    if args.test:
        console.print("[yellow]运行测试模式...[/yellow]\n")
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        sys.exit(result.returncode)
    else:
        run_pipeline_demo(args.topic, args.config)


if __name__ == "__main__":
    main()
