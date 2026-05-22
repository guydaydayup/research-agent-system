"""
演示脚本 - 快速验证系统各模块功能
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def demo_literature_agent():
    """演示文献检索Agent"""
    from src.agents.literature_agent import LiteratureAgent
    from src.core.base_agent import AgentInput
    from unittest.mock import MagicMock

    console.print("\n[bold cyan]═══ 文献检索Agent 演示 ═══[/bold cyan]\n")

    # Mock LLM
    mock_llm = MagicMock()
    mock_llm.chat.return_value = MagicMock(
        content=json.dumps({
            "research_method": "深度卷积神经网络",
            "core_conclusion": "模型在测试集上达到95.3%的准确率",
            "innovation": "提出多尺度特征融合机制",
            "limitations": "样本量较小，需进一步验证",
            "quality_score": 0.85,
            "key_data": ["准确率: 95.3%", "F1: 0.94", "样本量: 5000"]
        }, ensure_ascii=False)
    )
    mock_llm.simple_chat.return_value = "本领域研究主要集中在深度学习方法的应用..."

    agent = LiteratureAgent(mock_llm, {"max_results": 10})

    result = agent.run(AgentInput(
        task_description="检索大语言模型相关文献",
        data={
            "research_topic": "大语言模型在医学影像中的应用",
            "literature_keywords": ["LLM", "medical imaging", "deep learning"]
        }
    ))

    console.print(f"  执行状态: {'[green]成功[/green]' if result.success else '[red]失败[/red]'}")
    console.print(f"  输出消息: {result.message}")
    console.print(f"  结果数据: {json.dumps(result.result, ensure_ascii=False, indent=2)[:500]}")
    return result.success


def demo_data_agent():
    """演示数据解析Agent"""
    from src.agents.data_analysis_agent import DataAnalysisAgent
    from src.core.base_agent import AgentInput
    from unittest.mock import MagicMock

    console.print("\n[bold cyan]═══ 数据解析运算Agent 演示 ═══[/bold cyan]\n")

    mock_llm = MagicMock()
    mock_llm.simple_chat.return_value = "数据分析表明，实验组与对照组存在显著差异..."

    agent = DataAnalysisAgent(mock_llm)

    result = agent.run(AgentInput(
        task_description="分析实验数据",
        data={
            "research_topic": "医学影像AI诊断",
            "data_files": [],
            "literature_data": [
                {"title": "论文1", "research_method": "CNN", "core_conclusion": "准确率95%"}
            ]
        }
    ))

    console.print(f"  执行状态: {'[green]成功[/green]' if result.success else '[red]失败[/red]'}")
    console.print(f"  输出消息: {result.message}")
    return result.success


def demo_reasoning_agent():
    """演示逻辑推演Agent"""
    from src.agents.reasoning_agent import ReasoningAgent
    from src.core.chain_engine import ChainReasoningEngine
    from src.core.base_agent import AgentInput
    from unittest.mock import MagicMock

    console.print("\n[bold cyan]═══ 逻辑推演Agent 演示 ═══[/bold cyan]\n")

    mock_llm = MagicMock()
    mock_llm.chat.return_value = MagicMock(
        content=json.dumps({
            "step_analysis": "分析文献间的关联关系...",
            "conclusion": "文献间存在明显的技术演进脉络",
            "confidence": 0.85,
            "supporting_evidence": ["证据1", "证据2"],
            "gaps_found": [],
            "next_focus": ["深入分析"]
        }, ensure_ascii=False)
    )
    mock_llm.simple_chat.return_value = "综合分析表明，该领域研究呈现三个主要趋势..."

    chain_engine = ChainReasoningEngine(mock_llm, {"max_reasoning_rounds": 2})
    agent = ReasoningAgent(mock_llm, chain_engine, {"reasoning_depth": "medium"})

    result = agent.run(AgentInput(
        task_description="逻辑推演分析",
        data={
            "research_topic": "AI医学影像诊断",
            "literature_data": [
                {"title": "论文1", "research_method": "CNN", "core_conclusion": "结论1"}
            ],
            "analysis_data": {"test": "data"}
        }
    ))

    console.print(f"  执行状态: {'[green]成功[/green]' if result.success else '[red]失败[/red]'}")
    console.print(f"  输出消息: {result.message}")
    return result.success


def demo_writing_agent():
    """演示文稿整编Agent"""
    from src.agents.writing_agent import WritingAgent
    from src.core.base_agent import AgentInput
    from unittest.mock import MagicMock

    console.print("\n[bold cyan]═══ 文稿整编Agent 演示 ═══[/bold cyan]\n")

    mock_llm = MagicMock()
    mock_llm.chat.return_value = MagicMock(
        content="# 科研分析报告\n\n## 摘要\n本报告分析了...\n\n## 1. 引言\n...\n\n## 2. 文献综述\n...\n\n## 3. 结论\n..."
    )
    mock_llm.simple_chat.return_value = mock_llm.chat.return_value.content

    agent = WritingAgent(mock_llm, {"auto_proofread": False})

    result = agent.run(AgentInput(
        task_description="生成科研报告",
        data={
            "research_topic": "AI医学影像诊断研究",
            "literature_data": {
                "literature_summary": "测试综述",
                "literature_data": []
            },
            "analysis_data": {},
            "reasoning_data": {"comprehensive_conclusion": "综合结论"},
            "output_format": "markdown"
        }
    ))

    console.print(f"  执行状态: {'[green]成功[/green]' if result.success else '[red]失败[/red]'}")
    console.print(f"  输出消息: {result.message}")
    if result.artifacts:
        console.print(f"  生成文件: {result.artifacts}")
    return result.success


def demo_scheduler():
    """演示调度器"""
    from src.core.scheduler import Scheduler
    from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
    from unittest.mock import MagicMock

    console.print("\n[bold cyan]═══ 调度器演示 ═══[/bold cyan]\n")

    scheduler = Scheduler({"mode": "sequential"})

    # 创建Mock Agent
    for i, name in enumerate(["agent_1", "agent_2", "agent_3"]):
        mock_agent = MagicMock(spec=BaseAgent)
        mock_agent.get_name.return_value = name
        mock_agent.run.return_value = AgentOutput(
            success=True,
            result={"step": i + 1},
            message=f"Agent {name} 执行成功"
        )
        scheduler.register_agent(mock_agent)
        scheduler.add_pipeline_step(name)

    result = scheduler.run_pipeline({
        "task_description": "测试调度器",
        "data": {"test": True}
    })

    console.print(f"  执行状态: {'[green]成功[/green]' if result.success else '[red]失败[/red]'}")
    console.print(f"  完成步骤: {result.steps_completed}/{result.total_steps}")
    console.print(f"  执行时间: {result.execution_time_seconds:.2f}秒")
    return result.success


def main():
    """运行所有演示"""
    console.print(Panel(
        "[bold]多Agent协同科研分析系统 - 模块功能演示[/bold]\n"
        "使用Mock LLM验证各模块独立运行能力",
        title="系统演示",
        border_style="cyan"
    ))

    results = {}
    demos = [
        ("文献检索Agent", demo_literature_agent),
        ("数据解析Agent", demo_data_agent),
        ("逻辑推演Agent", demo_reasoning_agent),
        ("文稿整编Agent", demo_writing_agent),
        ("调度器", demo_scheduler),
    ]

    for name, demo_func in demos:
        try:
            success = demo_func()
            results[name] = "✓ 通过" if success else "✗ 失败"
        except Exception as e:
            results[name] = f"✗ 异常: {e}"
            console.print(f"[red]  错误: {e}[/red]")

    # 汇总结果
    console.print("\n[bold cyan]═══ 演示结果汇总 ═══[/bold cyan]\n")
    table = Table(title="模块测试结果")
    table.add_column("模块", style="cyan")
    table.add_column("状态", style="green")

    for name, status in results.items():
        table.add_row(name, status)

    console.print(table)

    all_passed = all("通过" in v for v in results.values())
    if all_passed:
        console.print("\n[bold green]✓ 所有模块演示通过！[/bold green]\n")
    else:
        console.print("\n[bold yellow]⚠ 部分模块存在问题，请检查[/bold yellow]\n")


if __name__ == "__main__":
    main()
