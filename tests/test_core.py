"""
单元测试 - 核心框架测试
测试LLM引擎、长链推理引擎、Agent基类、调度器
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput, AgentStatus
from src.core.scheduler import Scheduler, PipelineResult
from src.schemas.models import (
    LiteraturePaper, DataAnalysisResult, ReasoningResult,
    ResearchReport, PipelineTask, TaskStatus
)


class TestBaseAgent(unittest.TestCase):
    """Agent基类测试"""

    def test_agent_input_creation(self):
        """测试AgentInput创建"""
        inp = AgentInput(
            task_description="测试任务",
            data={"key": "value"},
            context="测试上下文"
        )
        self.assertEqual(inp.task_description, "测试任务")
        self.assertEqual(inp.data["key"], "value")

    def test_agent_output_creation(self):
        """测试AgentOutput创建"""
        out = AgentOutput(
            success=True,
            result={"data": "test"},
            message="执行成功",
            artifacts=["output/test.md"]
        )
        self.assertTrue(out.success)
        self.assertEqual(len(out.artifacts), 1)

    def test_agent_status_enum(self):
        """测试Agent状态枚举"""
        self.assertEqual(AgentStatus.IDLE.value, "idle")
        self.assertEqual(AgentStatus.RUNNING.value, "running")
        self.assertEqual(AgentStatus.COMPLETED.value, "completed")
        self.assertEqual(AgentStatus.FAILED.value, "failed")


class TestScheduler(unittest.TestCase):
    """调度器测试"""

    def test_scheduler_init(self):
        """测试调度器初始化"""
        scheduler = Scheduler({"mode": "sequential"})
        self.assertEqual(scheduler.mode, "sequential")

    def test_register_and_pipeline(self):
        """测试Agent注册和流水线"""
        scheduler = Scheduler({"mode": "sequential"})

        # 创建Mock Agent
        mock_agent = MagicMock(spec=BaseAgent)
        mock_agent.get_name.return_value = "test_agent"
        mock_agent.run.return_value = AgentOutput(
            success=True,
            result={"test": "data"},
            message="成功"
        )

        scheduler.register_agent(mock_agent)
        scheduler.add_pipeline_step("test_agent")

        # 执行流水线
        result = scheduler.run_pipeline({
            "task_description": "测试流水线",
            "data": {"key": "value"}
        })

        self.assertTrue(result.success)
        self.assertEqual(result.steps_completed, 1)
        self.assertEqual(result.total_steps, 1)

    def test_pipeline_status(self):
        """测试流水线状态"""
        scheduler = Scheduler()
        status = scheduler.get_pipeline_status()
        self.assertIn("mode", status)
        self.assertIn("registered_agents", status)


class TestSchemas(unittest.TestCase):
    """数据Schema测试"""

    def test_literature_paper(self):
        """测试文献数据模型"""
        paper = LiteraturePaper(
            title="测试论文标题",
            authors=["作者1", "作者2"],
            research_method="深度学习",
            core_conclusion="模型效果显著提升",
            quality_score=0.85
        )
        self.assertEqual(paper.title, "测试论文标题")
        self.assertEqual(len(paper.authors), 2)
        self.assertAlmostEqual(paper.quality_score, 0.85)

    def test_pipeline_task(self):
        """测试流水线任务模型"""
        task = PipelineTask(
            task_id="task_001",
            research_topic="AI在医学影像中的应用",
            literature_keywords=["deep learning", "medical imaging"],
            status=TaskStatus.PENDING
        )
        self.assertEqual(task.status, TaskStatus.PENDING)
        self.assertEqual(len(task.literature_keywords), 2)

    def test_research_report(self):
        """测试科研报告模型"""
        report = ResearchReport(
            title="AI医学影像分析报告",
            research_topic="AI在医学影像中的应用",
            content="# 报告内容\n测试内容",
            format="markdown",
            word_count=100
        )
        self.assertEqual(report.format, "markdown")

    def test_reasoning_result(self):
        """测试推理结果模型"""
        result = ReasoningResult(
            task_type="cross_literature",
            conclusion="文献间存在明显演进关系",
            confidence=0.85,
            reasoning_rounds=3,
            key_findings=["发现1", "发现2"],
            gaps=["漏洞1"]
        )
        self.assertEqual(result.reasoning_rounds, 3)
        self.assertEqual(len(result.gaps), 1)


class TestDataProcessor(unittest.TestCase):
    """数据处理器测试"""

    def test_data_processor_normalize(self):
        """测试数据归一化"""
        from src.utils.data_processor import DataProcessor
        import pandas as pd
        import numpy as np

        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
        result = DataProcessor.normalize(df, method="minmax")
        self.assertAlmostEqual(result["a"].min(), 0.0, places=5)
        self.assertAlmostEqual(result["a"].max(), 1.0, places=5)

    def test_data_processor_describe(self):
        """测试数据描述统计"""
        from src.utils.data_processor import DataProcessor
        import pandas as pd

        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        stats = DataProcessor.describe_data(df)
        self.assertIn("a", stats)
        self.assertAlmostEqual(stats["a"]["mean"], 3.0)

    def test_data_processor_outliers(self):
        """测试异常值检测"""
        from src.utils.data_processor import DataProcessor
        import pandas as pd

        df = pd.DataFrame({"a": [1, 2, 3, 4, 100]})
        outliers = DataProcessor.detect_outliers_iqr(df)
        self.assertIn("a", outliers)


class TestConfigLoader(unittest.TestCase):
    """配置加载器测试"""

    def test_default_config(self):
        """测试默认配置"""
        from src.utils.config_loader import ConfigLoader
        loader = ConfigLoader("nonexistent.yaml")
        config = loader.load()
        self.assertIn("llm", config)
        self.assertIn("pipeline", config)


if __name__ == "__main__":
    unittest.main(verbosity=2)
