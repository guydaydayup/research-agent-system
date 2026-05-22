"""
Agent模块测试 - 四大Agent的单元测试
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.base_agent import AgentInput, AgentOutput
from src.core.llm_engine import LLMEngine, LLMResponse


class MockLLMEngine:
    """Mock LLM引擎，用于测试"""

    def __init__(self):
        self.call_count = 0
        self.total_tokens = 0

    def chat(self, messages, **kwargs):
        self.call_count += 1
        return LLMResponse(
            content='{"research_method": "测试方法", "core_conclusion": "测试结论", '
                    '"innovation": "测试创新", "limitations": "测试局限", '
                    '"quality_score": 0.8, "key_data": []}',
            model="mock-model",
            usage={"total_tokens": 100},
            latency_ms=50.0
        )

    def simple_chat(self, system_prompt, user_message):
        self.call_count += 1
        return "这是Mock LLM的回复。基于分析，研究发现..."

    def get_stats(self):
        return {
            "total_calls": self.call_count,
            "total_tokens_used": self.total_tokens
        }


class TestLiteratureAgent(unittest.TestCase):
    """文献检索Agent测试"""

    def test_literature_agent_init(self):
        """测试Agent初始化"""
        from src.agents.literature_agent import LiteratureAgent
        mock_llm = MockLLMEngine()
        agent = LiteratureAgent(mock_llm, {"max_results": 20})
        self.assertEqual(agent.get_name(), "literature_agent")
        self.assertEqual(agent.max_results, 20)

    def test_literature_agent_validate(self):
        """测试输入校验"""
        from src.agents.literature_agent import LiteratureAgent
        mock_llm = MockLLMEngine()
        agent = LiteratureAgent(mock_llm)

        valid_input = AgentInput(task_description="测试文献检索")
        self.assertTrue(agent.validate_input(valid_input))

        invalid_input = AgentInput(task_description="")
        self.assertFalse(agent.validate_input(invalid_input))

    def test_literature_agent_deduplicate(self):
        """测试文献去重"""
        from src.agents.literature_agent import LiteratureAgent
        mock_llm = MockLLMEngine()
        agent = LiteratureAgent(mock_llm)

        papers = [
            {"title": "Test Paper", "authors": ["A"]},
            {"title": "Test Paper", "authors": ["A"]},  # 重复
            {"title": "Another Paper", "authors": ["B"]},
        ]
        result = agent._deduplicate(papers)
        self.assertEqual(len(result), 2)


class TestDataAnalysisAgent(unittest.TestCase):
    """数据解析Agent测试"""

    def test_data_agent_init(self):
        """测试Agent初始化"""
        from src.agents.data_analysis_agent import DataAnalysisAgent
        mock_llm = MockLLMEngine()
        agent = DataAnalysisAgent(mock_llm, {"supported_formats": ["csv"]})
        self.assertEqual(agent.get_name(), "data_analysis_agent")

    def test_data_agent_validate(self):
        """测试输入校验"""
        from src.agents.data_analysis_agent import DataAnalysisAgent
        mock_llm = MockLLMEngine()
        agent = DataAnalysisAgent(mock_llm)
        self.assertTrue(agent.validate_input(AgentInput(task_description="test")))

    def test_data_clean(self):
        """测试数据清洗"""
        from src.agents.data_analysis_agent import DataAnalysisAgent
        import pandas as pd
        mock_llm = MockLLMEngine()
        agent = DataAnalysisAgent(mock_llm)

        df = pd.DataFrame({"a": [1, 2, None, 4, 5], "b": [1, 1, 2, 2, 3]})
        cleaned = agent._clean_data(df)
        self.assertFalse(cleaned["a"].isna().any())


class TestReasoningAgent(unittest.TestCase):
    """逻辑推演Agent测试"""

    def test_reasoning_agent_init(self):
        """测试Agent初始化"""
        from src.agents.reasoning_agent import ReasoningAgent
        from src.core.chain_engine import ChainReasoningEngine
        mock_llm = MockLLMEngine()
        chain_engine = ChainReasoningEngine(mock_llm, {"max_reasoning_rounds": 3})
        agent = ReasoningAgent(mock_llm, chain_engine, {"reasoning_depth": "deep"})
        self.assertEqual(agent.get_name(), "reasoning_agent")
        self.assertEqual(agent.reasoning_depth, "deep")


class TestWritingAgent(unittest.TestCase):
    """文稿整编Agent测试"""

    def test_writing_agent_init(self):
        """测试Agent初始化"""
        from src.agents.writing_agent import WritingAgent
        mock_llm = MockLLMEngine()
        agent = WritingAgent(mock_llm, {"output_formats": ["markdown"]})
        self.assertEqual(agent.get_name(), "writing_agent")

    def test_writing_agent_build_context(self):
        """测试报告上下文构建"""
        from src.agents.writing_agent import WritingAgent
        mock_llm = MockLLMEngine()
        agent = WritingAgent(mock_llm)

        context = agent._build_report_context(
            literature_data={
                "literature_summary": "测试文献综述",
                "literature_data": [
                    {"title": "论文1", "research_method": "方法1",
                     "core_conclusion": "结论1", "innovation": "创新1"}
                ]
            },
            analysis_data={"data_interpretation": "数据解读结果"},
            reasoning_data={"comprehensive_conclusion": "综合推理结论"},
            research_topic="AI研究"
        )

        self.assertIn("AI研究", context)
        self.assertIn("文献综述", context)
        self.assertIn("数据解读", context)
        self.assertIn("推理结论", context)


if __name__ == "__main__":
    unittest.main(verbosity=2)
