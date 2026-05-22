"""
流水线管理器 - 系统主入口管理
负责初始化所有组件、编排完整工作流
"""

import os
import json
from typing import Dict, Any, Optional
from datetime import datetime

from src.core.llm_engine import LLMEngine
from src.core.chain_engine import ChainReasoningEngine
from src.core.scheduler import Scheduler, PipelineResult
from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class Pipeline:
    """
    科研分析流水线管理器
    
    编排四大Agent的完整工作流：
    文献检索 → 数据解析运算 → 逻辑推演 → 文稿整编
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化流水线
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_loader = ConfigLoader(config_path)
        self.config = self.config_loader.load()

        # 初始化LLM引擎
        llm_config = self.config.get("llm", {})
        self.llm_engine = LLMEngine(llm_config)

        # 初始化长链推理引擎
        chain_config = self.config.get("chain_reasoning", {})
        self.chain_engine = ChainReasoningEngine(self.llm_engine, chain_config)

        # 初始化调度器
        scheduler_config = self.config.get("pipeline", {})
        self.scheduler = Scheduler(scheduler_config)

        # 初始化四大Agent
        self._init_agents()

        # 编排流水线步骤
        self._setup_pipeline()

        logger.info("科研分析流水线初始化完成")

    def _init_agents(self):
        """初始化四大Agent"""
        from src.agents.literature_agent import LiteratureAgent
        from src.agents.data_analysis_agent import DataAnalysisAgent
        from src.agents.reasoning_agent import ReasoningAgent
        from src.agents.writing_agent import WritingAgent

        # 文献检索Agent
        lit_config = self.config.get("literature_agent", {})
        self.literature_agent = LiteratureAgent(self.llm_engine, lit_config)
        self.scheduler.register_agent(self.literature_agent)

        # 数据解析运算Agent
        data_config = self.config.get("data_agent", {})
        self.data_agent = DataAnalysisAgent(self.llm_engine, data_config)
        self.scheduler.register_agent(self.data_agent)

        # 逻辑推演Agent
        reason_config = self.config.get("reasoning_agent", {})
        self.reasoning_agent = ReasoningAgent(
            self.llm_engine, self.chain_engine, reason_config
        )
        self.scheduler.register_agent(self.reasoning_agent)

        # 文稿整编Agent
        write_config = self.config.get("writing_agent", {})
        self.writing_agent = WritingAgent(self.llm_engine, write_config)
        self.scheduler.register_agent(self.writing_agent)

    def _setup_pipeline(self):
        """编排流水线步骤"""
        # 步骤1: 文献检索
        self.scheduler.add_pipeline_step("literature_agent")

        # 步骤2: 数据解析运算（接收文献检索结果）
        self.scheduler.add_pipeline_step(
            "data_analysis_agent",
            input_mapping={"literature_agent": "literature_data"}
        )

        # 步骤3: 逻辑推演（接收文献和数据结果）
        self.scheduler.add_pipeline_step(
            "reasoning_agent",
            input_mapping={
                "literature_agent": "literature_data",
                "data_analysis_agent": "analysis_data"
            }
        )

        # 步骤4: 文稿整编（接收所有前序结果）
        self.scheduler.add_pipeline_step(
            "writing_agent",
            input_mapping={
                "literature_agent": "literature_data",
                "data_analysis_agent": "analysis_data",
                "reasoning_agent": "reasoning_data"
            }
        )

    def run(
        self,
        research_topic: str,
        literature_keywords: Optional[list] = None,
        data_files: Optional[list] = None,
        output_format: str = "markdown"
    ) -> PipelineResult:
        """
        运行完整科研分析流水线
        
        Args:
            research_topic: 研究主题/方向
            literature_keywords: 文献检索关键词
            data_files: 实验数据文件路径
            output_format: 输出格式
            
        Returns:
            PipelineResult: 流水线执行结果
        """
        logger.info(f"科研分析流水线启动 | topic={research_topic}")

        task_data = {
            "task_description": f"科研分析任务：{research_topic}",
            "context": research_topic,
            "research_topic": research_topic,
            "literature_keywords": literature_keywords or [],
            "data_files": data_files or [],
            "output_format": output_format,
            "timestamp": datetime.now().isoformat()
        }

        result = self.scheduler.run_pipeline(task_data)

        # 输出LLM使用统计
        stats = self.llm_engine.get_stats()
        logger.info(
            f"流水线结束 | LLM统计: calls={stats['total_calls']}, "
            f"tokens={stats['total_tokens_used']}"
        )

        return result

    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        return {
            "llm_stats": self.llm_engine.get_stats(),
            "pipeline_status": self.scheduler.get_pipeline_status(),
            "agents": {
                "literature_agent": self.literature_agent.get_status(),
                "data_analysis_agent": self.data_agent.get_status(),
                "reasoning_agent": self.reasoning_agent.get_status(),
                "writing_agent": self.writing_agent.get_status(),
            }
        }
