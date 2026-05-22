"""
文稿整编Agent - 成果输出层
整合全流程数据、文献观点、逻辑结论，输出标准化科研成果
"""

import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
from src.core.llm_engine import LLMEngine, LLMMessage
from src.prompts.writing_prompts import WritingPrompts
from src.utils.logger import get_logger

logger = get_logger(__name__)


class WritingAgent(BaseAgent):
    """
    文稿整编Agent
    
    核心功能：
    - 汇总前序模块的结构化输出
    - 按学术规范搭建报告框架
    - 自动删减冗余、校对逻辑冲突
    - 输出标准化科研文稿
    """

    def __init__(self, llm_engine: LLMEngine, config: Optional[Dict[str, Any]] = None):
        super().__init__("writing_agent", llm_engine, config)
        self.output_formats = self.config.get("output_formats", ["markdown"])
        self.citation_style = self.config.get("citation_style", "apa")
        self.auto_proofread = self.config.get("auto_proofread", True)
        self.prompts = WritingPrompts()

    def validate_input(self, agent_input: AgentInput) -> bool:
        return True

    def get_name(self) -> str:
        return self.name

    def _build_report_context(
        self,
        literature_data: Dict[str, Any],
        analysis_data: Dict[str, Any],
        reasoning_data: Dict[str, Any],
        research_topic: str
    ) -> str:
        """构建报告上下文"""
        context = f"# 研究主题：{research_topic}\n\n"

        # 文献综述部分
        if literature_data:
            context += "## 一、文献综述素材\n\n"
            lit_summary = literature_data.get("literature_summary", "")
            if lit_summary:
                context += f"{lit_summary}\n\n"

            papers = literature_data.get("literature_data", [])
            if papers:
                context += "### 核心文献清单\n\n"
                for i, p in enumerate(papers[:15], 1):
                    context += (
                        f"{i}. **{p.get('title', 'N/A')}**\n"
                        f"   - 方法: {p.get('research_method', 'N/A')}\n"
                        f"   - 结论: {p.get('core_conclusion', 'N/A')}\n"
                        f"   - 创新点: {p.get('innovation', 'N/A')}\n\n"
                    )

        # 数据分析部分
        if analysis_data:
            context += "## 二、数据分析结果\n\n"
            interpretation = analysis_data.get("data_interpretation", "")
            if interpretation:
                context += f"{interpretation}\n\n"

        # 逻辑推演部分
        if reasoning_data:
            context += "## 三、逻辑推演结论\n\n"
            comprehensive = reasoning_data.get("comprehensive_conclusion", "")
            if comprehensive:
                context += f"{comprehensive}\n\n"

        return context

    def _generate_report(
        self,
        context: str,
        research_topic: str,
        output_format: str = "markdown"
    ) -> str:
        """生成科研报告"""
        prompt = self.prompts.build_report_prompt(context, research_topic, output_format)

        messages = [
            LLMMessage(role="system", content=self.prompts.get_system_prompt()),
            LLMMessage(role="user", content=prompt)
        ]

        response = self.llm.chat(messages, max_tokens=8192)
        return response.content

    def _proofread(self, content: str) -> str:
        """自动校对"""
        if not self.auto_proofread:
            return content

        logger.info("开始自动校对")

        prompt = f"""请对以下科研文稿进行校对，修正以下问题：
1. 逻辑冲突或不一致之处
2. 冗余或重复表述
3. 专业术语使用不规范
4. 排版格式问题

原文：
{content[:6000]}

请输出修正后的完整文稿："""

        return self.llm.simple_chat(
            system_prompt="你是学术文稿校对专家，请确保文稿的学术规范性和逻辑一致性。",
            user_message=prompt
        )

    def _save_report(
        self,
        content: str,
        research_topic: str,
        output_format: str
    ) -> str:
        """保存报告文件"""
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = "".join(
            c for c in research_topic[:30] if c.isalnum() or c in "_ -"
        ).strip() or "report"

        if output_format == "markdown":
            filename = f"{safe_topic}_{timestamp}.md"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
        else:
            filename = f"{safe_topic}_{timestamp}.txt"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)

        logger.info(f"报告已保存 | path={filepath}")
        return filepath

    def execute(self, agent_input: AgentInput) -> AgentOutput:
        """
        执行文稿整编
        
        流程：
        1. 汇总前序模块输出
        2. 生成报告
        3. 自动校对
        4. 保存输出
        """
        research_topic = agent_input.data.get("research_topic", agent_input.task_description)
        literature_data = agent_input.data.get("literature_data", {})
        analysis_data = agent_input.data.get("analysis_data", {})
        reasoning_data = agent_input.data.get("reasoning_data", {})
        output_format = agent_input.data.get("output_format", "markdown")

        logger.info(f"文稿整编Agent开始执行 | topic={research_topic} | format={output_format}")

        # 步骤1: 构建报告上下文
        context = self._build_report_context(
            literature_data, analysis_data, reasoning_data, research_topic
        )

        # 步骤2: 生成报告
        report = self._generate_report(context, research_topic, output_format)

        # 步骤3: 自动校对
        if self.auto_proofread:
            report = self._proofread(report)

        # 步骤4: 保存
        filepath = self._save_report(report, research_topic, output_format)

        result = {
            "report_content": report,
            "report_path": filepath,
            "research_topic": research_topic,
            "output_format": output_format,
            "word_count": len(report),
        }

        logger.info(f"文稿整编Agent完成 | path={filepath} | words={len(report)}")

        return AgentOutput(
            success=True,
            result=result,
            message=f"科研报告已生成并保存至 {filepath}",
            artifacts=[filepath]
        )
