"""
文献检索Agent - 数据采集层
负责文献批量采集、过滤、萃取，为下游模块提供标准化文献数据源
"""

import json
import os
from typing import Dict, Any, List, Optional

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
from src.core.llm_engine import LLMEngine, LLMMessage
from src.prompts.literature_prompts import LiteraturePrompts
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LiteratureAgent(BaseAgent):
    """
    文献检索Agent
    
    核心功能：
    - 批量检索中英文学术文献
    - 自动去重与质量过滤
    - 智能萃取文献核心信息
    - 输出结构化文献素材库
    """

    def __init__(self, llm_engine: LLMEngine, config: Optional[Dict[str, Any]] = None):
        super().__init__("literature_agent", llm_engine, config)
        self.max_results = self.config.get("max_results", 50)
        self.quality_threshold = self.config.get("quality_threshold", 0.6)
        self.prompts = LiteraturePrompts()

    def validate_input(self, agent_input: AgentInput) -> bool:
        """校验输入"""
        if not agent_input.task_description:
            return False
        return True

    def get_name(self) -> str:
        return self.name

    def _search_literature(
        self,
        keywords: List[str],
        languages: Optional[List[str]] = None,
        time_range: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        检索文献（模拟实现，实际对接学术API）
        
        Args:
            keywords: 检索关键词
            languages: 语言过滤
            time_range: 时间范围
            
        Returns:
            文献列表
        """
        logger.info(f"开始文献检索 | keywords={keywords} | max_results={self.max_results}")

        # 实际项目中对接 arxiv, pubmed, semantic_scholar 等API
        # 此处为模拟实现，展示数据结构和流程
        results = []

        query = " ".join(keywords)
        logger.info(f"检索查询: {query}")

        # 模拟检索结果（实际项目中替换为真实API调用）
        # try:
        #     import arxiv
        #     search = arxiv.Search(query=query, max_results=self.max_results)
        #     for paper in search.results():
        #         results.append({
        #             "title": paper.title,
        #             "authors": [a.name for a in paper.authors],
        #             "abstract": paper.summary,
        #             "url": paper.entry_id,
        #             "published": str(paper.published),
        #         })
        # except Exception as e:
        #     logger.error(f"文献检索失败: {e}")

        logger.info(f"文献检索完成 | results={len(results)}")
        return results

    def _deduplicate(self, papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """文献去重"""
        seen_titles = set()
        unique = []
        for paper in papers:
            title_key = paper.get("title", "").lower().strip()
            if title_key and title_key not in seen_titles:
                seen_titles.add(title_key)
                unique.append(paper)
        logger.info(f"去重完成 | before={len(papers)} | after={len(unique)}")
        return unique

    def _extract_core_info(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """
        智能萃取单篇文献核心信息
        
        使用LLM提取：研究方法、实验数据、核心结论、创新点、局限性
        """
        prompt = self.prompts.build_extraction_prompt(paper)

        messages = [
            LLMMessage(role="system", content=self.prompts.get_system_prompt()),
            LLMMessage(role="user", content=prompt)
        ]

        response = self.llm.chat(messages)

        try:
            extracted = json.loads(response.content)
            return {
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "published": paper.get("published", ""),
                "url": paper.get("url", ""),
                "research_method": extracted.get("research_method", ""),
                "key_data": extracted.get("key_data", []),
                "core_conclusion": extracted.get("core_conclusion", ""),
                "innovation": extracted.get("innovation", ""),
                "limitations": extracted.get("limitations", ""),
                "quality_score": extracted.get("quality_score", 0.5),
            }
        except json.JSONDecodeError:
            logger.warning(f"文献信息萃取JSON解析失败: {paper.get('title', '')}")
            return {
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "published": paper.get("published", ""),
                "url": paper.get("url", ""),
                "core_conclusion": response.content[:500],
                "quality_score": 0.5,
            }

    def execute(self, agent_input: AgentInput) -> AgentOutput:
        """
        执行文献检索与萃取
        
        流程：
        1. 根据关键词检索文献
        2. 自动去重
        3. 质量过滤
        4. LLM智能萃取核心信息
        5. 输出结构化文献库
        """
        research_topic = agent_input.data.get("research_topic", agent_input.task_description)
        keywords = agent_input.data.get("literature_keywords", [])

        # 如果没有提供关键词，从研究主题自动提取
        if not keywords:
            keywords = [research_topic]

        logger.info(f"文献检索Agent开始执行 | topic={research_topic}")

        # 步骤1: 检索文献
        papers = self._search_literature(keywords)

        # 步骤2: 去重
        papers = self._deduplicate(papers)

        # 步骤3: 萃取核心信息
        extracted_papers = []
        for i, paper in enumerate(papers):
            logger.info(f"萃取文献 {i+1}/{len(papers)} | {paper.get('title', '')[:50]}")
            extracted = self._extract_core_info(paper)
            extracted_papers.append(extracted)

        # 步骤4: 质量过滤
        filtered_papers = [
            p for p in extracted_papers
            if p.get("quality_score", 0) >= self.quality_threshold
        ]

        # 生成领域研究素材合集
        summary = self._generate_literature_summary(filtered_papers, research_topic)

        result = {
            "literature_data": filtered_papers,
            "literature_summary": summary,
            "total_found": len(papers),
            "total_after_filter": len(filtered_papers),
            "research_topic": research_topic,
        }

        logger.info(
            f"文献检索Agent完成 | found={len(papers)} | "
            f"filtered={len(filtered_papers)}"
        )

        return AgentOutput(
            success=True,
            result=result,
            message=f"检索到{len(papers)}篇文献，过滤后保留{len(filtered_papers)}篇",
            artifacts=[]
        )

    def _generate_literature_summary(
        self,
        papers: List[Dict[str, Any]],
        topic: str
    ) -> str:
        """生成文献综述摘要"""
        if not papers:
            return f"未找到与'{topic}'相关的文献。"

        papers_text = "\n\n".join([
            f"文献{i+1}: {p.get('title', '')}\n"
            f"方法: {p.get('research_method', 'N/A')}\n"
            f"结论: {p.get('core_conclusion', 'N/A')}\n"
            f"创新点: {p.get('innovation', 'N/A')}"
            for i, p in enumerate(papers[:10])  # 限制数量避免超长上下文
        ])

        prompt = f"""请基于以下文献信息，生成一段关于"{topic}"的简要文献综述（300字以内）：

{papers_text}"""

        return self.llm.simple_chat(
            system_prompt="你是学术文献综述专家，请生成简洁准确的文献综述。",
            user_message=prompt
        )
