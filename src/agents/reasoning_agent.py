"""
逻辑推演Agent - 系统核心智能层（长链推理载体）
依托长链推理弥补单人科研思维短板，实现全链路逻辑闭环校验
"""

import json
from typing import Dict, Any, List, Optional

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
from src.core.llm_engine import LLMEngine
from src.core.chain_engine import ChainReasoningEngine
from src.prompts.reasoning_prompts import ReasoningPrompts
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ReasoningAgent(BaseAgent):
    """
    逻辑推演Agent
    
    核心长链推理能力：
    1. 跨文献关联溯源 - 串联多篇文献，梳理研究演进脉络
    2. 实验数据因果推导 - 基于多维度数据推演因果关系
    3. 研究方案漏洞校验 - 全方位核查实验设计与论证逻辑
    """

    def __init__(
        self,
        llm_engine: LLMEngine,
        chain_engine: ChainReasoningEngine,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__("reasoning_agent", llm_engine, config)
        self.chain_engine = chain_engine
        self.reasoning_depth = self.config.get("reasoning_depth", "deep")
        self.enable_causal_inference = self.config.get("enable_causal_inference", True)
        self.enable_gap_detection = self.config.get("enable_gap_detection", True)
        self.prompts = ReasoningPrompts()

    def validate_input(self, agent_input: AgentInput) -> bool:
        return True

    def get_name(self) -> str:
        return self.name

    def _cross_literature_reasoning(
        self,
        literature_data: List[Dict[str, Any]],
        research_topic: str
    ) -> Dict[str, Any]:
        """跨文献关联溯源"""
        logger.info(f"开始跨文献关联溯源 | papers={len(literature_data)}")

        literature_contents = [
            {"title": p.get("title", ""), "content": json.dumps(p, ensure_ascii=False)}
            for p in literature_data[:20]  # 限制数量
        ]

        result = self.chain_engine.cross_literature_analysis(
            literature_contents=literature_contents,
            research_question=research_topic
        )

        return {
            "final_conclusion": result.final_conclusion,
            "reasoning_rounds": result.total_rounds,
            "confidence": result.confidence_score,
            "key_findings": result.key_findings,
            "gaps": result.gaps_identified,
            "reasoning_chain": [
                {"step": s.step_id, "conclusion": s.conclusion, "confidence": s.confidence}
                for s in result.reasoning_chain
            ]
        }

    def _causal_data_reasoning(
        self,
        analysis_data: Dict[str, Any],
        research_topic: str
    ) -> Dict[str, Any]:
        """实验数据因果推导"""
        if not self.enable_causal_inference:
            return {"skipped": True, "reason": "因果推导未启用"}

        logger.info("开始实验数据因果推导")

        data_description = json.dumps(analysis_data, ensure_ascii=False, indent=2)[:5000]
        experimental_context = f"研究主题: {research_topic}"

        result = self.chain_engine.causal_inference(
            data_description=data_description,
            experimental_context=experimental_context
        )

        return {
            "final_conclusion": result.final_conclusion,
            "reasoning_rounds": result.total_rounds,
            "confidence": result.confidence_score,
            "key_findings": result.key_findings,
        }

    def _gap_detection_reasoning(
        self,
        literature_data: List[Dict[str, Any]],
        analysis_data: Dict[str, Any],
        research_topic: str
    ) -> Dict[str, Any]:
        """研究方案漏洞校验"""
        if not self.enable_gap_detection:
            return {"skipped": True, "reason": "漏洞校验未启用"}

        logger.info("开始研究方案漏洞校验")

        # 构建研究方案摘要
        research_plan = f"研究主题: {research_topic}\n\n"
        research_plan += "已收集的文献方法:\n"
        for p in literature_data[:10]:
            research_plan += f"- {p.get('title', '')}: {p.get('research_method', 'N/A')}\n"

        literature_summary = json.dumps(
            [p.get("core_conclusion", "") for p in literature_data[:10]],
            ensure_ascii=False
        )

        result = self.chain_engine.gap_detection(
            research_plan=research_plan,
            literature_summary=literature_summary
        )

        return {
            "final_conclusion": result.final_conclusion,
            "gaps_identified": result.gaps_identified,
            "optimization_suggestions": result.optimization_suggestions,
            "confidence": result.confidence_score,
        }

    def execute(self, agent_input: AgentInput) -> AgentOutput:
        """
        执行逻辑推演
        
        流程：
        1. 跨文献关联溯源
        2. 实验数据因果推导
        3. 研究方案漏洞校验
        4. 综合推理结论
        """
        research_topic = agent_input.data.get("research_topic", agent_input.task_description)
        literature_data = agent_input.data.get("literature_data", [])
        analysis_data = agent_input.data.get("analysis_data", {})

        logger.info(f"逻辑推演Agent开始执行 | topic={research_topic}")

        reasoning_results = {}

        # 步骤1: 跨文献关联溯源
        if literature_data:
            logger.info("执行跨文献关联溯源...")
            reasoning_results["cross_literature"] = self._cross_literature_reasoning(
                literature_data, research_topic
            )

        # 步骤2: 实验数据因果推导
        if analysis_data:
            logger.info("执行实验数据因果推导...")
            reasoning_results["causal_inference"] = self._causal_data_reasoning(
                analysis_data, research_topic
            )

        # 步骤3: 研究方案漏洞校验
        if literature_data:
            logger.info("执行研究方案漏洞校验...")
            reasoning_results["gap_detection"] = self._gap_detection_reasoning(
                literature_data, analysis_data, research_topic
            )

        # 步骤4: 综合推理结论
        comprehensive_conclusion = self._generate_comprehensive_conclusion(
            reasoning_results, research_topic
        )

        result = {
            "reasoning_data": reasoning_results,
            "comprehensive_conclusion": comprehensive_conclusion,
            "research_topic": research_topic,
            "total_reasoning_rounds": sum(
                r.get("reasoning_rounds", 0)
                for r in reasoning_results.values()
                if isinstance(r, dict) and not r.get("skipped")
            ),
        }

        logger.info(
            f"逻辑推演Agent完成 | "
            f"rounds={result['total_reasoning_rounds']} | "
            f"tasks={len(reasoning_results)}"
        )

        return AgentOutput(
            success=True,
            result=result,
            message=f"完成{len(reasoning_results)}项推理任务，共{result['total_reasoning_rounds']}轮推理",
            artifacts=[]
        )

    def _generate_comprehensive_conclusion(
        self,
        reasoning_results: Dict[str, Any],
        research_topic: str
    ) -> str:
        """生成综合推理结论"""
        results_text = json.dumps(reasoning_results, ensure_ascii=False, indent=2)[:4000]

        prompt = f"""请基于以下各项推理结果，生成关于"{research_topic}"的综合研判结论（500字以内）。

推理结果：
{results_text}

请包含：
1. 核心发现总结
2. 研究脉络梳理
3. 数据因果规律
4. 存在的漏洞与不足
5. 优化建议"""

        return self.llm.simple_chat(
            system_prompt="你是科研推理综合分析专家，擅长整合多维度推理结论。",
            user_message=prompt
        )
