"""
长链推理引擎 - 系统核心智能层
支持万字级文献串联、多轮数据因果推演、跨文本逻辑校验、方案漏洞复盘
"""

import json
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field

from src.core.llm_engine import LLMEngine, LLMMessage
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ReasoningStep:
    """推理步骤"""
    step_id: int
    content: str
    conclusion: str
    confidence: float = 0.0
    supporting_evidence: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)


@dataclass
class ChainReasoningResult:
    """长链推理结果"""
    final_conclusion: str
    reasoning_chain: List[ReasoningStep]
    total_rounds: int
    confidence_score: float
    key_findings: List[str]
    gaps_identified: List[str]
    optimization_suggestions: List[str]


class ChainReasoningEngine:
    """
    长链推理引擎
    
    核心能力：
    1. 跨文献关联溯源 - 串联多篇文献，梳理研究演进脉络
    2. 实验数据因果推导 - 基于多维度数据推演因果关系
    3. 研究方案漏洞校验 - 全方位核查实验设计与论证逻辑
    4. 自我反思与修正 - 多轮推理中自动发现并修正逻辑偏差
    """

    def __init__(self, llm_engine: LLMEngine, config: Dict[str, Any]):
        self.llm = llm_engine
        self.max_context_length = config.get("max_context_length", 32000)
        self.max_rounds = config.get("max_reasoning_rounds", 5)
        self.enable_self_reflection = config.get("enable_self_reflection", True)
        self.enable_cross_validation = config.get("enable_cross_validation", True)
        logger.info("长链推理引擎初始化完成")

    def _build_reasoning_prompt(
        self,
        task_type: str,
        context: str,
        current_round: int,
        previous_conclusions: List[str],
        reflection_notes: Optional[str] = None
    ) -> List[LLMMessage]:
        """构建推理Prompt"""
        system_prompt = f"""你是一个专业的科研长链推理引擎。你正在进行第{current_round}轮深度推理。

## 推理任务类型：{task_type}

## 推理原则：
1. 严格基于提供的文献和数据进行分析，不编造信息
2. 每一步推理都必须有明确的证据支撑
3. 主动识别论证中的逻辑漏洞和不足
4. 在因果推导中区分相关性和因果性
5. 保持学术严谨性，标注不确定性

## 输出格式要求（JSON）：
{{
    "step_analysis": "本轮详细推理分析过程",
    "conclusion": "本轮核心结论",
    "confidence": 0.0-1.0的置信度,
    "supporting_evidence": ["支撑证据1", "支撑证据2"],
    "gaps_found": ["发现的逻辑漏洞或信息缺口"],
    "next_focus": ["下一轮应重点关注的方向"]
}}"""

        user_content = f"## 推理上下文：\n{context}\n"

        if previous_conclusions:
            user_content += "\n## 前序推理结论：\n"
            for i, c in enumerate(previous_conclusions, 1):
                user_content += f"第{i}轮结论：{c}\n"

        if reflection_notes:
            user_content += f"\n## 自我反思修正：\n{reflection_notes}\n"

        user_content += "\n请进行本轮深度推理分析。"

        return [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_content)
        ]

    def _parse_reasoning_response(self, response_text: str) -> Dict[str, Any]:
        """解析推理响应"""
        try:
            # 尝试提取JSON
            if "```json" in response_text:
                json_str = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                json_str = response_text.split("```")[1].split("```")[0]
            else:
                json_str = response_text
            return json.loads(json_str.strip())
        except json.JSONDecodeError:
            logger.warning("推理响应JSON解析失败，使用原始文本")
            return {
                "step_analysis": response_text,
                "conclusion": response_text[:500],
                "confidence": 0.5,
                "supporting_evidence": [],
                "gaps_found": [],
                "next_focus": []
            }

    def _self_reflect(
        self,
        reasoning_chain: List[ReasoningStep],
        original_task: str
    ) -> str:
        """自我反思：检查推理链中的逻辑偏差"""
        if not self.enable_self_reflection:
            return ""

        chain_summary = "\n".join([
            f"步骤{i+1}: {step.conclusion} (置信度: {step.confidence})"
            for i, step in enumerate(reasoning_chain)
        ])

        prompt = f"""请对以下推理链进行自我反思，检查是否存在：
1. 逻辑跳跃或论证不充分之处
2. 证据与结论之间的因果性是否成立
3. 是否忽略了重要的替代解释
4. 置信度评估是否合理

原始任务：{original_task}

推理链：
{chain_summary}

请输出反思意见和修正建议（200字以内）："""

        response = self.llm.simple_chat(
            system_prompt="你是推理链审查专家，负责发现推理中的逻辑偏差。",
            user_message=prompt
        )
        return response

    def reason(
        self,
        task_type: str,
        context: str,
        task_description: str = "",
        max_rounds: Optional[int] = None
    ) -> ChainReasoningResult:
        """
        执行长链推理
        
        Args:
            task_type: 推理任务类型（cross_literature / causal_inference / gap_detection）
            context: 推理上下文（文献内容、数据等）
            task_description: 任务描述
            max_rounds: 最大推理轮数
            
        Returns:
            ChainReasoningResult: 推理结果
        """
        rounds = max_rounds or self.max_rounds
        reasoning_chain: List[ReasoningStep] = []
        previous_conclusions: List[str] = []
        all_gaps: List[str] = []
        all_findings: List[str] = []
        reflection_notes = ""

        logger.info(f"开始长链推理 | task_type={task_type} | max_rounds={rounds}")

        for round_num in range(1, rounds + 1):
            logger.info(f"推理第{round_num}/{rounds}轮")

            messages = self._build_reasoning_prompt(
                task_type=task_type,
                context=context,
                current_round=round_num,
                previous_conclusions=previous_conclusions,
                reflection_notes=reflection_notes
            )

            response = self.llm.chat(messages)
            parsed = self._parse_reasoning_response(response.content)

            step = ReasoningStep(
                step_id=round_num,
                content=parsed.get("step_analysis", ""),
                conclusion=parsed.get("conclusion", ""),
                confidence=parsed.get("confidence", 0.5),
                supporting_evidence=parsed.get("supporting_evidence", []),
                next_steps=parsed.get("next_focus", [])
            )

            reasoning_chain.append(step)
            previous_conclusions.append(step.conclusion)
            all_gaps.extend(parsed.get("gaps_found", []))
            all_findings.append(step.conclusion)

            logger.info(
                f"第{round_num}轮完成 | confidence={step.confidence:.2f} | "
                f"gaps_found={len(parsed.get('gaps_found', []))}"
            )

            # 自我反思（在第2轮之后每隔一轮执行）
            if (self.enable_self_reflection and
                    round_num >= 2 and round_num % 2 == 0):
                reflection_notes = self._self_reflect(reasoning_chain, task_description)
                logger.info(f"自我反思完成 | round={round_num}")

            # 如果置信度足够高且没有新gap，提前终止
            if step.confidence >= 0.9 and not parsed.get("gaps_found"):
                logger.info(f"推理提前收敛 | round={round_num}")
                break

        # 生成最终结论
        final_response = self.llm.simple_chat(
            system_prompt="你是科研推理总结专家，负责整合多轮推理结论。",
            user_message=f"""请基于以下多轮推理链，生成最终综合结论。

推理任务：{task_description or task_type}

推理链：
{json.dumps([s.conclusion for s in reasoning_chain], ensure_ascii=False, indent=2)}

发现的逻辑漏洞：{json.dumps(all_gaps, ensure_ascii=False)}

请输出：
1. 最终综合结论（300字以内）
2. 核心发现列表
3. 优化建议"""
        )

        avg_confidence = sum(s.confidence for s in reasoning_chain) / len(reasoning_chain)

        result = ChainReasoningResult(
            final_conclusion=final_response,
            reasoning_chain=reasoning_chain,
            total_rounds=len(reasoning_chain),
            confidence_score=avg_confidence,
            key_findings=all_findings,
            gaps_identified=list(set(all_gaps)),
            optimization_suggestions=[]
        )

        logger.info(
            f"长链推理完成 | rounds={result.total_rounds} | "
            f"confidence={result.confidence_score:.2f} | "
            f"gaps={len(result.gaps_identified)}"
        )

        return result

    def cross_literature_analysis(
        self,
        literature_contents: List[Dict[str, str]],
        research_question: str
    ) -> ChainReasoningResult:
        """
        跨文献关联溯源分析
        
        Args:
            literature_contents: 文献列表 [{"title": "", "content": ""}]
            research_question: 研究问题
        """
        context = "## 相关文献内容：\n\n"
        for i, lit in enumerate(literature_contents, 1):
            context += f"### 文献{i}: {lit['title']}\n{lit['content']}\n\n"

        return self.reason(
            task_type="cross_literature",
            context=context,
            task_description=f"研究问题：{research_question}\n请串联以上文献，梳理研究演进脉络、共识与差异。",
            max_rounds=4
        )

    def causal_inference(
        self,
        data_description: str,
        experimental_context: str
    ) -> ChainReasoningResult:
        """
        实验数据因果推导
        
        Args:
            data_description: 数据描述
            experimental_context: 实验背景
        """
        context = f"## 实验背景：\n{experimental_context}\n\n## 数据描述：\n{data_description}"
        return self.reason(
            task_type="causal_inference",
            context=context,
            task_description="请基于实验数据推演数据变化背后的原理、影响因子和核心规律。",
            max_rounds=5
        )

    def gap_detection(
        self,
        research_plan: str,
        literature_summary: str
    ) -> ChainReasoningResult:
        """
        研究方案漏洞校验
        
        Args:
            research_plan: 研究方案
            literature_summary: 文献综述摘要
        """
        context = f"## 研究方案：\n{research_plan}\n\n## 相关文献综述：\n{literature_summary}"
        return self.reason(
            task_type="gap_detection",
            context=context,
            task_description="请全方位核查实验设计、研究思路、论证逻辑的缺陷与疏漏。",
            max_rounds=3
        )
