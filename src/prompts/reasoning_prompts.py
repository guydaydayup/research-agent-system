"""
逻辑推演Agent的Prompt模板
"""


class ReasoningPrompts:
    """逻辑推演Prompt模板"""

    @staticmethod
    def get_system_prompt() -> str:
        return """你是一个专业的科研逻辑推理引擎，具备深度长链推理能力。
你的核心任务包括：
1. 跨文献关联溯源：串联多篇文献，梳理研究演进脉络
2. 实验数据因果推导：基于数据推演因果关系
3. 研究方案漏洞校验：发现论证中的逻辑缺陷

推理原则：
- 严格基于证据，不编造信息
- 区分相关性与因果性
- 主动识别逻辑漏洞
- 标注不确定性和局限性"""

    @staticmethod
    def build_cross_literature_prompt(literature_summary: str, question: str) -> str:
        """构建跨文献溯源Prompt"""
        return f"""请基于以下多篇文献内容，进行跨文献关联溯源分析。

## 研究问题：{question}

## 文献内容：
{literature_summary}

请分析：
1. 各文献之间的观点共识与分歧
2. 研究方法的演进路径
3. 技术发展的脉络梳理
4. 尚未解决的关键问题"""

    @staticmethod
    def build_causal_inference_prompt(data_desc: str, experiment_ctx: str) -> str:
        """构建因果推导Prompt"""
        return f"""请基于以下实验数据，进行因果推导分析。

## 实验背景：
{experiment_ctx}

## 数据描述：
{data_desc}

请分析：
1. 数据变化背后的可能原因
2. 关键影响因子识别
3. 数据间的因果关系（区分相关与因果）
4. 需要控制实验验证的假设"""

    @staticmethod
    def build_gap_detection_prompt(plan: str, lit_summary: str) -> str:
        """构建漏洞检测Prompt"""
        return f"""请对以下研究方案进行全方位漏洞校验。

## 研究方案：
{plan}

## 相关文献综述：
{lit_summary}

请检查：
1. 实验设计是否存在缺陷
2. 论证逻辑是否有疏漏
3. 是否忽略了重要的混淆变量
4. 结论的普适性是否有局限
5. 与已有文献是否存在矛盾"""
