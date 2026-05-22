"""
数据解析运算Agent的Prompt模板
"""


class DataPrompts:
    """数据解析Prompt模板"""

    @staticmethod
    def get_system_prompt() -> str:
        return """你是一个专业的科研数据分析专家，擅长解读实验数据、统计分析结果。
你的任务是基于数据统计结果，给出专业、准确、有洞察力的数据解读。
请区分"相关性"和"因果性"，不夸大结论，标注不确定性。"""

    @staticmethod
    def build_interpretation_prompt(data_summary: str, research_topic: str) -> str:
        """构建数据解读Prompt"""
        return f"""请基于以下数据分析结果，给出专业解读。

## 研究主题：{research_topic}

## 数据分析结果：
{data_summary}

请输出：
1. 数据整体特征描述
2. 关键发现与规律
3. 数据对研究主题的支持程度
4. 需要进一步验证的问题
5. 数据质量评估

请保持学术严谨性，区分已证实的结论和推测性判断。"""
