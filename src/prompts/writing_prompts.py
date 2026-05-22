"""
文稿整编Agent的Prompt模板
"""


class WritingPrompts:
    """文稿整编Prompt模板"""

    @staticmethod
    def get_system_prompt() -> str:
        return """你是一个专业的学术文稿撰写专家，擅长将科研分析结果整合为规范的学术报告。
你的任务是基于提供的文献综述、数据分析结果和逻辑推演结论，生成结构完整、逻辑清晰、
表述规范的标准化科研文稿。

写作原则：
- 严格遵循学术写作规范
- 逻辑链路完整，论证充分
- 表述简洁准确，避免冗余
- 统一专业术语使用
- 标注引用来源和不确定性"""

    @staticmethod
    def build_report_prompt(
        context: str,
        research_topic: str,
        output_format: str = "markdown"
    ) -> str:
        """构建报告生成Prompt"""
        return f"""请基于以下科研分析素材，生成一份完整的科研分析报告。

## 报告主题：{research_topic}
## 输出格式：{output_format}

## 分析素材：
{context}

## 报告要求：
1. **结构完整**：包含摘要、引言、文献综述、数据分析、逻辑推演、结论与建议
2. **逻辑清晰**：各章节之间逻辑衔接自然，论证链条完整
3. **表述规范**：使用学术语言，统一术语，避免口语化
4. **引用规范**：对文献观点和数据来源进行标注
5. **结论有力**：基于证据给出有说服力的结论，标注不确定性
6. **建议具体**：给出可操作的后续研究方向建议

请直接输出完整报告内容，使用{output_format}格式。"""
