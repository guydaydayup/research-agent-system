"""
文献检索Agent的Prompt模板
"""

from typing import Dict


class LiteraturePrompts:
    """文献检索Prompt模板"""

    @staticmethod
    def get_system_prompt() -> str:
        return """你是一个专业的科研文献分析专家，擅长从学术论文中提取核心信息。
你的任务是精准萃取文献的关键要素，包括研究方法、实验数据、核心结论、创新点和局限性。
请始终保持学术严谨性，不编造信息，对不确定的内容标注"未明确提及"。"""

    @staticmethod
    def build_extraction_prompt(paper: Dict) -> str:
        """构建文献信息萃取Prompt"""
        title = paper.get("title", "未知标题")
        abstract = paper.get("abstract", paper.get("content", "无摘要"))
        authors = paper.get("authors", [])

        return f"""请从以下文献中提取核心信息，以JSON格式输出：

## 文献标题：{title}
## 作者：{', '.join(authors) if isinstance(authors, list) else authors}
## 摘要/内容：
{abstract}

请输出以下JSON格式：
{{
    "research_method": "研究方法（一句话概括）",
    "key_data": ["关键数据点1", "关键数据点2"],
    "core_conclusion": "核心结论（100字以内）",
    "innovation": "创新点（50字以内）",
    "limitations": "局限性（50字以内）",
    "quality_score": 0.0-1.0的文献质量评分,
    "relevance_keywords": ["相关关键词1", "相关关键词2"]
}}"""
