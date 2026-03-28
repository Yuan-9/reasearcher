"""
KnowledgeGraphExtraction模块

该模块提供了一个统一的接口，用于从文档中提取知识图谱。
它整合了TPL-NER模型（用于实体识别）和LLM-Proto模型（用于关系抽取），
实现了从原始文本到结构化知识图谱的端到端处理。
"""

from .kg_extractor import KnowledgeGraphExtractor
from .data_models import Triple, KGInput, KGOutput
from .config import KGExtractorConfig

__all__ = [
    "KnowledgeGraphExtractor",
    "Triple",
    "KGInput",
    "KGOutput",
    "KGExtractorConfig"
]