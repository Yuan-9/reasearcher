"""
数据模型定义

定义了知识图谱提取过程中使用的数据结构。
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class Triple:
    """
    表示一个知识图谱三元组
    
    Attributes:
        entity1: 第一个实体
        relation: 实体间的关系
        entity2: 第二个实体
        confidence: 置信度分数 (0-1)
        sentence: 原始句子（可选）
        entity1_pos: 实体1在句子中的位置（可选）
        entity2_pos: 实体2在句子中的位置（可选）
    """
    entity1: str
    relation: str
    entity2: str
    confidence: float
    sentence: Optional[str] = None
    entity1_pos: Optional[tuple] = None
    entity2_pos: Optional[tuple] = None


@dataclass
class KGInput:
    """
    知识图谱提取的输入数据
    
    Attributes:
        document: 输入文档文本
        entity_types: 实体类型列表
        entity_examples: 实体样例，格式为TPL-NER所需的格式
        relation_types: 关系类型列表
        relation_examples: 关系样例，格式为LLM-Proto所需的格式
        entity_descriptions: 实体类型描述（可选）
        relation_descriptions: 关系类型描述（可选）
        confidence_threshold: 置信度阈值（可选）
        max_sentence_length: 最大句子长度（可选）
    """
    document: str
    entity_types: List[str]
    entity_examples: List[Dict[str, Any]]
    relation_types: List[str]
    relation_examples: Dict[str, List[Dict[str, Any]]]
    entity_descriptions: Optional[Dict[str, str]] = None
    relation_descriptions: Optional[Dict[str, str]] = None
    confidence_threshold: float = 0.5
    max_sentence_length: int = 512


@dataclass
class KGOutput:
    """
    知识图谱提取的输出数据
    
    Attributes:
        triples: 提取的三元组列表
        entities: 识别出的实体列表
        sentences: 处理的句子列表
        processing_time: 处理时间（秒）
    """
    triples: List[Triple]
    entities: List[Dict[str, Any]]
    sentences: List[str]
    processing_time: float