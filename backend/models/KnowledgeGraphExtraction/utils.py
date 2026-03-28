"""
工具函数

提供知识图谱提取过程中使用的辅助函数。
"""

import re
import time
from typing import List, Dict, Any, Tuple, Optional
import nltk
from nltk.tokenize import sent_tokenize


def ensure_nltk_data():
    """确保NLTK数据已下载"""
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        try:
            nltk.download('punkt_tab')
        except:
            # 如果punkt_tab不可用，尝试下载旧版本的punkt
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt')


def split_document_into_sentences(document: str, 
                                  language: str = "english",
                                  min_length: int = 10,
                                  max_length: int = 512) -> List[str]:
    """
    将文档分割成句子
    
    Args:
        document: 输入文档
        language: 语言（english或chinese等）
        min_length: 最小句子长度
        max_length: 最大句子长度
        
    Returns:
        句子列表
    """
    ensure_nltk_data()
    
    # 使用NLTK进行句子分割
    sentences = sent_tokenize(document, language=language)
    
    # 过滤句子长度
    filtered_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if min_length <= len(sentence) <= max_length:
            filtered_sentences.append(sentence)
    
    return filtered_sentences


def generate_entity_pairs(entities: List[Dict[str, Any]], max_distance: int = 50) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    生成所有可能的实体对，并进行智能过滤
    
    Args:
        entities: 实体列表，每个实体包含text和type等字段
        max_distance: 实体间最大距离，超过此距离的实体对将被过滤
        
    Returns:
        智能过滤后的实体对列表
    """
    entity_pairs = []
    
    # 1. 按起始位置排序实体
    sorted_entities = sorted(entities, key=lambda x: x.get("start", 0))
    
    # 2. 生成实体对并应用过滤规则
    for i in range(len(sorted_entities)):
        for j in range(i + 1, len(sorted_entities)):
            entity1 = sorted_entities[i]
            entity2 = sorted_entities[j]
            
            # 3. 应用实体距离过滤
            # 获取实体的结束位置
            end1 = entity1.get("end", 0)
            start2 = entity2.get("start", 0)
            
            # 计算实体间距离（第二个实体的起始位置减去第一个实体的结束位置）
            distance = start2 - end1
            
            # 仅保留距离小于等于max_distance的实体对
            if distance <= max_distance:
                entity_pairs.append((entity1, entity2))
    
    # 4. 如果实体对数量过多，保留前20个（基于距离排序）
    if len(entity_pairs) > 20:
        # 计算每对实体的距离
        entity_pairs_with_distance = []
        for entity1, entity2 in entity_pairs:
            end1 = entity1.get("end", 0)
            start2 = entity2.get("start", 0)
            distance = start2 - end1
            entity_pairs_with_distance.append((distance, (entity1, entity2)))
        
        # 按距离排序，保留前20个
        entity_pairs_with_distance.sort(key=lambda x: x[0])
        entity_pairs = [pair for distance, pair in entity_pairs_with_distance[:20]]
    
    return entity_pairs


def filter_triples_by_confidence(triples: List[Dict[str, Any]], 
                                threshold: float) -> List[Dict[str, Any]]:
    """
    根据置信度过滤三元组
    
    Args:
        triples: 三元组列表
        threshold: 置信度阈值
        
    Returns:
        过滤后的三元组列表
    """
    return [triple for triple in triples if triple.get("confidence", 0) >= threshold]


def merge_overlapping_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    合并重叠的实体
    
    Args:
        entities: 实体列表，每个实体应包含text、start、end等字段
        
    Returns:
        合并后的实体列表
    """
    if not entities:
        return []
    
    # 按起始位置排序
    sorted_entities = sorted(entities, key=lambda x: x.get("start", 0))
    
    merged = []
    current = sorted_entities[0].copy()
    
    for entity in sorted_entities[1:]:
        # 检查是否重叠
        if entity.get("start", 0) <= current.get("end", 0):
            # 合并实体（保留较长的实体）
            if entity.get("end", 0) > current.get("end", 0):
                current = entity.copy()
        else:
            merged.append(current)
            current = entity.copy()
    
    merged.append(current)
    return merged


def clean_text(text: str) -> str:
    """
    清理文本，移除多余的空白字符
    
    Args:
        text: 输入文本
        
    Returns:
        清理后的文本
    """
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    # 移除首尾空白
    text = text.strip()
    return text


def measure_time(func):
    """
    装饰器：测量函数执行时间
    
    Args:
        func: 要测量的函数
        
    Returns:
        包装后的函数
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # 如果结果是一个元组且最后一个元素不是时间，添加时间
        if isinstance(result, tuple) and not isinstance(result[-1], float):
            return result + (execution_time,)
        else:
            return (result, execution_time)
    
    return wrapper