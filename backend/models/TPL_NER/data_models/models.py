# -*- coding: utf-8 -*-
"""
TPL_NER模型的数据模型定义
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union


@dataclass
class Entity:
    """实体信息"""
    text: str                    # 实体文本
    type: str                    # 实体类型
    start: int                   # 开始位置
    end: int                     # 结束位置
    confidence: Optional[float] = None  # 置信度


@dataclass
class EntityExample:
    """实体样例"""
    text: str                    # 示例文本
    entities: List[Entity]       # 实体列表
    description: Optional[str] = None  # 描述信息


@dataclass
class NERInput:
    """统一的NER输入格式"""
    sentence: str                # 待处理的句子
    entity_types: List[str]      # 候选实体类型列表
    examples: List[EntityExample]  # 实体样例列表
    language: str = "english"    # 语言，默认英语
    mode: str = "sync"           # 模式：sync/async
    model_config: Optional[Dict[str, Any]] = field(default_factory=dict)  # 模型配置
    prompt_template: Optional[str] = None  # 提示词模板名称
    max_retries: int = 3         # 最大重试次数
    timeout: int = 30            # 超时时间（秒）


@dataclass
class NEROutput:
    """统一的NER输出格式"""
    entities: List[Entity]       # 识别出的实体列表
    confidence: Optional[float] = None  # 置信度
    processing_time: Optional[float] = None  # 处理时间
    model_info: Optional[Dict[str, Any]] = field(default_factory=dict)  # 模型信息
    raw_response: Optional[str] = None  # 原始响应
    error: Optional[str] = None  # 错误信息


@dataclass
class BatchNERInput:
    """批量NER输入格式"""
    inputs: List[NERInput]       # 输入列表
    batch_size: Optional[int] = None  # 批量大小，None表示不限制


@dataclass
class BatchNEROutput:
    """批量NER输出格式"""
    outputs: List[NEROutput]     # 输出列表
    total_processing_time: Optional[float] = None  # 总处理时间
    success_count: int = 0       # 成功处理数量
    error_count: int = 0         # 错误处理数量