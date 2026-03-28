"""
配置管理

定义了知识图谱提取器的默认配置参数。
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class KGExtractorConfig:
    """
    知识图谱提取器的配置类
    
    Attributes:
        ner_model_path: TPL-NER模型路径
        relation_model_path: LLM-Proto模型路径
        default_confidence_threshold: 默认置信度阈值
        max_sentence_length: 最大句子长度
        batch_size: 批处理大小
        device: 使用的设备（cpu或cuda）
        max_entity_pairs: 每个句子处理的最大实体对数
        enable_async: 是否启用异步处理
        sentence_splitter: 句子分割器配置
    """
    ner_model_path: str = "models/TPL_NER"
    relation_model_path: str = "models/LLM_Proto"
    default_confidence_threshold: float = 0.5
    max_sentence_length: int = 512
    batch_size: int = 8
    device: str = "cpu"
    max_entity_pairs: int = 50
    enable_async: bool = True
    
    # 句子分割器配置
    sentence_splitter: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.sentence_splitter is None:
            self.sentence_splitter = {
                "language": "zh",  # 默认中文
                "min_length": 10,  # 最小句子长度
                "max_length": 512,  # 最大句子长度
                "use_punctuation": True  # 使用标点符号分割
            }
        
        # 验证置信度阈值在0-1之间
        if not 0 <= self.default_confidence_threshold <= 1:
            raise ValueError(f"置信度阈值必须在0-1之间，当前值: {self.default_confidence_threshold}")
        
        # 验证最大句子长度大于0
        if self.max_sentence_length <= 0:
            raise ValueError(f"最大句子长度必须大于0，当前值: {self.max_sentence_length}")
        
        # 验证批处理大小大于0
        if self.batch_size <= 0:
            raise ValueError(f"批处理大小必须大于0，当前值: {self.batch_size}")
        
        # 验证设备类型
        if self.device not in ["cpu", "cuda", "mps"]:
            raise ValueError(f"设备类型必须是'cpu'、'cuda'或'mps'，当前值: {self.device}")
        
        # 验证最大实体对数大于0
        if self.max_entity_pairs <= 0:
            raise ValueError(f"最大实体对数必须大于0，当前值: {self.max_entity_pairs}")


# 默认配置实例
default_config = KGExtractorConfig()