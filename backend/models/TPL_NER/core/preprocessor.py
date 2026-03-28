# -*- coding: utf-8 -*-
"""
TPL_NER模型预处理器
"""
import re
import unicodedata
from typing import List, Dict, Any, Optional, Union, Tuple

from ..data_models.models import NERInput, EntityExample, Entity


class TPL_NER_Preprocessor:
    """TPL_NER模型预处理器"""
    
    def __init__(self):
        """初始化预处理器"""
        pass
    
    def preprocess(self, input_data: NERInput) -> NERInput:
        """
        预处理输入数据
        
        Args:
            input_data: 原始输入数据
            
        Returns:
            预处理后的输入数据
        """
        # 复制输入数据，避免修改原始数据
        processed_input = NERInput(
            sentence=input_data.sentence,
            entity_types=input_data.entity_types,
            examples=input_data.examples,
            language=input_data.language,
            mode=input_data.mode,
            model_config=input_data.model_config,
            prompt_template=input_data.prompt_template,
            max_retries=input_data.max_retries,
            timeout=input_data.timeout
        )
        
        return processed_input
    
    def _preprocess_sentence(self, sentence: str) -> str:
        """
        预处理句子
        
        Args:
            sentence: 原始句子
            
        Returns:
            预处理后的句子
        """
        if not sentence:
            return ""
        
        # 标准化Unicode字符
        sentence = unicodedata.normalize('NFKC', sentence)
        
        # 去除多余的空白字符
        sentence = re.sub(r'\s+', ' ', sentence)
        
        # 去除首尾空白
        sentence = sentence.strip()
        
        return sentence
    
    def _preprocess_entity_types(self, entity_types: List[str]) -> List[str]:
        """
        预处理实体类型
        
        Args:
            entity_types: 原始实体类型列表
            
        Returns:
            预处理后的实体类型列表
        """
        if not entity_types:
            return []
        
        # 去重并标准化
        processed_types = []
        seen = set()
        
        for entity_type in entity_types:
            # 标准化实体类型
            normalized_type = self._normalize_entity_type(entity_type)
            
            # 去重
            if normalized_type not in seen:
                processed_types.append(normalized_type)
                seen.add(normalized_type)
        
        return processed_types
    
    def _normalize_entity_type(self, entity_type: str) -> str:
        """
        标准化实体类型
        
        Args:
            entity_type: 原始实体类型
            
        Returns:
            标准化后的实体类型
        """
        if not entity_type:
            return ""
        
        # 转换为大写
        entity_type = entity_type.upper()
        
        # 去除特殊字符
        entity_type = re.sub(r'[^\w]', '', entity_type)
        
        return entity_type
    
    def _preprocess_examples(self, examples: List[EntityExample]) -> List[EntityExample]:
        """
        预处理示例
        
        Args:
            examples: 原始示例列表
            
        Returns:
            预处理后的示例列表
        """
        if not examples:
            return []
        
        processed_examples = []
        
        for example in examples:
            # 预处理示例文本
            processed_text = self._preprocess_sentence(example.text)
            
            # 预处理实体
            processed_entities = []
            for entity in example.entities:
                processed_entity = self._preprocess_entity(entity, processed_text)
                if processed_entity:
                    processed_entities.append(processed_entity)
            
            # 创建预处理后的示例
            processed_example = EntityExample(
                text=processed_text,
                entities=processed_entities,
                description=example.description
            )
            
            processed_examples.append(processed_example)
        
        return processed_examples
    
    def _preprocess_entity(self, entity: Entity, sentence: str) -> Optional[Entity]:
        """
        预处理实体
        
        Args:
            entity: 原始实体
            sentence: 句子
            
        Returns:
            预处理后的实体，如果无效则返回None
        """
        if not entity.text:
            return None
        
        # 标准化实体文本
        processed_text = self._preprocess_sentence(entity.text)
        
        # 如果实体文本不在句子中，尝试重新定位
        if processed_text not in sentence:
            # 尝试查找最接近的匹配
            start, end = self._find_entity_position(processed_text, sentence)
            if start is None:
                # 无法定位实体，跳过
                return None
        else:
            # 直接定位实体
            start = sentence.find(processed_text)
            end = start + len(processed_text)
        
        # 标准化实体类型
        processed_type = self._normalize_entity_type(entity.type)
        
        return Entity(
            text=processed_text,
            type=processed_type,
            start=start,
            end=end,
            confidence=entity.confidence
        )
    
    def _find_entity_position(self, entity_text: str, sentence: str) -> Tuple[Optional[int], Optional[int]]:
        """
        在句子中查找实体位置
        
        Args:
            entity_text: 实体文本
            sentence: 句子
            
        Returns:
            (开始位置, 结束位置)，如果找不到则返回(None, None)
        """
        # 直接匹配
        if entity_text in sentence:
            start = sentence.find(entity_text)
            return start, start + len(entity_text)
        
        # 尝试忽略大小写匹配
        if entity_text.lower() in sentence.lower():
            lower_sentence = sentence.lower()
            lower_entity = entity_text.lower()
            start = lower_sentence.find(lower_entity)
            return start, start + len(lower_entity)
        
        # 尝试去除标点符号后匹配
        clean_entity = re.sub(r'[^\w]', '', entity_text)
        clean_sentence = re.sub(r'[^\w]', '', sentence)
        
        if clean_entity in clean_sentence:
            # 在原始句子中找到对应位置
            words = sentence.split()
            entity_words = entity_text.split()
            
            # 查找实体词在句子中的位置
            for i in range(len(words) - len(entity_words) + 1):
                match = True
                for j, entity_word in enumerate(entity_words):
                    # 清理单词进行比较
                    clean_word = re.sub(r'[^\w]', '', words[i + j]).lower()
                    clean_entity_word = re.sub(r'[^\w]', '', entity_word).lower()
                    
                    if clean_word != clean_entity_word:
                        match = False
                        break
                
                if match:
                    # 找到匹配，计算位置
                    start_pos = sentence.find(words[i])
                    end_pos = sentence.find(words[i + len(entity_words) - 1]) + len(words[i + len(entity_words) - 1])
                    return start_pos, end_pos
        
        # 无法找到位置
        return None, None
    
    def validate_input(self, input_data: NERInput) -> bool:
        """
        验证输入数据
        
        Args:
            input_data: 输入数据
            
        Returns:
            是否有效
        """
        # 检查句子是否为空
        if not input_data.sentence or not input_data.sentence.strip():
            return False
        
        # 检查实体类型是否为空
        if not input_data.entity_types:
            return False
        
        # 检查示例是否有效
        for example in input_data.examples:
            if not example.text or not example.text.strip():
                continue
            
            for entity in example.entities:
                if not entity.text or not entity.type:
                    return False
                
                # 检查实体是否在示例文本中
                if entity.text not in example.text:
                    return False
        
        return True
    
    def filter_examples_by_entity_types(self, input_data: NERInput) -> NERInput:
        """
        根据实体类型过滤示例
        
        Args:
            input_data: 输入数据
            
        Returns:
            过滤后的输入数据
        """
        if not input_data.examples:
            return input_data
        
        # 获取目标实体类型
        target_types = set(input_data.entity_types)
        
        # 过滤示例
        filtered_examples = []
        for example in input_data.examples:
            # 过滤示例中的实体
            filtered_entities = [
                entity for entity in example.entities
                if entity.type in target_types
            ]
            
            # 如果过滤后仍有实体，则保留该示例
            if filtered_entities:
                filtered_example = EntityExample(
                    text=example.text,
                    entities=filtered_entities,
                    description=example.description
                )
                filtered_examples.append(filtered_example)
        
        # 创建过滤后的输入数据
        filtered_input = NERInput(
            sentence=input_data.sentence,
            entity_types=input_data.entity_types,
            examples=filtered_examples,
            language=input_data.language,
            mode=input_data.mode,
            model_config=input_data.model_config,
            prompt_template=input_data.prompt_template,
            max_retries=input_data.max_retries,
            timeout=input_data.timeout
        )
        
        return filtered_input
    
    def limit_examples(self, input_data: NERInput, max_examples: int = 5) -> NERInput:
        """
        限制示例数量
        
        Args:
            input_data: 输入数据
            max_examples: 最大示例数量
            
        Returns:
            限制后的输入数据
        """
        if not input_data.examples or len(input_data.examples) <= max_examples:
            return input_data
        
        # 创建限制后的输入数据
        limited_input = NERInput(
            sentence=input_data.sentence,
            entity_types=input_data.entity_types,
            examples=input_data.examples[:max_examples],
            language=input_data.language,
            mode=input_data.mode,
            model_config=input_data.model_config,
            prompt_template=input_data.prompt_template,
            max_retries=input_data.max_retries,
            timeout=input_data.timeout
        )
        
        return limited_input