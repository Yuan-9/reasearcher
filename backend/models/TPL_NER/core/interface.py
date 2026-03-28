# -*- coding: utf-8 -*-
"""
TPL_NER模型接口定义
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import time

from ..data_models.models import NERInput, NEROutput, BatchNERInput, BatchNEROutput


class TPL_NER_Interface(ABC):
    """TPL_NER模型接口定义"""
    
    @abstractmethod
    def predict(self, input_data: NERInput) -> NEROutput:
        """
        同步预测接口
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
        """
        pass
    
    @abstractmethod
    async def predict_async(self, input_data: NERInput) -> NEROutput:
        """
        异步预测接口
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
        """
        pass
    
    @abstractmethod
    def batch_predict(self, input_list: List[NERInput]) -> List[NEROutput]:
        """
        批量同步预测接口
        
        Args:
            input_list: NER输入数据列表
            
        Returns:
            NER输出结果列表
        """
        pass
    
    @abstractmethod
    async def batch_predict_async(self, input_list: List[NERInput]) -> List[NEROutput]:
        """
        批量异步预测接口
        
        Args:
            input_list: NER输入数据列表
            
        Returns:
            NER输出结果列表
        """
        pass
    
    @abstractmethod
    def set_model(self, model_type: str, model_config: Optional[Dict[str, Any]] = None):
        """
        设置模型类型和配置
        
        Args:
            model_type: 模型类型
            model_config: 模型配置
        """
        pass
    
    @staticmethod
    def create_input(sentence: str, entity_types: List[str], 
                   examples: List[Any], 
                   language: str = "english",
                   mode: str = "sync",
                   model_config: Optional[Dict[str, Any]] = None) -> NERInput:
        """
        创建标准输入对象
        
        Args:
            sentence: 待处理的句子
            entity_types: 候选实体类型列表
            examples: 实体样例列表
            language: 语言，默认英语
            mode: 模式：sync/async
            model_config: 模型配置
            
        Returns:
            NER输入对象
        """
        from ..data_models.models import EntityExample, Entity
        
        # 转换示例数据格式
        converted_examples = []
        for example in examples:
            if isinstance(example, dict):
                # 如果是字典格式
                text = example.get('text', '')
                entities = []
                for entity_data in example.get('entities', []):
                    if isinstance(entity_data, dict):
                        entity = Entity(
                            text=entity_data.get('text', ''),
                            type=entity_data.get('type', ''),
                            start=entity_data.get('start', 0),
                            end=entity_data.get('end', 0),
                            confidence=entity_data.get('confidence')
                        )
                        entities.append(entity)
                
                converted_example = EntityExample(
                    text=text,
                    entities=entities,
                    description=example.get('description')
                )
                converted_examples.append(converted_example)
            elif isinstance(example, EntityExample):
                # 如果已经是EntityExample格式
                converted_examples.append(example)
        
        return NERInput(
            sentence=sentence,
            entity_types=entity_types,
            examples=converted_examples,
            language=language,
            mode=mode,
            model_config=model_config or {}
        )
    
    @staticmethod
    def create_batch_input(inputs: List[Dict[str, Any]], 
                          batch_size: Optional[int] = None) -> BatchNERInput:
        """
        创建批量输入对象
        
        Args:
            inputs: 输入字典列表
            batch_size: 批量大小
            
        Returns:
            批量输入对象
        """
        from ..data_models.models import BatchNERInput
        
        ner_inputs = []
        for input_dict in inputs:
            ner_input = TPL_NER_Interface.create_input(
                sentence=input_dict.get('sentence', ''),
                entity_types=input_dict.get('entity_types', []),
                examples=input_dict.get('examples', []),
                language=input_dict.get('language', 'english'),
                mode=input_dict.get('mode', 'sync'),
                model_config=input_dict.get('model_config')
            )
            ner_inputs.append(ner_input)
        
        return BatchNERInput(
            inputs=ner_inputs,
            batch_size=batch_size
        )
    
    @staticmethod
    def create_output(entities: List[Any], 
                     confidence: Optional[float] = None,
                     processing_time: Optional[float] = None,
                     model_info: Optional[Dict[str, Any]] = None,
                     raw_response: Optional[str] = None,
                     error: Optional[str] = None) -> NEROutput:
        """
        创建标准输出对象
        
        Args:
            entities: 实体列表
            confidence: 置信度
            processing_time: 处理时间
            model_info: 模型信息
            raw_response: 原始响应
            error: 错误信息
            
        Returns:
            NER输出对象
        """
        from ..data_models.models import Entity, NEROutput
        
        # 转换实体数据格式
        converted_entities = []
        for entity_data in entities:
            if isinstance(entity_data, dict):
                entity = Entity(
                    text=entity_data.get('text', ''),
                    type=entity_data.get('type', ''),
                    start=entity_data.get('start', 0),
                    end=entity_data.get('end', 0),
                    confidence=entity_data.get('confidence')
                )
                converted_entities.append(entity)
            elif isinstance(entity_data, Entity):
                converted_entities.append(entity_data)
            elif isinstance(entity_data, tuple) and len(entity_data) >= 2:
                # 兼容原始格式 (text, type)
                entity = Entity(
                    text=entity_data[0],
                    type=entity_data[1],
                    start=0,
                    end=len(entity_data[0])
                )
                converted_entities.append(entity)
        
        return NEROutput(
            entities=converted_entities,
            confidence=confidence,
            processing_time=processing_time,
            model_info=model_info or {},
            raw_response=raw_response,
            error=error
        )
    
    @staticmethod
    def create_batch_output(outputs: List[NEROutput],
                           total_processing_time: Optional[float] = None) -> BatchNEROutput:
        """
        创建批量输出对象
        
        Args:
            outputs: 输出列表
            total_processing_time: 总处理时间
            
        Returns:
            批量输出对象
        """
        from ..data_models.models import BatchNEROutput
        
        success_count = sum(1 for output in outputs if not output.error)
        error_count = len(outputs) - success_count
        
        return BatchNEROutput(
            outputs=outputs,
            total_processing_time=total_processing_time,
            success_count=success_count,
            error_count=error_count
        )
    
    @staticmethod
    def measure_time(func):
        """
        测量函数执行时间的装饰器
        
        Args:
            func: 要测量的函数
            
        Returns:
            包装后的函数
        """
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            
            # 如果结果是NEROutput，添加处理时间
            if hasattr(result, 'processing_time'):
                result.processing_time = end_time - start_time
            
            return result
        
        async def async_wrapper(*args, **kwargs):
            start_time = time.time()
            result = await func(*args, **kwargs)
            end_time = time.time()
            
            # 如果结果是NEROutput，添加处理时间
            if hasattr(result, 'processing_time'):
                result.processing_time = end_time - start_time
            
            return result
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return wrapper