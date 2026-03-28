# -*- coding: utf-8 -*-
"""
TPL_NER模型后处理器
"""
import re
from typing import List, Dict, Any, Optional, Tuple, Set

from ..data_models.models import NEROutput, NERInput, Entity


class TPL_NER_Postprocessor:
    """TPL_NER模型后处理器"""
    
    def __init__(self):
        """初始化后处理器"""
        pass
    
    def postprocess(self, output: NEROutput, input_data: NERInput) -> NEROutput:
        """
        后处理输出结果
        
        Args:
            output: 原始输出结果
            input_data: 输入数据
            
        Returns:
            后处理后的输出结果
        """
        if output.error:
            # 如果有错误，直接返回
            return output
        
        # 复制输出数据，避免修改原始数据
        processed_output = NEROutput(
            entities=self._postprocess_entities(output.entities, input_data),
            confidence=output.confidence,
            processing_time=output.processing_time,
            model_info=output.model_info,
            raw_response=output.raw_response,
            error=output.error
        )
        
        return processed_output
    
    def _postprocess_entities(self, entities: List[Entity], input_data: NERInput) -> List[Entity]:
        """
        后处理实体列表
        
        Args:
            entities: 原始实体列表
            input_data: 输入数据
            
        Returns:
            后处理后的实体列表
        """
        if not entities:
            return []
        
        # 1. 过滤无效实体
        valid_entities = self._filter_valid_entities(entities, input_data)
        
        # 2. 合并重叠实体
        merged_entities = self._merge_overlapping_entities(valid_entities)
        
        # 3. 去重
        deduplicated_entities = self._deduplicate_entities(merged_entities)
        
        # 4. 按位置排序
        sorted_entities = sorted(deduplicated_entities, key=lambda e: (e.start, e.end))
        
        # 5. 更新置信度
        final_entities = self._update_confidence(sorted_entities, input_data)
        
        return final_entities
    
    def _filter_valid_entities(self, entities: List[Entity], input_data: NERInput) -> List[Entity]:
        """
        过滤无效实体
        
        Args:
            entities: 原始实体列表
            input_data: 输入数据
            
        Returns:
            有效实体列表
        """
        valid_entities = []
        target_types = set(input_data.entity_types)
        
        for entity in entities:
            # 检查实体类型是否在目标类型中
            if entity.type not in target_types:
                continue
            
            # 检查实体文本是否为空
            if not entity.text or not entity.text.strip():
                continue
            
            # 检查实体位置是否有效
            if entity.start < 0 or entity.end <= entity.start:
                continue
            
            # 检查实体是否在句子范围内
            sentence_length = len(input_data.sentence)
            if entity.end > sentence_length:
                # 尝试调整实体位置
                entity.end = min(entity.end, sentence_length)
                entity.start = min(entity.start, entity.end - 1)
            
            # 检查实体文本是否与句子中的文本匹配
            actual_text = input_data.sentence[entity.start:entity.end]
            if entity.text != actual_text:
                # 尝试调整实体文本
                entity.text = actual_text
            
            valid_entities.append(entity)
        
        return valid_entities
    
    def _merge_overlapping_entities(self, entities: List[Entity]) -> List[Entity]:
        """
        合并重叠实体
        
        Args:
            entities: 实体列表
            
        Returns:
            合并后的实体列表
        """
        if not entities:
            return []
        
        # 按开始位置排序
        sorted_entities = sorted(entities, key=lambda e: (e.start, e.end))
        
        merged_entities = []
        current_entity = sorted_entities[0]
        
        for next_entity in sorted_entities[1:]:
            # 检查是否重叠
            if next_entity.start < current_entity.end:
                # 有重叠，合并实体
                # 选择更长的实体
                if next_entity.end - next_entity.start > current_entity.end - current_entity.start:
                    current_entity = next_entity
                # 如果长度相同，选择置信度更高的
                elif (next_entity.end - next_entity.start == current_entity.end - current_entity.start and
                      next_entity.confidence is not None and current_entity.confidence is not None and
                      next_entity.confidence > current_entity.confidence):
                    current_entity = next_entity
            else:
                # 无重叠，添加当前实体并更新当前实体
                merged_entities.append(current_entity)
                current_entity = next_entity
        
        # 添加最后一个实体
        merged_entities.append(current_entity)
        
        return merged_entities
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """
        去重实体
        
        Args:
            entities: 实体列表
            
        Returns:
            去重后的实体列表
        """
        if not entities:
            return []
        
        seen = set()
        deduplicated_entities = []
        
        for entity in entities:
            # 创建实体标识
            entity_id = (entity.text, entity.type, entity.start, entity.end)
            
            if entity_id not in seen:
                seen.add(entity_id)
                deduplicated_entities.append(entity)
        
        return deduplicated_entities
    
    def _update_confidence(self, entities: List[Entity], input_data: NERInput) -> List[Entity]:
        """
        更新实体置信度
        
        Args:
            entities: 实体列表
            input_data: 输入数据
            
        Returns:
            更新置信度后的实体列表
        """
        if not entities:
            return []
        
        updated_entities = []
        
        for entity in entities:
            # 如果已有置信度，则保留
            if entity.confidence is not None:
                updated_entities.append(entity)
                continue
            
            # 计算置信度
            confidence = self._calculate_confidence(entity, input_data)
            
            # 创建更新后的实体
            updated_entity = Entity(
                text=entity.text,
                type=entity.type,
                start=entity.start,
                end=entity.end,
                confidence=confidence
            )
            
            updated_entities.append(updated_entity)
        
        return updated_entities
    
    def _calculate_confidence(self, entity: Entity, input_data: NERInput) -> float:
        """
        计算实体置信度
        
        Args:
            entity: 实体
            input_data: 输入数据
            
        Returns:
            置信度值（0-1）
        """
        confidence = 0.5  # 默认置信度
        
        # 根据实体长度调整置信度
        entity_length = entity.end - entity.start
        if entity_length >= 10:
            confidence += 0.2
        elif entity_length >= 5:
            confidence += 0.1
        
        # 根据实体类型调整置信度
        common_types = {'PERSON', 'ORG', 'LOC', 'DATE', 'TIME'}
        if entity.type in common_types:
            confidence += 0.1
        
        # 根据示例调整置信度
        for example in input_data.examples:
            for example_entity in example.entities:
                if (example_entity.type == entity.type and 
                    example_entity.text.lower() == entity.text.lower()):
                    confidence += 0.2
                    break
        
        # 确保置信度在0-1范围内
        confidence = max(0.0, min(1.0, confidence))
        
        return round(confidence, 2)
    
    def filter_by_confidence(self, output: NEROutput, min_confidence: float = 0.5) -> NEROutput:
        """
        根据置信度过滤实体
        
        Args:
            output: 输出结果
            min_confidence: 最小置信度
            
        Returns:
            过滤后的输出结果
        """
        if output.error:
            return output
        
        # 过滤实体
        filtered_entities = [
            entity for entity in output.entities
            if entity.confidence is None or entity.confidence >= min_confidence
        ]
        
        # 创建过滤后的输出
        filtered_output = NEROutput(
            entities=filtered_entities,
            confidence=output.confidence,
            processing_time=output.processing_time,
            model_info=output.model_info,
            raw_response=output.raw_response,
            error=output.error
        )
        
        return filtered_output
    
    def limit_entities(self, output: NEROutput, max_entities: int = 10) -> NEROutput:
        """
        限制实体数量
        
        Args:
            output: 输出结果
            max_entities: 最大实体数量
            
        Returns:
            限制后的输出结果
        """
        if output.error or len(output.entities) <= max_entities:
            return output
        
        # 按置信度排序并限制数量
        sorted_entities = sorted(
            output.entities,
            key=lambda e: e.confidence if e.confidence is not None else 0,
            reverse=True
        )
        
        limited_entities = sorted_entities[:max_entities]
        
        # 创建限制后的输出
        limited_output = NEROutput(
            entities=limited_entities,
            confidence=output.confidence,
            processing_time=output.processing_time,
            model_info=output.model_info,
            raw_response=output.raw_response,
            error=output.error
        )
        
        return limited_output
    
    def group_entities_by_type(self, output: NEROutput) -> Dict[str, List[Entity]]:
        """
        按类型分组实体
        
        Args:
            output: 输出结果
            
        Returns:
            按类型分组的实体字典
        """
        if output.error:
            return {}
        
        grouped_entities = {}
        
        for entity in output.entities:
            if entity.type not in grouped_entities:
                grouped_entities[entity.type] = []
            
            grouped_entities[entity.type].append(entity)
        
        return grouped_entities
    
    def get_entity_statistics(self, output: NEROutput) -> Dict[str, Any]:
        """
        获取实体统计信息
        
        Args:
            output: 输出结果
            
        Returns:
            统计信息字典
        """
        if output.error:
            return {
                'total_entities': 0,
                'type_counts': {},
                'confidence_stats': {}
            }
        
        # 按类型统计
        type_counts = {}
        for entity in output.entities:
            if entity.type not in type_counts:
                type_counts[entity.type] = 0
            type_counts[entity.type] += 1
        
        # 置信度统计
        confidences = [
            entity.confidence for entity in output.entities
            if entity.confidence is not None
        ]
        
        confidence_stats = {}
        if confidences:
            confidence_stats = {
                'min': min(confidences),
                'max': max(confidences),
                'avg': round(sum(confidences) / len(confidences), 2),
                'count': len(confidences)
            }
        
        return {
            'total_entities': len(output.entities),
            'type_counts': type_counts,
            'confidence_stats': confidence_stats
        }