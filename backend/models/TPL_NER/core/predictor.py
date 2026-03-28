# -*- coding: utf-8 -*-
"""
TPL_NER模型预测器 - 三层架构实现
"""
import json
import re
import time
import logging
from typing import Dict, Any, List, Optional, Union, Set
import asyncio

# 修改导入路径，使用相对导入
from ..data_models.models import NERInput, NEROutput, Entity, EntityExample
from ..config.model_config import ModelConfig
from ..templates.question_creator import QuestionCreator
from ..templates.prompt_templates import ner_s1_p, ner_s2_p, entity_s2_p, type_definition
from ...Chatbots import BaseChatBot, MockChatBot, VolcEngineChatBot, ZhiPuChatBot

logger = logging.getLogger(__name__)


class TPL_NER_Predictor:
    """TPL_NER模型预测器 - 实现论文三层架构"""
    
    def __init__(self, config: Optional[ModelConfig] = None, model_client: Optional[BaseChatBot] = None, logger: Optional[logging.Logger] = None):
        """
        初始化预测器
        
        Args:
            config: 模型配置
            model_client: 模型客户端
            logger: 日志记录器
        """
        self.config = config or ModelConfig()
        self.logger = logger or logging.getLogger(__name__)
        self.question_creator = QuestionCreator()
        self._model_client = model_client
        
        # 添加model_name属性以兼容测试
        self.model_name = self.config.model_name
        
        # 初始化模型客户端（如果没有提供）
        if self._model_client is None:
            self._init_model_client()
    
    def _init_model_client(self):
        """初始化模型客户端"""
        # 使用智谱AI ChatBot作为客户端，使用glm-4-flash模型
        import os
        self._model_client = ZhiPuChatBot(
            api_key=os.environ.get("ZHIPU_API_KEY", ""),
            model="glm-4-flash",
            system_message="You are a helpful NER assistant."
        )
    
    def predict(self, input_data: NERInput) -> NEROutput:
        """
        同步预测接口
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
        """
        return self.predict_with_input(input_data)
    
    def predict_with_input(self, input_data: NERInput) -> NEROutput:
        """
        使用输入数据进行预测 - 实现论文三层架构
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"开始三层架构预测，文本: {input_data.sentence[:50]}...")
            
            # 第一层：潜在类型识别
            self.logger.info("执行第一层：潜在类型识别")
            potential_types = self._identify_potential_types(input_data)
            self.logger.info(f"识别到的潜在类型: {potential_types}")
            
            if not potential_types:
                self.logger.warning("未识别到潜在类型，返回空结果")
                return NEROutput(
                    entities=[],
                    processing_time=time.time() - start_time,
                    model_info=self._get_model_info(),
                    raw_response="No potential types identified"
                )
            
            # 第二层：特定类型实体提取
            self.logger.info("执行第二层：特定类型实体提取")
            entities_by_type = self._extract_entities_by_type(input_data, potential_types)
            self.logger.info(f"提取到的实体（按类型）: {entities_by_type}")
            
            # 第三层：混淆类型确认（解决冲突）
            self.logger.info("执行第三层：混淆类型确认")
            final_entities = self._resolve_type_conflicts(input_data, entities_by_type)
            self.logger.info(f"最终实体结果: {final_entities}")
            
            # 计算处理时间
            processing_time = time.time() - start_time
            
            # 创建输出
            output = NEROutput(
                entities=final_entities,
                processing_time=processing_time,
                model_info=self._get_model_info(),
                raw_response=f"Three-stage prediction completed. Potential types: {potential_types}, Entities: {len(final_entities)}"
            )
            
            return output
            
        except Exception as e:
            logger.error(f"三层架构预测失败: {e}")
            processing_time = time.time() - start_time
            
            return NEROutput(
                entities=[],
                processing_time=processing_time,
                model_info=self._get_model_info(),
                error=str(e)
            )
    
    async def predict_async(self, input_data: NERInput) -> NEROutput:
        """
        异步预测接口 - 不支持，直接抛异常
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
            
        Raises:
            NotImplementedError: 异步接口不支持
        """
        raise NotImplementedError("异步接口不支持，请使用同步接口 predict()")
    
    async def predict_with_input_async(self, input_data: NERInput) -> NEROutput:
        """
        使用输入数据进行异步预测 - 不支持，直接抛异常
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NER输出结果
            
        Raises:
            NotImplementedError: 异步接口不支持
        """
        raise NotImplementedError("异步接口不支持，请使用同步接口 predict_with_input()")
    
    def batch_predict(self, texts: List[str], entity_types: List[str]) -> List[NEROutput]:
        """
        批量同步预测 - 不支持，直接抛异常
        
        Args:
            texts: 输入文本列表
            entity_types: 实体类型列表
            
        Returns:
            NER输出结果列表
            
        Raises:
            NotImplementedError: 批量接口不支持
        """
        raise NotImplementedError("批量接口不支持，请使用单次预测接口 predict()")
    
    async def batch_predict_async(self, texts: List[str], entity_types: List[str]) -> List[NEROutput]:
        """
        批量异步预测 - 不支持，直接抛异常
        
        Args:
            texts: 输入文本列表
            entity_types: 实体类型列表
            
        Returns:
            NER输出结果列表
            
        Raises:
            NotImplementedError: 批量异步接口不支持
        """
        raise NotImplementedError("批量异步接口不支持，请使用单次预测接口 predict()")
        
        # 使用并发限制的异步调用
        max_concurrent_requests = getattr(self.config, 'max_concurrent_requests', 5)
        semaphore = asyncio.Semaphore(max_concurrent_requests)
        
        async def process_text(text: str) -> NEROutput:
            async with semaphore:
                return await self.predict_async(text, entity_types)
        
        tasks = [process_text(text) for text in texts]
        results = await asyncio.gather(*tasks)
        
        return results
    
    def _call_llm_api(self, prompt: str) -> str:
        """
        调用LLM API（同步）
        
        Args:
            prompt: 提示词
            
        Returns:
            API响应
        """
        try:
            # 直接使用Chatbots的同步接口
            result = self._model_client.send_single_sync(prompt)
            return result
        except Exception as e:
            logger.error(f"模型调用失败: {e}")
            raise
    
    async def _call_llm_api_async(self, prompt: str) -> str:
        """
        调用LLM API（异步） - 不支持
        
        Args:
            prompt: 提示词
            
        Returns:
            API响应
            
        Raises:
            NotImplementedError: 异步接口不支持
        """
        raise NotImplementedError("异步接口不支持")
    
    def _parse_response(self, response: str) -> List[Entity]:
        """
        解析模型响应，提取实体
        
        Args:
            response: 模型响应
            
        Returns:
            实体列表
        """
        try:
            # 从响应中提取实体
            entities = self._extract_entities_from_response(response)
            
            # 过滤实体
            filtered_entities = self._filter_entities(entities)
            
            return filtered_entities
            
        except Exception as e:
            logger.error(f"解析响应失败: {e}")
            return []
    
    def _get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            模型信息字典
        """
        return {
            'model_name': self.config.model_name,
            'model_version': self.config.model_version,
            'temperature': self.config.temperature,
            'max_tokens': self.config.max_tokens
        }
    
    def set_config(self, config: ModelConfig):
        """
        设置配置
        
        Args:
            config: 模型配置
        """
        self.config = config
        self._init_model_client()
    
    def update_config(self, **kwargs):
        """
        更新配置
        
        Args:
            **kwargs: 配置参数
        """
        self.config.update(**kwargs)
        self._init_model_client()
    
    def set_model(self, model_type: str, model_config: Optional[Dict[str, Any]] = None):
        """
        设置模型类型和配置
        
        Args:
            model_type: 模型类型
            model_config: 模型配置
        """
        # 更新配置
        if model_config:
            self.config.update(**model_config)
        
        # 根据模型类型初始化不同的客户端
        if model_type == "mock":
            self._model_client = MockChatBot(system_message="You are a helpful NER assistant.")
        else:
            # 默认使用MockChatBot
            self._model_client = MockChatBot(system_message="You are a helpful NER assistant.")
        
        self.logger.info(f"模型已设置为: {model_type}")
    
    def _build_prompt(self, text: str, entity_types: List[str]) -> str:
        """
        构建提示词
        
        Args:
            text: 输入文本
            entity_types: 实体类型列表
            
        Returns:
            构建的提示词
        """
        # 创建输入数据
        input_data = NERInput(
            sentence=text,
            entity_types=entity_types,
            examples=[]
        )
        
        # 使用问题创建器生成提示词
        question = self.question_creator.create_question(input_data)
        
        return question
    
    def _extract_entities_from_response(self, response: str) -> List[Entity]:
        """
        从模型响应中提取实体
        
        Args:
            response: 模型响应
            
        Returns:
            实体列表
        """
        try:
            # 尝试解析JSON响应
            response_data = json.loads(response)
            
            if isinstance(response_data, dict) and 'entities' in response_data:
                entities_data = response_data['entities']
            elif isinstance(response_data, list):
                entities_data = response_data
            else:
                logger.warning(f"无法解析响应格式: {response}")
                return []
            
            entities = []
            for entity_data in entities_data:
                # 确保实体数据包含必要字段
                if 'text' not in entity_data or 'type' not in entity_data:
                    continue
                
                # 计算位置信息
                text = entity_data['text']
                start = entity_data.get('start', 0)
                end = entity_data.get('end', start + len(text))
                
                entity = Entity(
                    text=text,
                    type=entity_data['type'],
                    start=start,
                    end=end,
                    confidence=entity_data.get('confidence')
                )
                entities.append(entity)
            
            return entities
            
        except json.JSONDecodeError:
            logger.warning(f"无法解析JSON响应: {response}")
            return []
        except Exception as e:
            logger.error(f"提取实体失败: {e}")
            return []
    
    def _validate_entity(self, entity: Entity) -> bool:
        """
        验证实体是否有效
        
        Args:
            entity: 实体对象
            
        Returns:
            是否有效
        """
        # 检查实体文本是否为空
        if not entity.text or not entity.text.strip():
            return False
        
        # 检查实体类型是否为空
        if not entity.type or not entity.type.strip():
            return False
        
        # 检查置信度
        if entity.confidence is not None and entity.confidence < 0.5:
            return False
        
        return True
    
    def _filter_entities(self, entities: List[Entity]) -> List[Entity]:
        """
        过滤实体
        
        Args:
            entities: 实体列表
            
        Returns:
            过滤后的实体列表
        """
        # 过滤无效实体
        filtered_entities = []
        for entity in entities:
            if self._validate_entity(entity):
                filtered_entities.append(entity)
        
        return filtered_entities
    
    def _identify_potential_types(self, input_data: NERInput) -> List[str]:
        """
        第一层：潜在类型识别
        识别句子中可能包含的实体类型
        
        Args:
            input_data: NER输入数据
            
        Returns:
            潜在实体类型列表
        """
        try:
            # 使用英文prompt模板
            language = "english"
            prompt_template = ner_s1_p[language]
            
            # 构建第一层prompt
            entity_types_str = ", ".join(input_data.entity_types)
            prompt = prompt_template.format(input_data.sentence, entity_types_str)
            
            self.logger.debug(f"第一层prompt: {prompt}")
            
            # 调用LLM
            response = self._call_llm_api(prompt)
            self.logger.debug(f"第一层响应: {response}")
            
            # 解析响应，提取潜在类型
            potential_types = self._parse_potential_types_response(response, input_data.entity_types)
            
            return potential_types
            
        except Exception as e:
            self.logger.error(f"潜在类型识别失败: {e}")
            return input_data.entity_types  # 失败时返回所有候选类型
    
    def _parse_potential_types_response(self, response: str, candidate_types: List[str]) -> List[str]:
        """
        解析潜在类型识别的响应
        
        Args:
            response: LLM响应
            candidate_types: 候选类型列表
            
        Returns:
            识别到的潜在类型列表
        """
        potential_types = []
        
        try:
            # 尝试解析为列表格式
            if '[' in response and ']' in response:
                # 提取方括号内的内容
                start = response.find('[')
                end = response.rfind(']') + 1
                if start >= 0 and end > start:
                    list_str = response[start:end]
                    # 尝试解析为Python列表
                    try:
                        types_list = eval(list_str)
                        if isinstance(types_list, list):
                            potential_types = [t.strip() for t in types_list if t.strip() in candidate_types]
                    except:
                        pass
            
            # 如果列表解析失败，尝试文本匹配
            if not potential_types:
                response_lower = response.lower()
                for candidate_type in candidate_types:
                    if candidate_type.lower() in response_lower:
                        potential_types.append(candidate_type)
            
            self.logger.debug(f"解析到的潜在类型: {potential_types}")
            return potential_types
            
        except Exception as e:
            self.logger.error(f"解析潜在类型响应失败: {e}")
            return candidate_types  # 失败时返回所有候选类型
    
    def _extract_entities_by_type(self, input_data: NERInput, potential_types: List[str]) -> Dict[str, List[Entity]]:
        """
        第二层：特定类型实体提取
        针对每个潜在类型提取具体实体
        
        Args:
            input_data: NER输入数据
            potential_types: 潜在类型列表
            
        Returns:
            按类型分组的实体字典
        """
        entities_by_type = {}
        
        try:
            language = "english"
            prompt_template = ner_s2_p[language]
            
            for entity_type in potential_types:
                try:
                    # 获取类型定义
                    type_def = "Type Definition - "+entity_type+":"+type_definition.get(entity_type.lower(), "")
                    
                    # 构建第二层prompt
                    prompt = prompt_template.format(entity_type)
                    if type_def:
                        prompt = f"{type_def}\n\n{prompt}"
                    
                    prompt = f"Sentence: {input_data.sentence}\n\n{prompt}"
                    
                    self.logger.debug(f"第二层prompt for {entity_type}: {prompt}")
                    
                    # 调用LLM
                    response = self._call_llm_api(prompt)
                    self.logger.debug(f"第二层响应 for {entity_type}: {response}")
                    
                    # 解析响应，提取该类型的实体
                    entities = self._parse_type_specific_response(response, entity_type, input_data.sentence)
                    
                    if entities:
                        entities_by_type[entity_type] = entities
                        
                except Exception as e:
                    self.logger.error(f"提取类型 {entity_type} 的实体失败: {e}")
                    continue
            
            return entities_by_type
            
        except Exception as e:
            self.logger.error(f"特定类型实体提取失败: {e}")
            return {}
    
    def _parse_type_specific_response(self, response: str, entity_type: str, sentence: str) -> List[Entity]:
        """
        解析特定类型实体提取的响应
        
        Args:
            response: LLM响应
            entity_type: 实体类型
            sentence: 原始句子
            
        Returns:
            实体列表
        """
        entities = []
        
        try:
            self.logger.debug(f"开始解析类型 '{entity_type}' 的响应: {response[:200]}...")
            
            # 首先尝试提取表格中的实体名称
            lines = response.strip().split('\n')
            entity_names = []
            
            for line in lines:
                line = line.strip()
                self.logger.debug(f"处理行: '{line}'")
                
                # 跳过表头行
                if 'entity name' in line.lower() or '---' in line:
                    continue
                    
                if '|' in line:
                    parts = [part.strip() for part in line.split('|')]
                    self.logger.debug(f"分割结果: {parts}")
                    
                    # 跳过空行或表头
                    if len(parts) >= 2:
                        # 通常格式是: | entity_type | entity_name |
                        # 或者: | entity_name | entity_type |
                        
                        # 尝试不同的列位置
                        for i, part in enumerate(parts):
                            part = part.strip()
                            if part and part.lower() != entity_type.lower() and part.lower() not in ['entity name', 'entity type', '']:
                                # 检查这个部分是否可能是实体名称
                                if len(part) > 1 and part.lower() != "none":
                                    entity_names.append(part)
                                    self.logger.debug(f"提取到实体名称: '{part}'")
                                    break
            
            self.logger.debug(f"提取到的实体名称列表: {entity_names}")
            
            # 在句子中查找这些实体
            for entity_text in entity_names:
                if entity_text and entity_text.lower() != "none":
                    # 使用更灵活的匹配
                    # 首先尝试精确匹配
                    if entity_text in sentence:
                        start = sentence.find(entity_text)
                        if start >= 0:
                            entity = Entity(
                                text=entity_text,
                                type=entity_type,
                                start=start,
                                end=start + len(entity_text),
                                confidence=0.8
                            )
                            entities.append(entity)
                            self.logger.debug(f"找到实体: {entity_text} at position {start}")
                    else:
                        # 尝试大小写不敏感匹配
                        sentence_lower = sentence.lower()
                        entity_lower = entity_text.lower()
                        if entity_lower in sentence_lower:
                            start = sentence_lower.find(entity_lower)
                            if start >= 0:
                                # 从原句子中提取对应位置的文本
                                actual_text = sentence[start:start + len(entity_text)]
                                entity = Entity(
                                    text=actual_text,
                                    type=entity_type,
                                    start=start,
                                    end=start + len(actual_text),
                                    confidence=0.8
                                )
                                entities.append(entity)
                                self.logger.debug(f"找到实体（大小写不敏感）: {actual_text} at position {start}")
            
            # 如果没有从表格解析到实体，尝试文本提取
            if not entities:
                self.logger.debug("表格解析失败，尝试文本提取")
                # 尝试从响应文本中直接提取可能的实体
                words = response.split()
                for word in words:
                    word = word.strip('.,!?;:"()[]{}|')
                    if len(word) > 2 and word.lower() not in ['entity', 'type', 'name', 'the', 'and', 'or']:
                        # 检查是否在句子中
                        if word in sentence:
                            start = sentence.find(word)
                            if start >= 0:
                                entity = Entity(
                                    text=word,
                                    type=entity_type,
                                    start=start,
                                    end=start + len(word),
                                    confidence=0.6  # 降低置信度
                                )
                                entities.append(entity)
                                self.logger.debug(f"文本提取到实体: {word}")
            
            self.logger.debug(f"最终解析到的 {entity_type} 类型实体: {len(entities)} 个")
            return entities
            
        except Exception as e:
            self.logger.error(f"解析类型特定响应失败: {e}")
            return []
    
    def _resolve_type_conflicts(self, input_data: NERInput, entities_by_type: Dict[str, List[Entity]]) -> List[Entity]:
        """
        第三层：混淆类型确认
        解决同一实体的多类型冲突
        
        Args:
            input_data: NER输入数据
            entities_by_type: 按类型分组的实体字典
            
        Returns:
            最终实体列表
        """
        try:
            # 收集所有实体，按文本分组
            entity_groups = {}
            for entity_type, entities in entities_by_type.items():
                for entity in entities:
                    key = entity.text  # 用实体文本作为分组键
                    if key not in entity_groups:
                        entity_groups[key] = []
                    entity_groups[key].append(entity)
            
            final_entities = []
            
            # 处理每个实体组（可能存在类型冲突）
            for entity_text, entities in entity_groups.items():
                if len(entities) == 1:
                    # 没有冲突，直接使用
                    final_entities.append(entities[0])
                else:
                    # 存在类型冲突，使用第三层进行确认
                    self.logger.info(f"检测到实体 '{entity_text}' 的类型冲突: {[e.type for e in entities]}")
                    
                    resolved_entity = self._resolve_single_entity_conflict(input_data, entity_text, entities)
                    if resolved_entity:
                        final_entities.append(resolved_entity)
            
            return final_entities
            
        except Exception as e:
            self.logger.error(f"类型冲突解决失败: {e}")
            # 失败时返回所有实体（去重）
            all_entities = []
            seen = set()
            for entities in entities_by_type.values():
                for entity in entities:
                    key = (entity.text, entity.type)
                    if key not in seen:
                        seen.add(key)
                        all_entities.append(entity)
            return all_entities
    
    def _resolve_single_entity_conflict(self, input_data: NERInput, entity_text: str, conflicting_entities: List[Entity]) -> Optional[Entity]:
        """
        解决单个实体的类型冲突
        
        Args:
            input_data: NER输入数据
            entity_text: 实体文本
            conflicting_entities: 冲突的实体列表
            
        Returns:
            解决后的实体，如果无法解决则返回None
        """
        try:
            language = "english"
            prompt_template = entity_s2_p[language]
            
            # 获取候选类型
            candidate_types = [e.type for e in conflicting_entities]
            
            # 获取类型定义
            type_definitions = []
            for candidate_type in candidate_types:
                if candidate_type.lower() in type_definition:
                    type_definitions.append(f"{candidate_type}: {type_definition[candidate_type.lower()]}")
            
            # 构建第三层prompt
            type_defs_text = "\n".join(type_definitions) if type_definitions else ""
            prompt = f"Sentence: {input_data.sentence}\n\n"
            if type_defs_text:
                prompt += f"Type definitions:\n{type_defs_text}\n\n"
            prompt += prompt_template.format(entity_text, candidate_types)
            
            self.logger.debug(f"第三层prompt for conflict resolution: {prompt}")
            
            # 调用LLM
            response = self._call_llm_api(prompt)
            self.logger.debug(f"第三层响应: {response}")
            
            # 解析响应，确定最终类型
            resolved_type = self._parse_conflict_resolution_response(response, candidate_types)
            
            if resolved_type:
                # 找到原始实体
                for entity in conflicting_entities:
                    if entity.type == resolved_type:
                        self.logger.info(f"冲突解决: '{entity_text}' 确定为类型 '{resolved_type}'")
                        return entity
            
            # 如果无法解决，返回第一个实体
            self.logger.warning(f"无法解决冲突，返回第一个实体: {conflicting_entities[0].type}")
            return conflicting_entities[0]
            
        except Exception as e:
            self.logger.error(f"单个实体冲突解决失败: {e}")
            return conflicting_entities[0] if conflicting_entities else None
    
    def _parse_conflict_resolution_response(self, response: str, candidate_types: List[str]) -> Optional[str]:
        """
        解析冲突解决响应
        
        Args:
            response: LLM响应
            candidate_types: 候选类型列表
            
        Returns:
            确定的类型，如果无法确定则返回None
        """
        try:
            response_lower = response.lower()
            
            # 检查每个候选类型是否在响应中提到
            for candidate_type in candidate_types:
                if candidate_type.lower() in response_lower:
                    return candidate_type
            
            # 尝试更复杂的解析
            # 查找类似 "the type is X" 的模式
            type_pattern = r"type\s+(?:is|are)\s+(\w+)"
            matches = re.findall(type_pattern, response_lower)
            if matches:
                for match in matches:
                    for candidate_type in candidate_types:
                        if candidate_type.lower() == match.lower():
                            return candidate_type
            
            return None
            
        except Exception as e:
            self.logger.error(f"解析冲突解决响应失败: {e}")
            return None