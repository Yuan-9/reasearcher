# -*- coding: utf-8 -*-
"""
问题生成器类
"""
from typing import List, Dict, Any, Optional, Union
import json
import re

from ..data_models.models import NERInput, EntityExample, Entity
from ..config.model_config import PromptTemplates


class QuestionCreator:
    """问题生成器类"""
    
    def __init__(self, templates: Optional[PromptTemplates] = None):
        """
        初始化问题生成器
        
        Args:
            templates: 提示词模板对象
        """
        self.templates = templates or PromptTemplates()
    
    def create_question(self, input_data: NERInput, template_name: str = "default") -> str:
        """
        创建问题
        
        Args:
            input_data: NER输入数据
            template_name: 模板名称
            
        Returns:
            生成的问题文本
        """
        # 格式化示例
        formatted_examples = self._format_examples(input_data.examples)
        
        # 准备模板参数
        template_params = {
            'sentence': input_data.sentence,
            'entity_types': ', '.join(input_data.entity_types),
            'examples': formatted_examples,
            'language': input_data.language
        }
        
        # 获取并格式化模板
        try:
            template = self.templates.get_template(template_name)
            question = template.format(**template_params)
        except KeyError as e:
            raise ValueError(f"模板参数缺失: {e}")
        
        return question
    
    def create_batch_questions(self, input_list: List[NERInput], template_name: str = "default") -> List[str]:
        """
        批量创建问题
        
        Args:
            input_list: NER输入数据列表
            template_name: 模板名称
            
        Returns:
            问题文本列表
        """
        return [self.create_question(input_data, template_name) for input_data in input_list]
    
    def _format_examples(self, examples: List[EntityExample]) -> str:
        """
        格式化示例
        
        Args:
            examples: 实体示例列表
            
        Returns:
            格式化后的示例文本
        """
        if not examples:
            return "无示例"
        
        formatted_examples = []
        
        for i, example in enumerate(examples, 1):
            # 格式化实体
            entities = []
            for entity in example.entities:
                entity_info = {
                    'text': entity.text,
                    'type': entity.type,
                    'start': entity.start,
                    'end': entity.end
                }
                if entity.confidence is not None:
                    entity_info['confidence'] = entity.confidence
                
                entities.append(entity_info)
            
            # 格式化示例
            example_data = {
                'text': example.text,
                'entities': entities
            }
            
            if example.description:
                example_data['description'] = example.description
            
            formatted_examples.append(f"示例 {i}:\n{json.dumps(example_data, ensure_ascii=False, indent=2)}")
        
        return '\n\n'.join(formatted_examples)
    
    def create_few_shot_question(self, input_data: NERInput, num_examples: int = 3) -> str:
        """
        创建少样本问题
        
        Args:
            input_data: NER输入数据
            num_examples: 使用示例数量
            
        Returns:
            生成的问题文本
        """
        # 限制示例数量
        limited_examples = input_data.examples[:num_examples]
        
        # 创建临时输入数据
        temp_input = NERInput(
            sentence=input_data.sentence,
            entity_types=input_data.entity_types,
            examples=limited_examples,
            language=input_data.language,
            mode=input_data.mode,
            model_config=input_data.model_config,
            prompt_template=input_data.prompt_template,
            max_retries=input_data.max_retries,
            timeout=input_data.timeout
        )
        
        return self.create_question(temp_input, "few_shot")
    
    def create_zero_shot_question(self, input_data: NERInput) -> str:
        """
        创建零样本问题
        
        Args:
            input_data: NER输入数据
            
        Returns:
            生成的问题文本
        """
        return self.create_question(input_data, "zero_shot")
    
    def create_chain_of_thought_question(self, input_data: NERInput) -> str:
        """
        创建思维链问题
        
        Args:
            input_data: NER输入数据
            
        Returns:
            生成的问题文本
        """
        return self.create_question(input_data, "chain_of_thought")
    
    def create_detailed_question(self, input_data: NERInput) -> str:
        """
        创建详细问题
        
        Args:
            input_data: NER输入数据
            
        Returns:
            生成的问题文本
        """
        return self.create_question(input_data, "detailed")
    
    def extract_entities_from_response(self, response: str) -> List[Dict[str, Any]]:
        """
        从响应中提取实体
        
        Args:
            response: 模型响应
            
        Returns:
            实体列表
        """
        try:
            # 尝试直接解析JSON
            if response.strip().startswith('{'):
                data = json.loads(response)
                if 'entities' in data and isinstance(data['entities'], list):
                    return data['entities']
                elif isinstance(data, list):
                    return data
                else:
                    # 如果响应不是预期的格式，尝试提取JSON部分
                    json_match = re.search(r'\{.*\}', response, re.DOTALL)
                    if json_match:
                        data = json.loads(json_match.group())
                        if 'entities' in data and isinstance(data['entities'], list):
                            return data['entities']
                        elif isinstance(data, list):
                            return data
        except json.JSONDecodeError:
            pass
        
        # 如果JSON解析失败，尝试正则表达式提取
        entities = []
        
        # 尝试匹配实体模式
        patterns = [
            r'"text":\s*"([^"]+)",\s*"type":\s*"([^"]+)"',
            r'"type":\s*"([^"]+)",\s*"text":\s*"([^"]+)"',
            r'(\w+)\s*:\s*([^,}]+)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, response)
            for match in matches:
                if len(match) == 2:
                    # 确定哪个是文本，哪个是类型
                    if match[0].lower() in ['person', 'organization', 'location', 'date', 'time', 'money']:
                        entities.append({'text': match[1], 'type': match[0]})
                    else:
                        entities.append({'text': match[0], 'type': match[1]})
        
        return entities
    
    def validate_response(self, response: str, input_data: NERInput) -> bool:
        """
        验证响应是否有效
        
        Args:
            response: 模型响应
            input_data: 输入数据
            
        Returns:
            是否有效
        """
        try:
            entities = self.extract_entities_from_response(response)
            
            # 检查实体类型是否在候选列表中
            for entity in entities:
                if entity.get('type') not in input_data.entity_types:
                    return False
                
                # 检查实体文本是否在原句中
                entity_text = entity.get('text', '')
                if entity_text not in input_data.sentence:
                    return False
            
            return True
        except Exception:
            return False
    
    def add_custom_template(self, name: str, template: str):
        """
        添加自定义模板
        
        Args:
            name: 模板名称
            template: 模板内容
        """
        self.templates.add_template(name, template)
    
    def list_available_templates(self) -> List[str]:
        """
        列出可用的模板
        
        Returns:
            模板名称列表
        """
        return self.templates.list_templates()
    
    def get_template(self, name: str) -> str:
        """
        获取指定模板
        
        Args:
            name: 模板名称
            
        Returns:
            模板内容
        """
        return self.templates.get_template(name)