# -*- coding: utf-8 -*-
"""
TPL_NER模型配置
"""
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Union
import os
import json


@dataclass
class ModelConfig:
    """模型配置类"""
    model_name: str = "gpt-3.5-turbo"  # 默认模型名称
    temperature: float = 0.0           # 温度参数
    max_tokens: int = 1024             # 最大令牌数
    top_p: float = 1.0                 # 核采样参数
    frequency_penalty: float = 0.0     # 频率惩罚
    presence_penalty: float = 0.0      # 存在惩罚
    timeout: int = 30                  # 超时时间（秒）
    max_retries: int = 3               # 最大重试次数
    max_concurrency: int = 5          # 最大并发数
    api_key: Optional[str] = None      # API密钥
    api_base: Optional[str] = None     # API基础URL
    model_version: str = "v1"           # 模型版本
    custom_params: Dict[str, Any] = field(default_factory=dict)  # 自定义参数
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    @classmethod
    def from_file(cls, config_path: str) -> 'ModelConfig':
        """从文件加载配置"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'model_name': self.model_name,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'top_p': self.top_p,
            'frequency_penalty': self.frequency_penalty,
            'presence_penalty': self.presence_penalty,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'api_key': self.api_key,
            'api_base': self.api_base,
            'model_version': self.model_version,
            'custom_params': self.custom_params
        }
    
    def to_file(self, config_path: str):
        """保存配置到文件"""
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    def update(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.custom_params[key] = value
    
    def get_api_params(self) -> Dict[str, Any]:
        """获取API调用参数"""
        params = {
            'model': self.model_name,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'top_p': self.top_p,
            'frequency_penalty': self.frequency_penalty,
            'presence_penalty': self.presence_penalty
        }
        
        # 添加自定义参数
        params.update(self.custom_params)
        
        return params


@dataclass
class PromptTemplates:
    """提示词模板类"""
    templates: Dict[str, str] = field(default_factory=dict)
    entity_types: List[str] = field(default_factory=list)  # 支持的实体类型列表
    
    def __post_init__(self):
        """初始化默认模板"""
        if not self.templates:
            self._init_default_templates()
    
    def _init_default_templates(self):
        """初始化默认提示词模板"""
        self.templates = {
            'default': """
请从以下句子中识别出指定类型的实体。请以JSON格式返回结果，包含实体文本、类型和位置信息。

句子: {sentence}

实体类型: {entity_types}

示例:
{examples}

请识别句子中的实体，并返回JSON格式的结果:
""",
            'few_shot': """
任务: 命名实体识别
语言: {language}
实体类型: {entity_types}

示例:
{examples}

现在请识别以下句子中的实体:
句子: {sentence}

请返回JSON格式的结果:
""",
            'zero_shot': """
任务: 命名实体识别
语言: {language}
实体类型: {entity_types}

请识别以下句子中的实体:
句子: {sentence}

请返回JSON格式的结果:
""",
            'chain_of_thought': """
请从以下句子中识别出指定类型的实体。请按照以下步骤进行:
1. 仔细阅读句子，理解上下文
2. 识别可能的实体
3. 确定实体类型
4. 确定实体位置
5. 返回JSON格式的结果

句子: {sentence}

实体类型: {entity_types}

示例:
{examples}

请按照上述步骤识别句子中的实体，并返回JSON格式的结果:
""",
            'detailed': """
请从以下句子中识别出指定类型的实体。请为每个实体提供以下信息:
- 实体文本
- 实体类型
- 开始位置
- 结束位置
- 置信度(可选)

句子: {sentence}

实体类型: {entity_types}

示例:
{examples}

请识别句子中的实体，并返回JSON格式的结果:
"""
        }
    
    def get_template(self, template_name: str) -> str:
        """获取指定名称的模板"""
        if template_name not in self.templates:
            raise ValueError(f"模板不存在: {template_name}")
        return self.templates[template_name]
    
    def add_template(self, name: str, template: str):
        """添加新模板"""
        self.templates[name] = template
    
    def list_templates(self) -> List[str]:
        """列出所有模板名称"""
        return list(self.templates.keys())
    
    def format_template(self, template_name: str, **kwargs) -> str:
        """格式化模板"""
        template = self.get_template(template_name)
        return template.format(**kwargs)
    
    @classmethod
    def from_file(cls, templates_path: str) -> 'PromptTemplates':
        """从文件加载模板"""
        if not os.path.exists(templates_path):
            raise FileNotFoundError(f"模板文件不存在: {templates_path}")
        
        with open(templates_path, 'r', encoding='utf-8') as f:
            templates = json.load(f)
        
        return cls(templates=templates)
    
    def to_file(self, templates_path: str):
        """保存模板到文件"""
        os.makedirs(os.path.dirname(templates_path), exist_ok=True)
        
        with open(templates_path, 'w', encoding='utf-8') as f:
            json.dump(self.templates, f, ensure_ascii=False, indent=2)


# 默认配置
DEFAULT_CONFIG = ModelConfig()

# 默认提示词模板
DEFAULT_TEMPLATES = PromptTemplates()