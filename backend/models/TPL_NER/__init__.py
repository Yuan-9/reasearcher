"""
TPL-NER (Template-based Prompt Learning for Named Entity Recognition) 模型

该模块提供了一个基于模板提示学习的命名实体识别模型，具有以下特点：
1. 统一的接口设计，支持同步和异步调用
2. 模块化架构，易于扩展和维护
3. 支持批量处理和并发控制
4. 完整的预处理和后处理流程
5. 灵活的配置管理和模板系统

主要组件：
- TPL_NER_Wrapper: 统一封装类，提供简洁易用的API
- TPL_NER_Interface: 模型接口抽象基类
- TPL_NER_Predictor: 核心预测逻辑
- TPL_NER_Preprocessor: 数据预处理
- TPL_NER_Postprocessor: 结果后处理
- QuestionCreator: 问题生成器
- ModelConfig: 模型配置
- PromptTemplates: 提示模板
"""

from .core.wrapper import TPL_NER_Wrapper
from .core.interface import TPL_NER_Interface
from .data_models.models import (
    Entity, EntityExample, NERInput, NEROutput,
    BatchNERInput, BatchNEROutput
)

__all__ = [
    "TPL_NER_Wrapper",
    "TPL_NER_Interface",
    "Entity",
    "EntityExample",
    "NERInput",
    "NEROutput",
    "BatchNERInput",
    "BatchNEROutput"
]