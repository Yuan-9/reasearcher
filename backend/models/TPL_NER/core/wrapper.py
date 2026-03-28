"""
TPL-NER模型统一封装类

该模块提供了一个统一的封装类，整合了TPL-NER模型的所有组件，
包括预测器、预处理器、后处理器和配置管理，提供简洁易用的API。
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path

from .interface import TPL_NER_Interface
from ..data_models.models import (
    NERInput, NEROutput, BatchNERInput, BatchNEROutput,
    Entity, EntityExample
)
from ..config.model_config import ModelConfig, PromptTemplates
from .predictor import TPL_NER_Predictor
from .preprocessor import TPL_NER_Preprocessor
from .postprocessor import TPL_NER_Postprocessor
from ..templates.question_creator import QuestionCreator
from ..utils.async_utils import run_with_timeout
from ..utils.file_utils import ensure_dir, read_json, write_json


class TPL_NER_Wrapper(TPL_NER_Interface):
    """
    TPL-NER模型统一封装类
    
    该类整合了TPL-NER模型的所有组件，提供简洁易用的API，
    支持同步和异步调用，以及批量处理。
    """
    
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        prompt_templates: Optional[PromptTemplates] = None,
        model_client: Optional[Any] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化TPL-NER封装类
        
        Args:
            model_config: 模型配置，如果为None则使用默认配置
            prompt_templates: 提示模板，如果为None则使用默认模板
            model_client: 模型客户端，如果为None则使用模拟客户端
            logger: 日志记录器，如果为None则创建默认记录器
        """
        # 设置日志记录器
        self.logger = logger or logging.getLogger(__name__)
        
        # 初始化配置
        self.model_config = model_config or ModelConfig()
        self.prompt_templates = prompt_templates or PromptTemplates()
        
        # 初始化组件
        self.predictor = TPL_NER_Predictor(
            config=self.model_config,
            model_client=model_client,
            logger=self.logger
        )
        
        self.preprocessor = TPL_NER_Preprocessor()
        
        self.postprocessor = TPL_NER_Postprocessor()
        
        self.question_creator = QuestionCreator(
            templates=self.prompt_templates
        )
        
        # 确保输出目录存在（如果配置中有output_dir属性）
        # if hasattr(self.model_config, 'output_dir') and self.model_config.output_dir:
        #     ensure_dir(self.model_config.output_dir)
        
        self.logger.info("TPL-NER封装类初始化完成")
    
    def predict(self, input_data: NERInput) -> NEROutput:
        """
        同步预测单个文本的命名实体 - 实现接口定义
        
        Args:
            input_data: NER输入数据
            
        Returns:
            NEROutput: 命名实体识别结果
        """
        # 预处理
        processed_input = self.preprocessor.preprocess(input_data)
        
        # 预测
        prediction = self.predictor.predict(processed_input)
        
        # 后处理
        result = self.postprocessor.postprocess(prediction, input_data)
        
        return result
    
    async def predict_async(
        self, 
        text: str, 
        examples: Optional[List[EntityExample]] = None,
        timeout: Optional[float] = None
    ) -> NEROutput:
        """
        异步预测单个文本的命名实体 - 不支持，直接抛异常
        
        Args:
            text: 输入文本
            examples: 可选的示例列表，用于少样本学习
            timeout: 超时时间（秒），如果为None则使用配置中的超时时间
            
        Returns:
            NEROutput: 命名实体识别结果
            
        Raises:
            NotImplementedError: 异步接口不支持
        """
        raise NotImplementedError("异步接口不支持，请使用同步接口 predict()")
    
    def predict_batch(
        self, 
        inputs: List[Union[str, NERInput]],
        examples: Optional[List[EntityExample]] = None,
        max_concurrency: Optional[int] = None
    ) -> BatchNEROutput:
        """
        批量预测多个文本的命名实体 - 不支持，直接抛异常
        
        Args:
            inputs: 输入文本列表或NERInput对象列表
            examples: 可选的示例列表，用于少样本学习
            max_concurrency: 最大并发数，如果为None则使用配置中的值
            
        Returns:
            BatchNEROutput: 批量命名实体识别结果
            
        Raises:
            NotImplementedError: 批量接口不支持
        """
        raise NotImplementedError("批量接口不支持，请使用单次预测接口 predict()")
    
    def batch_predict(self, input_list: List[NERInput]) -> List[NEROutput]:
        """
        批量同步预测接口（实现抽象方法）- 不支持，直接抛异常
        
        Args:
            input_list: NER输入数据列表
            
        Returns:
            NER输出结果列表
            
        Raises:
            NotImplementedError: 批量接口不支持
        """
        raise NotImplementedError("批量接口不支持，请使用单次预测接口 predict()")
    
    async def predict_batch_async(
        self, 
        inputs: List[Union[str, NERInput]],
        examples: Optional[List[EntityExample]] = None,
        max_concurrency: Optional[int] = None,
        timeout: Optional[float] = None
    ) -> BatchNEROutput:
        """
        异步批量预测多个文本的命名实体 - 不支持，直接抛异常
        
        Args:
            inputs: 输入文本列表或NERInput对象列表
            examples: 可选的示例列表，用于少样本学习
            max_concurrency: 最大并发数，如果为None则使用配置中的值
            timeout: 超时时间（秒），如果为None则使用配置中的超时时间
            
        Returns:
            BatchNEROutput: 批量命名实体识别结果
            
        Raises:
            NotImplementedError: 异步批量接口不支持
        """
        raise NotImplementedError("异步批量接口不支持，请使用单次预测接口 predict()")
    
    async def batch_predict_async(self, input_list: List[NERInput]) -> List[NEROutput]:
        """
        异步批量预测接口（实现抽象方法）- 不支持，直接抛异常
        
        Args:
            input_list: NER输入数据列表
            
        Returns:
            NER输出结果列表
            
        Raises:
            NotImplementedError: 异步批量接口不支持
        """
        raise NotImplementedError("异步批量接口不支持，请使用单次预测接口 predict()")
    
    def set_model(self, model_client: Any) -> None:
        """
        设置模型客户端
        
        Args:
            model_client: 模型客户端
        """
        self.predictor.set_model(model_client)
        self.logger.info("模型客户端已更新")
    
    def set_model(self, model_type: str, model_config: Optional[Dict[str, Any]] = None):
        """
        设置模型类型和配置（实现抽象方法）
        
        Args:
            model_type: 模型类型
            model_config: 模型配置
        """
        # 这里可以根据model_type和model_config设置不同的模型
        # 目前只使用一个模型客户端，所以直接调用set_model
        if model_config:
            # 如果提供了配置，更新模型配置
            from models.TPL_NER.config.model_config import ModelConfig
            new_config = ModelConfig(**model_config)
            self.update_config(new_config)
        
        self.logger.info(f"模型类型已设置为: {model_type}")
    
    def update_config(self, model_config: Union[ModelConfig, Dict[str, Any]]) -> None:
        """
        更新模型配置
        
        Args:
            model_config: 新的模型配置或配置字典
        """
        if isinstance(model_config, dict):
            self.model_config.update(**model_config)
        else:
            self.model_config = model_config
            self.predictor.model_config = model_config
            self.preprocessor.model_config = model_config
            self.postprocessor.model_config = model_config
            
        self.logger.info("模型配置已更新")
    
    def update_templates(self, prompt_templates: PromptTemplates) -> None:
        """
        更新提示模板
        
        Args:
            prompt_templates: 新的提示模板
        """
        self.prompt_templates = prompt_templates
        self.question_creator.prompt_templates = prompt_templates
        self.logger.info("提示模板已更新")
    
    def create_input(self, text: str, entity_types: Optional[List[str]] = None, examples: Optional[List[EntityExample]] = None,
                    language: str = "english", mode: str = "sync", model_config: Optional[Dict[str, Any]] = None,
                    prompt_template: Optional[str] = None, max_retries: int = 3, timeout: int = 30) -> NERInput:
        """
        创建输入对象 - 实现接口定义的完整功能
        
        Args:
            text: 输入文本
            entity_types: 候选实体类型列表
            examples: 可选的示例列表
            language: 语言，默认英语
            mode: 模式：sync/async，默认sync
            model_config: 模型配置
            prompt_template: 提示词模板名称
            max_retries: 最大重试次数，默认3
            timeout: 超时时间（秒），默认30
            
        Returns:
            NERInput: 输入对象
        """
        return NERInput(
            sentence=text,
            entity_types=entity_types or [],
            examples=examples or [],
            language=language,
            mode=mode,
            model_config=model_config or {},
            prompt_template=prompt_template,
            max_retries=max_retries,
            timeout=timeout
        )
    
    def predict_text(self, text: str, entity_types: Optional[List[str]] = None, examples: Optional[List[EntityExample]] = None) -> NEROutput:
        """
        便捷的文本预测方法（向后兼容）
        
        Args:
            text: 输入文本
            entity_types: 候选实体类型列表
            examples: 可选的示例列表
            
        Returns:
            NEROutput: 命名实体识别结果
        """
        input_data = self.create_input(text, entity_types, examples)
        return self.predict(input_data)
    
    def create_batch_input(
        self, 
        inputs: List[Union[str, NERInput]],
        examples: Optional[List[EntityExample]] = None
    ) -> BatchNERInput:
        """
        创建批量输入对象
        
        Args:
            inputs: 输入文本列表或NERInput对象列表
            examples: 可选的示例列表
            
        Returns:
            BatchNERInput: 批量输入对象
        """
        # 转换输入为NERInput对象
        ner_inputs = []
        for item in inputs:
            if isinstance(item, str):
                ner_inputs.append(NERInput(sentence=item, entity_types=examples or [], examples=examples or []))
            elif isinstance(item, NERInput):
                ner_inputs.append(item)
            else:
                raise ValueError(f"不支持的输入类型: {type(item)}")
        
        return BatchNERInput(inputs=ner_inputs)
    
    def create_output(self, entities: List[Entity], text: str) -> NEROutput:
        """
        创建输出对象
        
        Args:
            entities: 实体列表
            text: 原始文本
            
        Returns:
            NEROutput: 输出对象
        """
        return NEROutput(entities=entities)
    
    def create_batch_output(self, outputs: List[NEROutput]) -> BatchNEROutput:
        """
        创建批量输出对象
        
        Args:
            outputs: 输出对象列表
            
        Returns:
            BatchNEROutput: 批量输出对象
        """
        return BatchNEROutput(outputs=outputs)
    
    def save_results(self, results: Union[NEROutput, BatchNEROutput], file_path: str) -> None:
        """
        保存结果到文件
        
        Args:
            results: 结果对象
            file_path: 文件路径
        """
        # 确保目录存在
        ensure_dir(Path(file_path).parent)
        
        # 转换为可序列化的字典
        if isinstance(results, NEROutput):
            data = results.model_dump()
        elif isinstance(results, BatchNEROutput):
            data = results.model_dump()
        else:
            raise ValueError(f"不支持的结果类型: {type(results)}")
        
        # 保存到文件
        write_json(data, file_path)
        self.logger.info(f"结果已保存到: {file_path}")
    
    def load_examples(self, file_path: str) -> List[EntityExample]:
        """
        从文件加载示例
        
        Args:
            file_path: 文件路径
            
        Returns:
            List[EntityExample]: 示例列表
        """
        data = read_json(file_path)
        
        examples = []
        for item in data:
            # 转换实体数据
            entities = [Entity(**entity_data) for entity_data in item.get("entities", [])]
            
            # 创建示例对象
            example = EntityExample(
                text=item.get("text", ""),
                entities=entities
            )
            examples.append(example)
        
        self.logger.info(f"从 {file_path} 加载了 {len(examples)} 个示例")
        return examples
    
    def get_supported_entity_types(self) -> List[str]:
        """
        获取支持的实体类型
        
        Returns:
            List[str]: 支持的实体类型列表
        """
        return self.prompt_templates.entity_types
    
    def add_entity_type(self, entity_type: str) -> None:
        """
        添加支持的实体类型
        
        Args:
            entity_type: 实体类型
        """
        if entity_type not in self.prompt_templates.entity_types:
            self.prompt_templates.entity_types.append(entity_type)
            self.logger.info(f"已添加实体类型: {entity_type}")
        else:
            self.logger.warning(f"实体类型 {entity_type} 已存在")
    
    def remove_entity_type(self, entity_type: str) -> None:
        """
        移除支持的实体类型
        
        Args:
            entity_type: 实体类型
        """
        if entity_type in self.prompt_templates.entity_types:
            self.prompt_templates.entity_types.remove(entity_type)
            self.logger.info(f"已移除实体类型: {entity_type}")
        else:
            self.logger.warning(f"实体类型 {entity_type} 不存在")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict[str, Any]: 模型信息字典
        """
        return {
            "model_name": self.model_config.model_name,
            "model_version": self.model_config.model_version,
            "max_concurrency": self.model_config.max_concurrency,
            "timeout": self.model_config.timeout,
            "supported_entity_types": self.get_supported_entity_types()
        }
    
    def close(self):
        """
        关闭TPL_NER_Wrapper资源
        """
        self.logger.info("Closing TPL_NER_Wrapper resources...")
        try:
            if hasattr(self, 'predictor') and self.predictor is not None:
                if hasattr(self.predictor, 'close'):
                    self.predictor.close()
                self.logger.info("Predictor closed successfully")
        except Exception as e:
            self.logger.error(f"Failed to close predictor: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()