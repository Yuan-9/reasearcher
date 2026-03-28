# -*- coding: utf-8 -*-

import asyncio
import json
import os
from typing import Dict, List, Any, Optional, Union
from loguru import logger
from .waydown_wrapper import WaydownWrapper


class WaydownInference:
    """
    Waydown模块的推理类，提供简化的API接口，处理数据预处理和后处理
    """
    
    def __init__(self, 
                 chatbot_type: str = "volcengine",
                 chatbot_config: Optional[Dict[str, Any]] = None,
                 system_message: str = "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2023-09\nCurrent date: [2024-09-15]",
                 ask_message: str = '''In this sentence: \"{}\", What is the relationship between \"{}\" and \"{}\"?
Select the relationship type you think is most likely from this list: \"{}\".
Your answer should only be a json list containing the key "relation", for example: {{"relation":<first possible type>}}\n''',
                 m: int = 2,
                 max_concurrent: int = 10):
        """
        初始化WaydownInference
        
        Args:
            chatbot_type: ChatBot类型，可选值为"openai"、"ollama"或"mock"
            chatbot_config: ChatBot配置参数
            system_message: 系统消息
            ask_message: 询问消息模板
            m: 转换后的关系数量
            max_concurrent: 最大并发数
        """

        # 保存配置，用于每次预测时创建新的wrapper
        self.config = {
            'chatbot_type': chatbot_type,
            'chatbot_config': chatbot_config,
            'system_message': system_message,
            'ask_message': ask_message,
            'm': m
        }
        self.max_concurrent = max_concurrent
        # self.wrapper 不再持久化保存，设为None
        self.wrapper = None
    
    async def _predict_async_impl(self, 
                                episode: Dict[str, Any], 
                                is_pubmed: bool = True) -> Dict[str, Any]:
        """
        内部实现：创建临时的Wrapper进行预测并确保关闭
        """
        wrapper = WaydownWrapper(**self.config)
        try:
            return await wrapper.convert_n_to_m(episode, is_pubmed)
        finally:
            await wrapper.close_async()

    def predict(self, 
                episode: Dict[str, Any], 
                is_pubmed: bool = True) -> Dict[str, Any]:
        """
        对单个episode进行预测（同步接口）
        
        Args:
            episode: 输入的episode数据
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            预测结果
        """
        # 验证输入数据
        self._validate_episode(episode)
        
        # 使用asyncio.run管理事件循环和资源
        return asyncio.run(self._predict_async_impl(episode, is_pubmed))
    
    async def predict_async(self, 
                           episode: Dict[str, Any], 
                           is_pubmed: bool = True) -> Dict[str, Any]:
        """
        对单个episode进行预测（异步接口）
        
        Args:
            episode: 输入的episode数据
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            预测结果
        """
        # 验证输入数据
        self._validate_episode(episode)
        
        # 直接复用内部实现，它会创建新的Wrapper，这对异步环境也是安全的
        return await self._predict_async_impl(episode, is_pubmed)
    
    async def _predict_batch_async_impl(self, 
                                      episodes: List[Dict[str, Any]], 
                                      is_pubmed: bool = True) -> List[Dict[str, Any]]:
        """
        内部实现：创建临时的Wrapper进行批量预测并确保关闭
        """
        wrapper = WaydownWrapper(**self.config)
        try:
            return await wrapper.convert_batch(episodes, is_pubmed, self.max_concurrent)
        finally:
            await wrapper.close_async()

    def predict_batch(self, 
                     episodes: List[Dict[str, Any]], 
                     is_pubmed: bool = True) -> List[Dict[str, Any]]:
        """
        对批量episodes进行预测（同步接口）
        
        Args:
            episodes: 输入的episodes列表
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            预测结果列表
        """
        # 验证输入数据
        for episode in episodes:
            self._validate_episode(episode)
        
        # 使用asyncio.run管理事件循环和资源
        return asyncio.run(self._predict_batch_async_impl(episodes, is_pubmed))
    
    async def predict_batch_async(self, 
                                 episodes: List[Dict[str, Any]], 
                                 is_pubmed: bool = True) -> List[Dict[str, Any]]:
        """
        对批量episodes进行预测（异步接口）
        
        Args:
            episodes: 输入的episodes列表
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            预测结果列表
        """
        # 验证输入数据
        for episode in episodes:
            self._validate_episode(episode)
        
        return await self._predict_batch_async_impl(episodes, is_pubmed)
    
    def _validate_episode(self, episode: Dict[str, Any]) -> None:
        """
        验证episode数据的格式和完整性
        
        Args:
            episode: 要验证的episode数据
            
        Raises:
            ValueError: 当episode数据格式不正确时
        """
        required_keys = ['meta_train', 'meta_test', 'relation']
        for key in required_keys:
            if key not in episode:
                raise ValueError(f"Missing required key '{key}' in episode data")
        
        # 验证meta_test结构
        meta_test = episode['meta_test']
        required_meta_test_keys = ['tokens', 'h', 't']
        for key in required_meta_test_keys:
            if key not in meta_test:
                raise ValueError(f"Missing required key '{key}' in meta_test data")
        
        # 验证tokens是字符串列表
        if not isinstance(meta_test['tokens'], list) or not all(isinstance(t, str) for t in meta_test['tokens']):
            raise ValueError("meta_test['tokens'] must be a list of strings")
        
        # 验证h和t不为空
        if not meta_test['h'] or not meta_test['t']:
            raise ValueError("meta_test['h'] and meta_test['t'] cannot be empty")
    
    def load_data_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        从文件加载数据
        
        Args:
            file_path: 文件路径
            
        Returns:
            加载的episodes列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("Loaded data must be a list of episodes")
        
        return data
    
    def save_results_to_file(self, 
                            results: List[Dict[str, Any]], 
                            output_path: str) -> None:
        """
        将结果保存到文件
        
        Args:
            results: 预测结果列表
            output_path: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    
    def evaluate_accuracy(self, 
                         results: List[Dict[str, Any]], 
                         ground_truth: List[Dict[str, Any]]) -> float:
        """
        计算预测结果的准确率
        
        Args:
            results: 预测结果列表
            ground_truth: 真实标签列表
            
        Returns:
            准确率
        """
        if len(results) != len(ground_truth):
            raise ValueError("Results and ground truth must have the same length")
        
        correct = 0
        total = 0
        
        for result, truth in zip(results, ground_truth):
            # 获取预测的第一个关系
            predicted_relation = result['relation'][0] if result['relation'] else None
            
            # 获取真实关系
            true_relation = truth.get('relation')
            
            if predicted_relation == true_relation:
                correct += 1
            total += 1
        
        return correct / total if total > 0 else 0.0
    
    async def close_async(self):
        """
        异步关闭WaydownInference资源
        """
        if hasattr(self, 'wrapper') and self.wrapper is not None:
            try:
                await self.wrapper.close_async()
                logger.info("WaydownInference的wrapper已关闭")
            except Exception as e:
                logger.error(f"关闭WaydownInference的wrapper失败: {e}")
    
    def close(self):
        """
        关闭WaydownInference资源
        """
        if hasattr(self, 'wrapper') and self.wrapper is not None:
            try:
                self.wrapper.close()
                logger.info("WaydownInference的wrapper已关闭")
            except Exception as e:
                logger.error(f"关闭WaydownInference的wrapper失败: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()