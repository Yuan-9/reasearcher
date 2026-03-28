# -*- coding: utf-8 -*-

import json
import re
from typing import Dict, List, Any, Optional, Callable, Union
import asyncio
from loguru import logger

from .base_chatbot import BaseChatBot


class MockChatBot(BaseChatBot):
    """
    Mock ChatBot实现，用于测试
    """
    
    def __init__(self, 
                 system_message: str = "You are a helpful assistant.",
                 response_func: Optional[Callable[[str], str]] = None,
                 predefined_responses: Optional[Union[Dict[str, str], List[str]]] = None,
                 delay: float = 0):
        """
        初始化Mock ChatBot
        
        Args:
            system_message: 系统消息
            response_func: 自定义响应函数，接收问题并返回回答
            predefined_responses: 预定义的响应字典或列表
            delay: 响应延迟时间（秒）
        """
        super().__init__(system_message)
        
        # 自定义响应函数
        self.response_func = response_func
        
        # 处理预定义的响应
        self.predefined_responses = {}
        self.predefined_response_list = []
        
        if predefined_responses:
            if isinstance(predefined_responses, dict):
                self.predefined_responses = predefined_responses
                logger.debug(f"已加载 {len(predefined_responses)} 个预定义响应（字典模式）")
            elif isinstance(predefined_responses, list):
                self.predefined_response_list = predefined_responses
                logger.debug(f"已加载 {len(predefined_responses)} 个预定义响应（列表模式）")
            else:
                raise ValueError("predefined_responses must be a dict or list")
        
        # 默认响应
        self.default_response = '{"relation": "mock_relation"}'
        

        
        # 响应延迟（秒）
        self.response_delay = delay
        
        # 添加缺失的属性
        self.history = []
        self.debug = False
        self.debug_mode = False
        
        # 当前响应索引（用于列表响应）
        self.current_response_index = 0
        
        logger.debug("MockChatBot初始化完成")
    
    def set_response_delay(self, delay: float):
        """
        设置响应延迟
        
        Args:
            delay: 响应延迟时间（秒）
        """
        self.response_delay = delay
    
    def set_default_response(self, response: str):
        """
        设置默认响应
        
        Args:
            response: 默认响应内容
        """
        self.default_response = response
    
    def add_predefined_response(self, pattern: str, response: str):
        """
        添加预定义响应
        
        Args:
            pattern: 问题模式（正则表达式）
            response: 对应的回答
        """
        self.predefined_responses[pattern] = response
        logger.debug(f"添加预定义响应 - 模式: {pattern}, 响应: {response}")
    
    async def send(self, question: str) -> str:
        """
        发送问题并获取回答，保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        import time
        start_time = time.time()
            
        self.add_to_history("user", question)
        # 更新history属性（不包含系统消息）
        self.history.append({"role": "user", "content": question})
        
        # 获取响应
        response = await self._get_response(question)
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[Mock] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {response}\n")
            
        self.add_to_history("assistant", response)
        # 更新history属性（不包含系统消息）
        self.history.append({"role": "assistant", "content": response})
        
        return response
    
    async def send_single(self, question: str) -> str:
        """
        发送单个问题并获取回答，不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        # 保存当前索引
        saved_index = self.current_response_index
        
        # 开始新对话
        await self.start_new_chat()
        
        # 恢复索引
        self.current_response_index = saved_index
        
        return await self.send(question)
    
    async def start_new_chat(self):
        """
        开始新的对话，清除历史记录
        """
        self.chat_history = [{"role": "system", "content": self.system_message}]
        self.history = []
        self.current_response_index = 0
        logger.debug("开始新的对话，历史记录已清除")
    
    def set_debug_mode(self, debug: bool = True):
        """
        设置调试模式
        
        Args:
            debug: 是否开启调试模式
        """
        logger.debug(f"调试模式已{'开启' if debug else '关闭'}")
    
    def get_history(self) -> List[Dict[str, str]]:
        """
        获取对话历史
        
        Returns:
            对话历史列表
        """
        return self.history
    
    def clear_history(self):
        """
        清除对话历史
        """
        self.history = []
        self.chat_history = [{"role": "system", "content": self.system_message}]
        self.current_response_index = 0
        logger.debug("对话历史已清除")
    
    def send_sync(self, question: str) -> str:
        """
        发送问题并获取回答（同步版本），保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        import time
        start_time = time.time()
            
        self.add_to_history("user", question)
        # 更新history属性（不包含系统消息）
        self.history.append({"role": "user", "content": question})
        
        # 获取响应
        response = self._get_response_sync(question)
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[Mock] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {response}\n")
            
        self.add_to_history("assistant", response)
        # 更新history属性（不包含系统消息）
        self.history.append({"role": "assistant", "content": response})
        
        return response
    
    def send_single_sync(self, question: str) -> str:
        """
        发送单个问题并获取回答（同步版本），不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        # 保存当前索引
        saved_index = self.current_response_index
        
        # 开始新对话
        self.start_new_chat_sync()
        
        # 恢复索引
        self.current_response_index = saved_index
        
        return self.send_sync(question)
    
    def start_new_chat_sync(self):
        """
        开始新的对话（同步版本），清除历史记录
        """
        self.chat_history = [{"role": "system", "content": self.system_message}]
        self.history = []
        self.current_response_index = 0
        logger.debug("开始新的对话（同步版本），历史记录已清除")
    
    def _get_response_sync(self, question: str) -> str:
        """
        获取响应（同步版本）
        
        Args:
            question: 用户问题
            
        Returns:
            回答内容
        """
        # 如果有自定义响应函数，使用它
        if self.response_func:
            return self.response_func(question)
        
        # 检查预定义响应（字典形式）
        for pattern, response in self.predefined_responses.items():
            if re.search(pattern, question, re.IGNORECASE):
                return response
        
        # 如果有预定义响应列表，按顺序返回
        if self.predefined_response_list:
            response = self.predefined_response_list[self.current_response_index % len(self.predefined_response_list)]
            self.current_response_index += 1
            return response
        
        # 尝试从问题中提取关系信息
        return self._extract_relation_from_question(question)
    
    async def _get_response(self, question: str) -> str:
        """
        获取响应
        
        Args:
            question: 用户问题
            
        Returns:
            回答内容
        """
        # 添加延迟
        if self.response_delay > 0:
            await asyncio.sleep(self.response_delay)
        
        # 如果有自定义响应函数，使用它
        if self.response_func:
            return self.response_func(question)
        
        # 检查预定义响应（字典形式）
        for pattern, response in self.predefined_responses.items():
            if re.search(pattern, question, re.IGNORECASE):
                return response
        
        # 如果有预定义响应列表，按顺序返回
        if self.predefined_response_list:
            response = self.predefined_response_list[self.current_response_index % len(self.predefined_response_list)]
            self.current_response_index += 1
            return response
        
        # 尝试从问题中提取关系信息
        return self._extract_relation_from_question(question)
    
    def _extract_relation_from_question(self, question: str) -> str:
        """
        从问题中提取关系信息
        
        Args:
            question: 用户问题
            
        Returns:
            包含关系信息的JSON字符串
        """
        # 默认情况下，返回一个包含随机关系的响应
        # 在实际测试中，可以根据问题的内容返回特定的响应
        
        # 尝试从问题中提取关系列表
        relation_list_match = re.search(r'\[(.*?)\]', question)
        if relation_list_match:
            relations_str = relation_list_match.group(1)
            # 简单解析关系列表
            relations = [r.strip().strip('"\'') for r in relations_str.split(',')]
            if relations:
                # 返回第一个关系
                return f'{{"relation": "{relations[0]}"}}'
        
        # 尝试从问题中提取实体
        entity_match = re.search(r'between "(.*?)" and "(.*?)"', question)
        if entity_match:
            entity1, entity2 = entity_match.groups()
            # 根据实体生成一个模拟的关系
            return f'{{"relation": "mock_relation_between_{entity1}_and_{entity2}"}}'
        
        # 返回默认响应
        return self.default_response