# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from loguru import logger


class BaseChatBot(ABC):
    """
    抽象ChatBot基类，定义所有ChatBot实现必须遵循的接口
    """
    
    def __init__(self, system_message: str = "You are a helpful assistant."):
        """
        初始化ChatBot
        
        Args:
            system_message: 系统消息，用于设置ChatBot的行为
        """
        self.system_message = system_message
        self.chat_history = [{"role": "system", "content": system_message}]
        logger.debug(f"ChatBot初始化完成，系统消息: {system_message}")
    
    @abstractmethod
    async def send(self, question: str) -> str:
        """
        发送问题并获取回答
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        pass
    
    @abstractmethod
    async def send_single(self, question: str) -> str:
        """
        发送单个问题并获取回答，不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        pass
    
    @abstractmethod
    async def start_new_chat(self):
        """
        开始新的对话，清除历史记录
        """
        pass
    
    @abstractmethod
    def send_sync(self, question: str) -> str:
        """
        发送问题并获取回答（同步版本）
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        pass
    
    @abstractmethod
    def send_single_sync(self, question: str) -> str:
        """
        发送单个问题并获取回答（同步版本），不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        pass
    
    @abstractmethod
    def start_new_chat_sync(self):
        """
        开始新的对话（同步版本），清除历史记录
        """
        pass
    
    def add_to_history(self, role: str, content: str):
        """
        添加消息到历史记录
        
        Args:
            role: 消息角色 (system/user/assistant)
            content: 消息内容
        """
        self.chat_history.append({"role": role, "content": content})
        logger.debug(f"添加消息到历史记录 - 角色: {role}, 内容长度: {len(content)}")
    
    def get_history(self) -> List[Dict[str, str]]:
        """
        获取对话历史记录
        
        Returns:
            对话历史记录列表
        """
        return self.chat_history.copy()
    
    def clear_history(self):
        """
        清除对话历史记录
        """
        self.chat_history = [{"role": "system", "content": self.system_message}]
        logger.debug("对话历史记录已清除")
    
    def close(self):
        """
        关闭ChatBot资源，释放连接等
        """
        pass

    async def close_async(self):
        """
        异步关闭ChatBot资源，释放连接等
        """
        pass