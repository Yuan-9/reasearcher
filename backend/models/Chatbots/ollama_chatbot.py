# -*- coding: utf-8 -*-

import httpx
from typing import Dict, List, Any, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
import asyncio
from loguru import logger

from .base_chatbot import BaseChatBot

# 条件导入ollama模块
try:
    from ollama import AsyncClient, Client
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    AsyncClient = None
    Client = None


class OllamaChatBot(BaseChatBot):
    """
    Ollama ChatBot实现，基于AsyncClient
    """
    
    def __init__(self, 
                 system_message: str = "You are a helpful assistant.",
                 model: str = "llama3.1:8b",
                 proxy_url: Optional[str] = None):
        """
        初始化Ollama ChatBot
        
        Args:
            system_message: 系统消息
            model: 使用的模型名称
            proxy_url: 代理URL
        """
        if not OLLAMA_AVAILABLE:
            raise ImportError("ollama package is not installed. Install it with: pip install ollama")
        
        super().__init__(system_message)
        
        # 设置模型
        self.model = model
        
        # 创建客户端
        client_kwargs = {}
        
        if proxy_url:
            client_kwargs["proxies"] = proxy_url
            
        self.client = AsyncClient(**client_kwargs)
        
        # 创建同步客户端
        sync_client_kwargs = {}
        
        if proxy_url:
            sync_client_kwargs["proxies"] = proxy_url
            
        self.sync_client = Client(**sync_client_kwargs)
    
    def close(self):
        """
        关闭客户端，释放资源
        """
        try:
            # 关闭异步客户端
            import asyncio
            asyncio.run(self.client.close())
            logger.info("Closed ollama async client")
        except Exception as e:
            logger.error(f"Failed to close ollama async client: {e}")
        
        try:
            # 关闭同步客户端
            self.sync_client.close()
            logger.info("Closed ollama sync client")
        except Exception as e:
            logger.error(f"Failed to close ollama sync client: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()
    
    def __enter__(self):
        """
        上下文管理器入口，支持with语句
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口，确保资源被正确释放
        """
        self.close()
    
    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    async def completion_with_backoff(self, **kwargs):
        """
        带重试机制的API调用
        """
        logger.debug(f"Ollama API调用开始，参数: {kwargs}")
        try:
            result = await self.client.chat(**kwargs)
            logger.debug("Ollama API调用成功")
            return result
        except Exception as e:
            logger.error(f"Ollama API调用失败: {str(e)}")
            raise
    
    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    def completion_with_backoff_sync(self, **kwargs):
        """
        带重试机制的API调用（同步版本）
        """
        logger.debug(f"Ollama API同步调用开始，参数: {kwargs}")
        try:
            result = self.sync_client.chat(**kwargs)
            logger.debug("Ollama API同步调用成功")
            return result
        except Exception as e:
            logger.error(f"Ollama API同步调用失败: {str(e)}")
            raise
    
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
        
        response = await self.completion_with_backoff(
            model=self.model,
            messages=self.chat_history,
            options={
                "temperature": 0
            }
        )
        
        ret = response['message']['content']
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[Ollama] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")
            
        self.add_to_history("assistant", ret)
        return ret
    
    async def send_single(self, question: str) -> str:
        """
        发送单个问题并获取回答，不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        await self.start_new_chat()
        return await self.send(question)
    
    async def start_new_chat(self):
        """
        开始新的对话，清除历史记录
        """
        self.chat_history = [{"role": "system", "content": self.system_message}]
        logger.debug("开始新的对话，历史记录已清除")
    
    def set_debug_mode(self, debug: bool = True):
        """
        设置调试模式
        
        Args:
            debug: 是否开启调试模式
        """
        logger.debug(f"调试模式已{'开启' if debug else '关闭'}")
    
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
        
        response = self.completion_with_backoff_sync(
            model=self.model,
            messages=self.chat_history,
            options={
                "temperature": 0
            }
        )
        
        ret = response['message']['content']
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[Ollama] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")
            
        self.add_to_history("assistant", ret)
        return ret
    
    def send_single_sync(self, question: str) -> str:
        """
        发送单个问题并获取回答（同步版本），不保留历史记录
        
        Args:
            question: 用户问题
            
        Returns:
            ChatBot的回答
        """
        self.start_new_chat_sync()
        return self.send_sync(question)
    
    def start_new_chat_sync(self):
        """
        开始新的对话（同步版本），清除历史记录
        """
        self.chat_history = [{"role": "system", "content": self.system_message}]
        logger.debug("开始新的对话（同步版本），历史记录已清除")