# -*- coding: utf-8 -*-

import os
import httpx
from typing import Dict, List, Any, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
import asyncio
from loguru import logger

from .base_chatbot import BaseChatBot

# 条件导入openai模块
try:
    import openai
    from openai import AsyncOpenAI, OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    AsyncOpenAI = None
    OpenAI = None


class VolcEngineChatBot(BaseChatBot):
    """
    火山引擎(VolcEngine) ChatBot实现，基于AsyncOpenAI客户端
    """
    
    def __init__(self, 
                 system_message: str = "You are a helpful assistant.",
                 api_key: Optional[str] = None,
                 model: str = "deepseek-v3-1-terminus",
                 base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
                 proxy_url: Optional[str] = None,
):
        """
        初始化火山引擎ChatBot
        
        Args:
            system_message: 系统消息
            api_key: 火山引擎API密钥
            model: 使用的模型名称，默认为deepseek-v3-1-terminus
            base_url: API基础URL，默认为火山引擎API地址
            proxy_url: 代理URL
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is not installed. Install it with: pip install openai")
        
        super().__init__(system_message)
        
        # 设置API密钥
        self.api_key = api_key or os.environ.get("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("API key is required. Either provide api_key parameter or set ARK_API_KEY environment variable.")
        
        # 设置模型
        self.model = model
        
        # 创建客户端
        client_kwargs = {
            "api_key": self.api_key,
            "base_url": base_url
        }
        
        if proxy_url:
            client_kwargs["http_client"] = httpx.AsyncClient(proxies=proxy_url)
            
        self.client = AsyncOpenAI(**client_kwargs)
        
        # 创建同步客户端
        sync_client_kwargs = {
            "api_key": self.api_key,
            "base_url": base_url
        }
        
        if proxy_url:
            sync_client_kwargs["http_client"] = httpx.Client(proxies=proxy_url)
            
        self.sync_client = OpenAI(**sync_client_kwargs)
        

    
    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    async def completion_with_backoff(self, **kwargs):
        """
        带重试机制的API调用
        """
        try:
            logger.debug("火山引擎API调用开始")
            result = await self.client.chat.completions.create(**kwargs)
            logger.debug("火山引擎API调用成功")
            return result
        except Exception as e:
            logger.error(f"火山引擎API调用失败: {str(e)}")
            messages = kwargs.get("messages", [])
            logger.error(f"失败时的Prompt内容:\n{messages}\n"
                         f"{'='*50}")
            raise
    
    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    def completion_with_backoff_sync(self, **kwargs):
        """
        带重试机制的API调用（同步版本）
        """
        try:
            logger.debug("火山引擎API同步调用开始")
            result = self.sync_client.chat.completions.create(**kwargs)
            logger.debug("火山引擎API同步调用成功")
            return result
        except Exception as e:
            logger.error(f"火山引擎API同步调用失败: {str(e)}")
            messages = kwargs.get("messages", [])
            logger.error(f"失败时的Prompt内容:\n{messages}\n"
                         f"{'='*50}")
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
            temperature=0.1
        )
        
        ret = response.choices[0].message.content
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[VolcEngine] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")
            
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
    
    def set_model(self, model: str):
        """
        设置使用的模型
        
        Args:
            model: 模型名称
        """
        self.model = model
    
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
            temperature=0.1
        )
        
        ret = response.choices[0].message.content
        
        elapsed_time = time.time() - start_time
        logger.debug(f"\n[VolcEngine] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")
            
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
    
    async def close_async(self):
        """
        异步关闭ChatBot资源，释放AsyncOpenAI客户端连接
        """
        logger.info("正在关闭VolcEngineChatBot异步资源...")
        try:
            if hasattr(self, 'client') and self.client is not None:
                await self.client.close()
                logger.info("AsyncOpenAI客户端已关闭")
        except Exception as e:
            logger.error(f"关闭AsyncOpenAI客户端失败: {e}")
    
    def close(self):
        """
        关闭ChatBot资源，释放OpenAI客户端连接
        """
        logger.info("正在关闭VolcEngineChatBot资源...")
        try:
            if hasattr(self, 'sync_client') and self.sync_client is not None:
                self.sync_client.close()
                logger.info("OpenAI同步客户端已关闭")
        except Exception as e:
            logger.error(f"关闭OpenAI同步客户端失败: {e}")
        
        try:
            if hasattr(self, 'client') and self.client is not None:
                import asyncio
                try:
                    # 尝试获取当前运行的循环
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = None
                    
                    if loop and loop.is_running():
                        # 如果有运行的循环，创建任务
                        loop.create_task(self.close_async())
                    else:
                        # 如果没有运行的循环，使用asyncio.run
                        asyncio.run(self.close_async())
                except Exception as e:
                    logger.warning(f"无法关闭异步客户端: {e}")
        except Exception as e:
            logger.error(f"关闭AsyncOpenAI客户端失败: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()