# -*- coding: utf-8 -*-
import os

import httpx
from typing import Dict, List, Any, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
import asyncio
from loguru import logger

from backend.models.Chatbots. base_chatbot import BaseChatBot

from openai import AsyncOpenAI, OpenAI



class OpenAIChatBot(BaseChatBot):
    """
    OpenAI ChatBot实现，基于AsyncOpenAI客户端
    """

    def __init__(self,
                 system_message: str = "You are a helpful assistant.",
                 api_key: Optional[str] = None,
                 model: str = "gpt-3.5-turbo",
                 proxy_url: Optional[str] = None,
                 base_url: Optional[str] = None):
        """
        初始化OpenAI ChatBot

        Args:
            system_message: 系统消息
            api_key: OpenAI API密钥
            model: 使用的模型名称
            proxy_url: 代理URL
            base_url: API基础URL
        """

        super().__init__(system_message)

        # 设置API密钥
        self.api_key = api_key
        self.api_key_list = [api_key] if api_key else []
        self.api_key_index = 0

        # 设置模型
        self.model = model

        # 创建客户端
        client_kwargs = {"api_key": self.api_key}

        # 保存HTTP客户端引用，用于关闭
        self._httpx_clients = []
        
        if proxy_url:
            async_client = httpx.AsyncClient(proxies=proxy_url)
            client_kwargs["http_client"] = async_client
            self._httpx_clients.append(('async', async_client))

        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = AsyncOpenAI(**client_kwargs)

        # 创建同步客户端
        sync_client_kwargs = {"api_key": self.api_key}

        if proxy_url:
            sync_client = httpx.Client(proxies=proxy_url)
            sync_client_kwargs["http_client"] = sync_client
            self._httpx_clients.append(('sync', sync_client))

        if base_url:
            sync_client_kwargs["base_url"] = base_url

        self.sync_client = OpenAI(**sync_client_kwargs)
    
    async def close_async(self):
        """
        异步关闭HTTP客户端，释放资源
        """
        # 关闭AsyncOpenAI客户端
        if hasattr(self, 'client') and self.client is not None:
            try:
                await self.client.close()
                logger.info("Closed AsyncOpenAI client")
            except Exception as e:
                logger.error(f"Failed to close AsyncOpenAI client: {e}")

        # 关闭自定义HTTP客户端
        for client_type, client in self._httpx_clients:
            try:
                if client_type == 'async':
                    await client.aclose()
                    logger.info(f"Closed {client_type} httpx client")
            except Exception as e:
                logger.error(f"Failed to close {client_type} httpx client: {e}")
    
    def close(self):
        """
        关闭HTTP客户端，释放资源
        """
        # 关闭同步OpenAI客户端
        if hasattr(self, 'sync_client') and self.sync_client is not None:
            try:
                self.sync_client.close()
                logger.info("Closed OpenAI sync client")
            except Exception as e:
                logger.error(f"Failed to close OpenAI sync client: {e}")

        for client_type, client in self._httpx_clients:
            try:
                if client_type == 'async':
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
                else:
                    client.close()
                    logger.info(f"Closed {client_type} httpx client")
            except Exception as e:
                logger.error(f"Failed to close {client_type} httpx client: {e}")
        
        # 清空客户端列表
        self._httpx_clients = []
    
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
    
    @retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(3))
    async def completion_with_backoff(self, **kwargs):
        """
        带重试机制的API调用
        """
        try:
            logger.debug("OpenAI API调用开始")
            result = await self.client.chat.completions.create(**kwargs)
            logger.debug("OpenAI API调用成功")
            return result
        except Exception as e:
            logger.error(f"OpenAI API调用失败: {str(e)}")
            messages = kwargs.get("messages", [])
            logger.error(f"失败时的Prompt内容:\n{messages}\n"
                         f"{'='*50}")
            raise

    @retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(3))
    def completion_with_backoff_sync(self, **kwargs):
        """
        带重试机制的API调用（同步版本）
        """
        try:
            logger.debug("OpenAI API同步调用开始")
            result = self.sync_client.chat.completions.create(**kwargs)
            logger.debug("OpenAI API同步调用成功")
            return result
        except Exception as e:
            logger.error(f"OpenAI API同步调用失败: {str(e)}")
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
        logger.debug(f"\n[{self.model}] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")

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

        # 如果有多个API密钥，切换到下一个
        if len(self.api_key_list) > 1:
            self.api_key_index = (self.api_key_index + 1) % len(self.api_key_list)
            self.client.api_key = self.api_key_list[self.api_key_index]


    def add_api_key(self, api_key: str):
        """
        添加API密钥

        Args:
            api_key: 要添加的API密钥
        """
        self.api_key_list.append(api_key)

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
            temperature=0
        )

        ret = response.choices[0].message.content

        elapsed_time = time.time() - start_time
        logger.debug(f"\n[{self.model}] 耗时: {elapsed_time:.2f}s\n用户问题: {question}\n模型回答: {ret}\n")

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

        # 如果有多个API密钥，切换到下一个
        if len(self.api_key_list) > 1:
            self.api_key_index = (self.api_key_index + 1) % len(self.api_key_list)
            self.sync_client.api_key = self.api_key_list[self.api_key_index]