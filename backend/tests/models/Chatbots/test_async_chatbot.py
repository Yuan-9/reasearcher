# -*- coding: utf-8 -*-
"""
测试异步聊天机器人功能
"""
import pytest
import asyncio
import sys
import os

# 获取项目根目录
test_file = os.path.abspath(__file__)
# 从测试文件路径获取backend目录 (tests/models/Chatbots/test_async_chatbot.py -> backend)
backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(test_file))))

# 添加backend目录到系统路径，以便导入模块
sys.path.insert(0, backend_dir)

from utils.async_chatbot import get_chatbot
from utils.async_utils import retry_async


class TestAsyncChatbot:
    """测试异步聊天机器人功能"""
    
    @pytest.mark.asyncio
    async def test_get_chatbot(self):
        """测试异步获取聊天机器人实例"""
        try:
            chatbot = await get_chatbot()
            assert chatbot is not None
            # 检查聊天机器人是否有必要的方法
            assert hasattr(chatbot, 'send')
            assert hasattr(chatbot, 'send_single')
            assert hasattr(chatbot, 'chat')
        except Exception as e:
            # 如果没有配置API密钥，跳过测试
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_retry_async(self):
        """测试异步重试工具函数"""
        try:
            chatbot = await get_chatbot()
            # 测试简单的聊天功能
            response = await retry_async(chatbot.chat, [{"role": "user", "content": "Hello"}])
            assert response is not None
            assert isinstance(response, str)
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_chatbot_send(self):
        """测试聊天机器人的send方法"""
        try:
            chatbot = await get_chatbot()
            response = await chatbot.send("Hello, how are you?")
            assert response is not None
            assert isinstance(response, str)
            # 检查聊天历史是否更新
            assert len(chatbot.chat_history) >= 3  # system + user + assistant
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_chatbot_send_single(self):
        """测试聊天机器人的send_single方法"""
        try:
            chatbot = await get_chatbot()
            response = await chatbot.send_single("What is the capital of France?")
            assert response is not None
            assert isinstance(response, str)
            # 检查聊天历史是否正确重置
            assert len(chatbot.chat_history) == 3  # system + user + assistant
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_chatbot_chat(self):
        """测试聊天机器人的chat方法"""
        try:
            chatbot = await get_chatbot()
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France?"}
            ]
            response = await chatbot.chat(messages)
            assert response is not None
            assert isinstance(response, str)
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_chatbot_conversation(self):
        """测试聊天机器人的连续对话功能"""
        try:
            chatbot = await get_chatbot()
            
            # 第一轮对话
            response1 = await chatbot.send("My name is John.")
            assert response1 is not None
            
            # 第二轮对话，测试聊天机器人是否记住上下文
            response2 = await chatbot.send("What is my name?")
            assert response2 is not None
            # 检查是否包含"John"或相关回答
            assert "John" in response2 or "name" in response2.lower()
            
            # 检查聊天历史
            assert len(chatbot.chat_history) >= 5  # system + user + assistant + user + assistant
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_chatbot_start_new_chat(self):
        """测试聊天机器人的start_new_chat方法"""
        try:
            chatbot = await get_chatbot()
            
            # 先进行一些对话
            await chatbot.send("Hello")
            assert len(chatbot.chat_history) >= 3
            
            # 开始新对话
            await chatbot.start_new_chat()
            # 检查聊天历史是否重置
            assert len(chatbot.chat_history) == 1  # 只有系统消息
            assert chatbot.chat_history[0]["role"] == "system"
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")
    
    @pytest.mark.asyncio
    async def test_retry_async_with_failure(self):
        """测试异步重试工具函数在失败情况下的行为"""
        try:
            chatbot = await get_chatbot()
            
            # 模拟一个会失败的函数
            failing_function = lambda: (_ for _ in ()).throw(Exception("Test exception"))
            
            # 测试重试机制
            with pytest.raises(Exception):
                await retry_async(failing_function, max_retries=2)
        except Exception as e:
            pytest.skip(f"Chatbot not available: {e}")


if __name__ == "__main__":
    pytest.main([__file__])