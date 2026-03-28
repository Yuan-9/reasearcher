# -*- coding: utf-8 -*-

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock

# 导入所有ChatBot类
from models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from models.Chatbots.openai_chatbot import OpenAIChatBot
from models.Chatbots.ollama_chatbot import OllamaChatBot
from models.Chatbots.mock_chatbot import MockChatBot


class TestAsyncMethods:
    """专门测试所有ChatBot的异步方法"""
    
    @pytest.mark.asyncio
    async def test_mock_chatbot_async_methods(self):
        """测试MockChatBot的异步方法"""
        chatbot = MockChatBot()
        
        # 测试send
        response = await chatbot.send("Hello")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single
        response = await chatbot.send_single("Single message")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试start_new_chat
        await chatbot.start_new_chat()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
        assert chatbot.chat_history[0]["role"] == "system"
    
    @patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.volcengine_chatbot.OpenAI')
    @pytest.mark.asyncio
    async def test_volcengine_chatbot_async_methods(self, mock_sync_client, mock_async_client):
        """测试VolcEngineChatBot的异步方法"""
        # 模拟API密钥
        with patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            # 模拟API响应
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "VolcEngine async response"
            
            # 设置异步客户端的返回值
            mock_async_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
            
            chatbot = VolcEngineChatBot()
            
            # 测试send
            response = await chatbot.send("Test question")
            assert response == "VolcEngine async response"
            assert len(chatbot.chat_history) == 3  # system + user + assistant
            
            # 测试send_single
            # 先添加一些历史记录
            await chatbot.send("First message")
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            
            # send_single应该清除历史，然后只保留当前对话
            response = await chatbot.send_single("Single message")
            assert response == "VolcEngine async response"  # 使用相同的模拟响应
            assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
            
            # 测试start_new_chat
            await chatbot.send("First message")  # 添加历史
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            await chatbot.start_new_chat()
            assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    @patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.openai_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.openai_chatbot.OpenAI')
    @pytest.mark.asyncio
    async def test_openai_chatbot_async_methods(self, mock_sync_client, mock_async_client):
        """测试OpenAIChatBot的异步方法"""
        # 模拟API响应
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "OpenAI async response"
        
        # 设置异步客户端的返回值
        mock_async_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
        
        chatbot = OpenAIChatBot(api_key="test_api_key")
        
        # 测试send
        response = await chatbot.send("Test question")
        assert response == "OpenAI async response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single
        # 先添加一些历史记录
        await chatbot.send("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single应该清除历史，然后只保留当前对话
        response = await chatbot.send_single("Single message")
        assert response == "OpenAI async response"  # 使用相同的模拟响应
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试start_new_chat
        await chatbot.send("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        await chatbot.start_new_chat()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    @patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True)
    @patch('models.Chatbots.ollama_chatbot.AsyncClient')
    @patch('models.Chatbots.ollama_chatbot.Client')
    @pytest.mark.asyncio
    async def test_ollama_chatbot_async_methods(self, mock_sync_client, mock_async_client):
        """测试OllamaChatBot的异步方法"""
        # 模拟API响应
        mock_response = {'message': {'content': 'Ollama async response'}}
        
        # 设置异步客户端的返回值
        mock_async_client.return_value.chat = AsyncMock(return_value=mock_response)
        
        chatbot = OllamaChatBot()
        
        # 测试send
        response = await chatbot.send("Test question")
        assert response == "Ollama async response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single
        # 先添加一些历史记录
        await chatbot.send("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single应该清除历史，然后只保留当前对话
        response = await chatbot.send_single("Single message")
        assert response == "Ollama async response"  # 使用相同的模拟响应
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试start_new_chat
        await chatbot.send("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        await chatbot.start_new_chat()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    @pytest.mark.asyncio
    async def test_async_methods_consistency(self):
        """测试所有ChatBot的异步方法行为一致性"""
        # 创建MockChatBot实例
        mock_chatbot = MockChatBot()
        
        # 测试初始状态
        assert len(mock_chatbot.chat_history) == 1  # 只有系统消息
        assert mock_chatbot.chat_history[0]["role"] == "system"
        
        # 测试send添加历史
        response1 = await mock_chatbot.send("Question 1")
        assert isinstance(response1, str)
        assert len(mock_chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send继续添加历史
        response2 = await mock_chatbot.send("Question 2")
        assert isinstance(response2, str)
        assert len(mock_chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # 测试send_single清除历史
        response3 = await mock_chatbot.send_single("Single question")
        assert isinstance(response3, str)
        assert len(mock_chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试start_new_chat清除所有历史
        await mock_chatbot.start_new_chat()
        assert len(mock_chatbot.chat_history) == 1  # 只有系统消息
        assert mock_chatbot.chat_history[0]["role"] == "system"


if __name__ == "__main__":
    pytest.main([__file__])