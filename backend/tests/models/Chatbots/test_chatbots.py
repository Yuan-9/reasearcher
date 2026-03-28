# -*- coding: utf-8 -*-

import pytest
import asyncio
from unittest.mock import Mock, patch

# 导入所有ChatBot类
from models.Chatbots.base_chatbot import BaseChatBot
from models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from models.Chatbots.openai_chatbot import OpenAIChatBot
from models.Chatbots.ollama_chatbot import OllamaChatBot
from models.Chatbots.mock_chatbot import MockChatBot


class TestBaseChatBot:
    """测试BaseChatBot基类"""
    
    def test_base_chatbot_is_abstract(self):
        """测试BaseChatBot是抽象类，不能直接实例化"""
        with pytest.raises(TypeError):
            BaseChatBot()


class TestMockChatBot:
    """测试MockChatBot实现"""
    
    def test_init(self):
        """测试初始化"""
        chatbot = MockChatBot()
        assert chatbot.system_message == "You are a helpful assistant."
        assert chatbot.chat_history[0]["role"] == "system"
        assert chatbot.chat_history[0]["content"] == "You are a helpful assistant."
    
    def test_send_sync(self):
        """测试同步发送消息"""
        chatbot = MockChatBot()
        response = chatbot.send_sync("Hello")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
    
    def test_send_single_sync(self):
        """测试同步发送单个消息"""
        chatbot = MockChatBot()
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 3
        
        # 发送单个消息应该清除历史
        response = chatbot.send_single_sync("Second message")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
    
    def test_start_new_chat_sync(self):
        """测试同步开始新对话"""
        chatbot = MockChatBot()
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 3
        
        # 开始新对话应该清除历史
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
        assert chatbot.chat_history[0]["role"] == "system"
    
    @pytest.mark.asyncio
    async def test_send_async(self):
        """测试异步发送消息"""
        chatbot = MockChatBot()
        response = await chatbot.send("Hello")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
    
    @pytest.mark.asyncio
    async def test_send_single_async(self):
        """测试异步发送单个消息"""
        chatbot = MockChatBot()
        # 先添加一些历史记录
        await chatbot.send("First message")
        assert len(chatbot.chat_history) == 3
        
        # 发送单个消息应该清除历史
        response = await chatbot.send_single("Second message")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
    
    @pytest.mark.asyncio
    async def test_start_new_chat_async(self):
        """测试异步开始新对话"""
        chatbot = MockChatBot()
        # 先添加一些历史记录
        await chatbot.send("First message")
        assert len(chatbot.chat_history) == 3
        
        # 开始新对话应该清除历史
        await chatbot.start_new_chat()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
        assert chatbot.chat_history[0]["role"] == "system"
    
    def test_predefined_responses(self):
        """测试预定义响应"""
        predefined = {"hello": "Hi there!", "bye": "Goodbye!"}
        chatbot = MockChatBot(predefined_responses=predefined)
        
        response = chatbot.send_sync("hello")
        assert response == "Hi there!"
        
        response = chatbot.send_sync("bye")
        assert response == "Goodbye!"
    
    def test_list_responses(self):
        """测试列表响应"""
        responses = ["Response 1", "Response 2", "Response 3"]
        chatbot = MockChatBot(predefined_responses=responses)
        
        # 应该按顺序返回响应
        assert chatbot.send_sync("Question") == "Response 1"
        assert chatbot.send_sync("Question") == "Response 2"
        assert chatbot.send_sync("Question") == "Response 3"
        assert chatbot.send_sync("Question") == "Response 1"  # 循环
    
    def test_custom_response_func(self):
        """测试自定义响应函数"""
        def custom_func(question):
            return f"Custom response to: {question}"
        
        chatbot = MockChatBot(response_func=custom_func)
        response = chatbot.send_sync("Test question")
        assert response == "Custom response to: Test question"


class TestVolcEngineChatBot:
    """测试VolcEngineChatBot实现"""
    
    @patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.volcengine_chatbot.OpenAI')
    def test_init(self, mock_sync_client, mock_async_client):
        """测试初始化"""
        # 模拟API密钥
        with patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            chatbot = VolcEngineChatBot()
            assert chatbot.system_message == "You are a helpful assistant."
            assert chatbot.api_key == "test_api_key"
            assert chatbot.model == "deepseek-v3-1-terminus"
            mock_async_client.assert_called_once()
            mock_sync_client.assert_called_once()
    
    @patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.volcengine_chatbot.OpenAI')
    def test_sync_methods(self, mock_sync_client, mock_async_client):
        """测试同步方法"""
        # 模拟API密钥
        with patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            # 模拟API响应
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Test response"
            mock_sync_client.return_value.chat.completions.create.return_value = mock_response
            
            chatbot = VolcEngineChatBot()
            
            # 测试同步发送
            response = chatbot.send_sync("Test question")
            assert response == "Test response"
            
            # 测试同步单个发送
            # 先添加一些历史记录
            chatbot.send_sync("First message")
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            
            # send_single_sync应该清除历史，然后只保留当前对话
            response = chatbot.send_single_sync("Second message")
            assert response == "Test response"
            assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
            
            # 测试同步开始新对话
            chatbot.send_sync("First message")  # 添加历史
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            chatbot.start_new_chat_sync()
            assert len(chatbot.chat_history) == 1


class TestOpenAIChatBot:
    """测试OpenAIChatBot实现"""
    
    @patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.openai_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.openai_chatbot.OpenAI')
    def test_init(self, mock_sync_client, mock_async_client):
        """测试初始化"""
        chatbot = OpenAIChatBot(api_key="test_api_key")
        assert chatbot.system_message == "You are a helpful assistant."
        assert chatbot.api_key == "test_api_key"
        assert chatbot.model == "gpt-3.5-turbo"
        mock_async_client.assert_called_once()
        mock_sync_client.assert_called_once()
    
    @patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.openai_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.openai_chatbot.OpenAI')
    def test_sync_methods(self, mock_sync_client, mock_async_client):
        """测试同步方法"""
        # 模拟API响应
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        mock_sync_client.return_value.chat.completions.create.return_value = mock_response
        
        chatbot = OpenAIChatBot(api_key="test_api_key")
        
        # 测试同步发送
        response = chatbot.send_sync("Test question")
        assert response == "Test response"
        
        # 测试同步单个发送
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single_sync应该清除历史，然后只保留当前对话
        response = chatbot.send_single_sync("Second message")
        assert response == "Test response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试同步开始新对话
        chatbot.send_sync("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1


class TestOllamaChatBot:
    """测试OllamaChatBot实现"""
    
    @patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True)
    @patch('models.Chatbots.ollama_chatbot.AsyncClient')
    @patch('models.Chatbots.ollama_chatbot.Client')
    def test_init(self, mock_sync_client, mock_async_client):
        """测试初始化"""
        chatbot = OllamaChatBot()
        assert chatbot.system_message == "You are a helpful assistant."
        assert chatbot.model == "llama3.1:8b"
        mock_async_client.assert_called_once()
        mock_sync_client.assert_called_once()
    
    @patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True)
    @patch('models.Chatbots.ollama_chatbot.AsyncClient')
    @patch('models.Chatbots.ollama_chatbot.Client')
    def test_sync_methods(self, mock_sync_client, mock_async_client):
        """测试同步方法"""
        # 模拟API响应
        mock_response = {'message': {'content': 'Test response'}}
        mock_sync_client.return_value.chat.return_value = mock_response
        
        chatbot = OllamaChatBot()
        
        # 测试同步发送
        response = chatbot.send_sync("Test question")
        assert response == "Test response"
        
        # 测试同步单个发送
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single_sync应该清除历史，然后只保留当前对话
        response = chatbot.send_single_sync("Second message")
        assert response == "Test response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试同步开始新对话
        chatbot.send_sync("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1


class TestAllChatBots:
    """测试所有ChatBot的一致性"""
    
    def test_all_chatbots_implement_sync_methods(self):
        """测试所有ChatBot都实现了同步方法"""
        # MockChatBot
        mock_chatbot = MockChatBot()
        assert hasattr(mock_chatbot, 'send_sync')
        assert hasattr(mock_chatbot, 'send_single_sync')
        assert hasattr(mock_chatbot, 'start_new_chat_sync')
        
        # VolcEngineChatBot (需要模拟依赖)
        with patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True), \
             patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI'), \
             patch('models.Chatbots.volcengine_chatbot.OpenAI'), \
             patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            volc_chatbot = VolcEngineChatBot()
            assert hasattr(volc_chatbot, 'send_sync')
            assert hasattr(volc_chatbot, 'send_single_sync')
            assert hasattr(volc_chatbot, 'start_new_chat_sync')
        
        # OpenAIChatBot
        with patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True), \
             patch('models.Chatbots.openai_chatbot.AsyncOpenAI'), \
             patch('models.Chatbots.openai_chatbot.OpenAI'):
            openai_chatbot = OpenAIChatBot(api_key="test_api_key")
            assert hasattr(openai_chatbot, 'send_sync')
            assert hasattr(openai_chatbot, 'send_single_sync')
            assert hasattr(openai_chatbot, 'start_new_chat_sync')
        
        # OllamaChatBot
        with patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True), \
             patch('models.Chatbots.ollama_chatbot.AsyncClient'), \
             patch('models.Chatbots.ollama_chatbot.Client'):
            ollama_chatbot = OllamaChatBot()
            assert hasattr(ollama_chatbot, 'send_sync')
            assert hasattr(ollama_chatbot, 'send_single_sync')
            assert hasattr(ollama_chatbot, 'start_new_chat_sync')
    
    def test_all_chatbots_implement_async_methods(self):
        """测试所有ChatBot都实现了异步方法"""
        # MockChatBot
        mock_chatbot = MockChatBot()
        assert hasattr(mock_chatbot, 'send')
        assert hasattr(mock_chatbot, 'send_single')
        assert hasattr(mock_chatbot, 'start_new_chat')
        
        # VolcEngineChatBot (需要模拟依赖)
        with patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True), \
             patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI'), \
             patch('models.Chatbots.volcengine_chatbot.OpenAI'), \
             patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            volc_chatbot = VolcEngineChatBot()
            assert hasattr(volc_chatbot, 'send')
            assert hasattr(volc_chatbot, 'send_single')
            assert hasattr(volc_chatbot, 'start_new_chat')
        
        # OpenAIChatBot
        with patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True), \
             patch('models.Chatbots.openai_chatbot.AsyncOpenAI'), \
             patch('models.Chatbots.openai_chatbot.OpenAI'):
            openai_chatbot = OpenAIChatBot(api_key="test_api_key")
            assert hasattr(openai_chatbot, 'send')
            assert hasattr(openai_chatbot, 'send_single')
            assert hasattr(openai_chatbot, 'start_new_chat')
        
        # OllamaChatBot
        with patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True), \
             patch('models.Chatbots.ollama_chatbot.AsyncClient'), \
             patch('models.Chatbots.ollama_chatbot.Client'):
            ollama_chatbot = OllamaChatBot()
            assert hasattr(ollama_chatbot, 'send')
            assert hasattr(ollama_chatbot, 'send_single')
            assert hasattr(ollama_chatbot, 'start_new_chat')


if __name__ == "__main__":
    pytest.main([__file__])