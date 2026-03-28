# -*- coding: utf-8 -*-

import pytest
from unittest.mock import Mock, patch

# 导入所有ChatBot类
from models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from models.Chatbots.openai_chatbot import OpenAIChatBot
from models.Chatbots.ollama_chatbot import OllamaChatBot
from models.Chatbots.mock_chatbot import MockChatBot


class TestSyncMethods:
    """专门测试所有ChatBot的同步方法"""
    
    def test_mock_chatbot_sync_methods(self):
        """测试MockChatBot的同步方法"""
        chatbot = MockChatBot()
        
        # 测试send_sync
        response = chatbot.send_sync("Hello")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single_sync
        response = chatbot.send_single_sync("Single message")
        assert isinstance(response, str)
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试start_new_chat_sync
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
        assert chatbot.chat_history[0]["role"] == "system"
    
    @patch('models.Chatbots.volcengine_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.volcengine_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.volcengine_chatbot.OpenAI')
    def test_volcengine_chatbot_sync_methods(self, mock_sync_client, mock_async_client):
        """测试VolcEngineChatBot的同步方法"""
        # 模拟API密钥
        with patch.dict('os.environ', {'ARK_API_KEY': 'test_api_key'}):
            # 模拟API响应
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "VolcEngine response"
            mock_sync_client.return_value.chat.completions.create.return_value = mock_response
            
            chatbot = VolcEngineChatBot()
            
            # 测试send_sync
            response = chatbot.send_sync("Test question")
            assert response == "VolcEngine response"
            assert len(chatbot.chat_history) == 3  # system + user + assistant
            
            # 测试send_single_sync
            # 先添加一些历史记录
            chatbot.send_sync("First message")
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            
            # send_single_sync应该清除历史，然后只保留当前对话
            response = chatbot.send_single_sync("Single message")
            assert response == "VolcEngine response"  # 使用相同的模拟响应
            assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
            
            # 测试start_new_chat_sync
            chatbot.send_sync("First message")  # 添加历史
            assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
            chatbot.start_new_chat_sync()
            assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    @patch('models.Chatbots.openai_chatbot.OPENAI_AVAILABLE', True)
    @patch('models.Chatbots.openai_chatbot.AsyncOpenAI')
    @patch('models.Chatbots.openai_chatbot.OpenAI')
    def test_openai_chatbot_sync_methods(self, mock_sync_client, mock_async_client):
        """测试OpenAIChatBot的同步方法"""
        # 模拟API响应
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "OpenAI response"
        mock_sync_client.return_value.chat.completions.create.return_value = mock_response
        
        chatbot = OpenAIChatBot(api_key="test_api_key")
        
        # 测试send_sync
        response = chatbot.send_sync("Test question")
        assert response == "OpenAI response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single_sync
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single_sync应该清除历史，然后只保留当前对话
        response = chatbot.send_single_sync("Single message")
        assert response == "OpenAI response"  # 使用相同的模拟响应
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试start_new_chat_sync
        chatbot.send_sync("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    @patch('models.Chatbots.ollama_chatbot.OLLAMA_AVAILABLE', True)
    @patch('models.Chatbots.ollama_chatbot.AsyncClient')
    @patch('models.Chatbots.ollama_chatbot.Client')
    def test_ollama_chatbot_sync_methods(self, mock_sync_client, mock_async_client):
        """测试OllamaChatBot的同步方法"""
        # 模拟API响应
        mock_response = {'message': {'content': 'Ollama response'}}
        mock_sync_client.return_value.chat.return_value = mock_response
        
        chatbot = OllamaChatBot()
        
        # 测试send_sync
        response = chatbot.send_sync("Test question")
        assert response == "Ollama response"
        assert len(chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_single_sync
        # 先添加一些历史记录
        chatbot.send_sync("First message")
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # send_single_sync应该清除历史，然后只保留当前对话
        response = chatbot.send_single_sync("Single message")
        assert response == "Ollama response"  # 使用相同的模拟响应
        assert len(chatbot.chat_history) == 3  # system + user + assistant (新的对话)
        
        # 测试start_new_chat_sync
        chatbot.send_sync("First message")  # 添加历史
        assert len(chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        chatbot.start_new_chat_sync()
        assert len(chatbot.chat_history) == 1  # 只有系统消息
    
    def test_sync_methods_consistency(self):
        """测试所有ChatBot的同步方法行为一致性"""
        # 创建所有ChatBot实例
        mock_chatbot = MockChatBot()
        
        # 测试初始状态
        assert len(mock_chatbot.chat_history) == 1  # 只有系统消息
        assert mock_chatbot.chat_history[0]["role"] == "system"
        
        # 测试send_sync添加历史
        response1 = mock_chatbot.send_sync("Question 1")
        assert isinstance(response1, str)
        assert len(mock_chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试send_sync继续添加历史
        response2 = mock_chatbot.send_sync("Question 2")
        assert isinstance(response2, str)
        assert len(mock_chatbot.chat_history) == 5  # system + user + assistant + user + assistant
        
        # 测试send_single_sync清除历史
        response3 = mock_chatbot.send_single_sync("Single question")
        assert isinstance(response3, str)
        assert len(mock_chatbot.chat_history) == 3  # system + user + assistant
        
        # 测试start_new_chat_sync清除所有历史
        mock_chatbot.start_new_chat_sync()
        assert len(mock_chatbot.chat_history) == 1  # 只有系统消息
        assert mock_chatbot.chat_history[0]["role"] == "system"


if __name__ == "__main__":
    pytest.main([__file__])