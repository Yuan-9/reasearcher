# -*- coding: utf-8 -*-

import json
import asyncio
import re
from typing import Dict, List, Any, Optional, Union
import os
from loguru import logger
from backend.models.Chatbots import BaseChatBot, OpenAIChatBot, OllamaChatBot, MockChatBot, VolcEngineChatBot, ZhiPuChatBot


class WaydownWrapper:
    """
    Waydown模块的核心封装类，提供n-way-k-shot到m-way-k-shot的转换功能
    """
    _pid_map_cache = None
    def __init__(self, 
                 chatbot_type: str = "volcengine",
                 chatbot_config: Optional[Dict[str, Any]] = None,
                 system_message: str = "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2023-09\nCurrent date: [2024-09-15]",
                 ask_message: str = '''In this sentence: \"{}\", What is the relationship between \"{}\" and \"{}\"?
Select the relationship type you think is most likely from this list: \"{}\".
Your answer should only be a json list containing the key "relation", for example: {{"relation":<first possible type>}}\n''',
                 answer_message: str = """{{"relation":{}}}\n""",
                 m: int = 2,
                 use_few_shot: bool = True,
                 is_zero_shot: bool = False):
        """
        初始化WaydownWrapper
        
        Args:
            chatbot_type: ChatBot类型，可选值为"openai"、"ollama"或"mock"
            chatbot_config: ChatBot配置参数
            system_message: 系统消息
            ask_message: 询问消息模板
            answer_message: 答案消息模板
            m: 转换后的关系数量
            use_few_shot: 是否使用few-shot示例
            is_zero_shot: 是否为零样本模式
        """
        self.system_message = system_message
        self.ask_message = ask_message
        self.answer_message = answer_message
        self.m = m
        self.use_few_shot = use_few_shot
        self.is_zero_shot = is_zero_shot
        
        # 初始化ChatBot
        self.chatbot = self._create_chatbot(chatbot_type, chatbot_config or {})
        
        # 加载关系映射（如果存在）
        self.pid_map = {}
        self.pid_back = {}
        self._load_relation_mappings()
    
    def _create_chatbot(self, chatbot_type: str, config: Dict[str, Any]) -> BaseChatBot:
        """
        创建ChatBot实例
        
        Args:
            chatbot_type: ChatBot类型
            config: ChatBot配置
            
        Returns:
            ChatBot实例
        """
        if chatbot_type.lower() == "openai":
            return OpenAIChatBot(
                system_message=self.system_message,
                api_key=config.get("api_key"),
                model=config.get("model", "gpt-3.5-turbo"),
                proxy_url=config.get("proxy_url"),
                base_url=config.get("base_url")
            )
        elif chatbot_type.lower() == "ollama":
            return OllamaChatBot(
                system_message=self.system_message,
                model=config.get("model", "llama3.1:8b"),
                proxy_url=config.get("proxy_url")
            )
        elif chatbot_type.lower() == "volcengine":
            return VolcEngineChatBot(
                system_message=self.system_message,
                api_key=config.get("api_key"),
                model=config.get("model", "deepseek-v3-1-terminus"),
                base_url=config.get("base_url", "https://ark.cn-beijing.volces.com/api/v3"),
                proxy_url=config.get("proxy_url")
            )
        elif chatbot_type.lower() == "zhipu":
            return ZhiPuChatBot(
                system_message=self.system_message,
                api_key=config.get("api_key"),
                model=config.get("model", "glm-4-flash"),
                base_url=config.get("base_url", "https://open.bigmodel.cn/api/paas/v4/"),
                proxy_url=config.get("proxy_url")
            )
        elif chatbot_type.lower() == "mock":
            return MockChatBot(
                system_message=self.system_message,
                response_func=config.get("response_func"),
                predefined_responses=config.get("predefined_responses")
            )
        else:
            raise ValueError(f"Unsupported chatbot type: {chatbot_type}")
    
    def _load_relation_mappings(self):
        """
        加载关系映射文件
        """
        # 检查缓存
        if WaydownWrapper._pid_map_cache is not None:
            self.pid_map = WaydownWrapper._pid_map_cache
            self.pid_back = WaydownWrapper._pid_back_cache
            return

        # 尝试加载pid2name.json文件
        pid2name_path = os.path.join(os.path.dirname(__file__), 'pid2name.json')
        if os.path.exists(pid2name_path):
            try:
                with open(pid2name_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.pid_map = {k: v[0] for k, v in data.items()}
                self.pid_back = {v[0]: k for k, v in data.items()}
                
                # 更新缓存
                WaydownWrapper._pid_map_cache = self.pid_map
                WaydownWrapper._pid_back_cache = self.pid_back
            except Exception as e:
                print(f"Error loading relation mappings: {e}")
    
    async def convert_n_to_m(self, 
                             episode: Dict[str, Any], 
                             is_pubmed: bool = True) -> Dict[str, Any]:
        """
        将单个episode从n-way-k-shot转换为m-way-k-shot
        
        Args:
            episode: 输入的episode数据
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            转换后的episode数据
        """
        meta_train = episode['meta_train']
        meta_test = episode['meta_test']

        # 获取关系列表
        type_list = episode['relation']
        if not is_pubmed:
            type_list = [self.pid_map.get(item, item) for item in type_list]

        type_list_origin = type_list.copy()  # 保存原始关系列表
        
        # 提取测试数据中的信息
        tokens = meta_test['tokens']
        h = meta_test['h'][0] if isinstance(meta_test['h'][0], list) else meta_test['h'][0]
        t = meta_test['t'][0] if isinstance(meta_test['t'][0], list) else meta_test['t'][0]
        sentence = ' '.join(tokens)
        
        # 初始化返回数据结构
        back_map = []
        ret_relations = []
        ret_train = []
        
        # M次迭代预测
        for i in range(self.m):
            question = ""
            k = 1
            
            # 如果使用few-shot且不是零样本模式，添加训练示例
            if self.use_few_shot and not self.is_zero_shot:
                for j in range(len(type_list)):
                    # 检查meta_train[j]是否存在且不为空
                    if j < len(meta_train) and meta_train[j]:
                        for instance in meta_train[j]:
                            try:
                                # 检查必要的键是否存在
                                if 'tokens' in instance and 'h' in instance and 't' in instance:
                                    tokens_train = instance['tokens']
                                    h_train = instance['h'][0] if isinstance(instance['h'][0], list) else instance['h'][0]
                                    t_train = instance['t'][0] if isinstance(instance['t'][0], list) else instance['t'][0]
                                    sentence_train = ' '.join(tokens_train)
                                    
                                    question += f"{k}:\n"
                                    question += self.ask_message.format(sentence_train, h_train, t_train, str(type_list))
                                    question += self.answer_message.format(type_list[j])
                                    k += 1
                                else:
                                    print(f"Warning: Instance missing required keys in meta_train[{j}]")
                            except (KeyError, IndexError, TypeError) as e:
                                print(f"Warning: Error processing instance in meta_train[{j}]: {e}")
                                continue
                    else:
                        print(f"Warning: meta_train[{j}] is empty or does not exist")
            
            # 添加当前测试样本的问题
            if not self.is_zero_shot:
                question += f"{k}:\n"
            question += self.ask_message.format(sentence, h, t, str(type_list))
            
            try:
                # 发送问题并获取回答，添加超时机制（10秒）
                answer = await asyncio.wait_for(
                    self.chatbot.send_single(question),
                    timeout=10.0
                )
            except asyncio.TimeoutError:
                print(f"Timeout occurred in iteration {i}: LLM call took too long")
                continue
            except Exception as e:
                print(f"An error occurred in iteration {i}: {e}")
                continue
            
            # 解析回答
            predicted_relation = self._parse_single_relation(answer)
            if not predicted_relation:
                continue
            
            # 验证和更新
            for rel_idx in range(len(type_list_origin)):
                if (predicted_relation in type_list and 
                    type_list_origin[rel_idx] == predicted_relation):
                    
                    # 找到匹配的关系
                    back_map.append(rel_idx)
                    type_list.remove(predicted_relation)  # 从候选列表中移除
                    
                    # 处理ID映射
                    if not is_pubmed:
                        predicted_relation = self.pid_back.get(predicted_relation, predicted_relation)
                    
                    ret_relations.append(predicted_relation)
                    ret_train.append(meta_train[rel_idx])
                    break
        
        # 处理非PubMed格式的关系列表
        if not is_pubmed:
            type_list_origin = [self.pid_back.get(item, item) for item in type_list_origin]
        
        # 如果没有找到足够的关系，随机添加
        is_random = False
        actual_m = min(self.m, len(meta_train))
        
        while len(ret_relations) < actual_m:
            is_random = True
            for i in range(len(type_list_origin)):
                if type_list_origin[i] not in ret_relations:
                    # 检查索引是否在有效范围内
                    if i < len(meta_train):
                        back_map.append(i)
                        ret_relations.append(type_list_origin[i])
                        ret_train.append(meta_train[i])
                        break
        
        if is_random:
            print("Random")
        
        return {
            'meta_test': meta_test,
            'relation': ret_relations[:actual_m],
            'meta_train': ret_train[:actual_m],
            'back_map': back_map[:actual_m]
        }
    
    async def convert_n_to_m_simple(self, 
                                   episode: Dict[str, Any], 
                                   is_pubmed: bool = True) -> Dict[str, Any]:
        """
        简化的转换方法，不使用few-shot示例，单次LLM调用
        
        Args:
            episode: 输入的episode数据
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            转换后的episode数据
        """
        meta_train = episode['meta_train']
        meta_test = episode['meta_test']
        
        # 获取关系列表
        type_list = episode['relation']
        if not is_pubmed:
            type_list = [self.pid_map.get(item, item) for item in type_list]
        
        # 提取测试数据中的信息
        tokens = meta_test['tokens']
        h = meta_test['h'][0] if isinstance(meta_test['h'][0], list) else meta_test['h'][0]
        t = meta_test['t'][0] if isinstance(meta_test['t'][0], list) else meta_test['t'][0]
        sentence = ' '.join(tokens)
        
        # 使用旧的5关系模板构建问题
        old_ask_message = '''In this sentence: "{}", What is the relationship between "{}" and "{}"?
Select the {} relationship types you think are most likely answer from this list: "{}", sorting them from most likely to least likely.
Your answer should only be a json list containing the keys "relation1" to "relation{}", for example: {{"relation1":<first possible type>, "relation2":<second possible type>,……}}'''
        
        question = old_ask_message.format(sentence, h, t, self.m, str(type_list), self.m)
        
        try:
            # 发送问题并获取回答
            answer = await self.chatbot.send_single(question)
        except Exception as e:
            print(f"An error occurred: {e}")
            # 返回原始数据的前m个关系
            return self._fallback_conversion(episode, is_pubmed)
        
        # 解析回答
        maybe_relations = self._parse_answer(answer)
        
        # 构建返回数据
        back_map = []
        ret_relations = []
        ret_train = []
        
        # 根据回答中的关系构建返回数据
        for rel in maybe_relations[:self.m]:
            for i, type_item in enumerate(type_list):
                if type_item == rel and i < len(meta_train):
                    back_map.append(i)
                    if not is_pubmed:
                        rel = self.pid_back.get(rel, rel)
                    ret_relations.append(rel)
                    ret_train.append(meta_train[i])
                    break
        
        # 如果没有找到足够的关系，随机添加
        if not is_pubmed:
            type_list = [self.pid_back.get(item, item) for item in type_list]
        
        # 确保不超过meta_train的长度
        actual_m = min(self.m, len(meta_train))
        
        while len(ret_relations) < actual_m:
            for i, type_item in enumerate(type_list):
                if type_item not in ret_relations and i < len(meta_train):
                    back_map.append(i)
                    ret_relations.append(type_item)
                    ret_train.append(meta_train[i])
                    break
            if len(ret_relations) >= actual_m:
                break
        
        return {
            'meta_test': meta_test,
            'relation': ret_relations[:actual_m],
            'meta_train': ret_train[:actual_m],
            'back_map': back_map[:actual_m]
        }
    
    def _parse_single_relation(self, answer: str) -> Optional[str]:
        """
        解析ChatBot的回答，提取单个关系
        
        Args:
            answer: ChatBot的回答
            
        Returns:
            单个关系字符串，如果解析失败返回None
        """
        # 使用正则表达式提取花括号内的内容
        match = re.search(r'\{.*\}', answer)
        if match:
            json_string = match.group(0)
            try:
                parsed_json = json.loads(json_string)
                if 'relation' in parsed_json:
                    return parsed_json['relation']
            except json.JSONDecodeError:
                print("Error parsing JSON from answer")
        else:
            # 如果没有找到JSON格式，尝试其他解析方式
            try:
                # 尝试解析为JSON
                parsed = json.loads(answer)
                if isinstance(parsed, dict) and 'relation' in parsed:
                    return parsed['relation']
                elif isinstance(parsed, str):
                    return parsed.strip()
            except json.JSONDecodeError:
                # 如果不是JSON格式，返回整个答案的清理版本
                return answer.strip()
        
        return None
    
    def _parse_answer(self, answer: str) -> List[str]:
        """
        解析ChatBot的回答，提取关系列表（兼容旧版本）
        
        Args:
            answer: ChatBot的回答
            
        Returns:
            关系列表
        """
        maybe_relations = []
        
        # 使用正则表达式提取花括号内的内容
        match = re.search(r'\{.*\}', answer)
        if match:
            json_string = match.group(0)
            try:
                parsed_json = json.loads(json_string)
                # 提取relation1到relation5（兼容旧模板）
                for i in range(1, 6):
                    key = f'relation{i}'
                    if key in parsed_json:
                        maybe_relations.append(parsed_json[key])
                # 如果没有relation1-5，尝试提取relation字段
                if not maybe_relations and 'relation' in parsed_json:
                    maybe_relations = [parsed_json['relation']]
            except json.JSONDecodeError:
                print("Error parsing JSON from answer")
        else:
            # 如果没有找到JSON格式，尝试直接从回答中提取关系
            # 假设MockChatBot返回的是关系列表
            try:
                # 尝试解析为JSON列表
                parsed_list = json.loads(answer)
                if isinstance(parsed_list, list):
                    maybe_relations = parsed_list
                # 如果是字典，尝试获取values
                elif isinstance(parsed_list, dict):
                    maybe_relations = list(parsed_list.values())
            except json.JSONDecodeError:
                # 如果不是JSON格式，尝试按逗号分割
                if ',' in answer:
                    maybe_relations = [rel.strip() for rel in answer.split(',')]
                else:
                    # 如果没有逗号，将整个答案作为一个关系
                    maybe_relations = [answer.strip()]
        
        return maybe_relations
    
    def _fallback_conversion(self, episode: Dict[str, Any], is_pubmed: bool) -> Dict[str, Any]:
        """
        当ChatBot调用失败时的回退转换方法
        
        Args:
            episode: 输入的episode数据
            is_pubmed: 是否为PubMed数据集
            
        Returns:
            转换后的episode数据
        """
        meta_train = episode['meta_train']
        meta_test = episode['meta_test']
        
        # 获取关系列表
        type_list = episode['relation']
        if not is_pubmed:
            type_list = [self.pid_back.get(item, item) for item in type_list]
        
        # 确保不超过meta_train的长度
        actual_m = min(self.m, len(meta_train))
        
        # 返回前actual_m个关系
        back_map = list(range(actual_m))
        ret_relations = type_list[:actual_m]
        ret_train = meta_train[:actual_m]
        
        return {
            'meta_test': meta_test,
            'relation': ret_relations,
            'meta_train': ret_train,
            'back_map': back_map
        }
    
    async def convert_batch(self, 
                           episodes: List[Dict[str, Any]], 
                           is_pubmed: bool = True,
                           max_concurrent: int = 10) -> List[Dict[str, Any]]:
        """
        批量转换episodes
        
        Args:
            episodes: 输入的episodes列表
            is_pubmed: 是否为PubMed数据集
            max_concurrent: 最大并发数
            
        Returns:
            转换后的episodes列表
        """
        # 创建信号量控制并发数
        sem = asyncio.Semaphore(max_concurrent)
        
        async def convert_with_semaphore(episode):
            async with sem:
                return await self.convert_n_to_m(episode, is_pubmed)
        
        # 并发处理所有episodes
        tasks = [convert_with_semaphore(episode) for episode in episodes]
        results = await asyncio.gather(*tasks)
        
        return results
    
    async def close_async(self):
        """
        异步关闭ChatBot资源
        """
        if hasattr(self, 'chatbot') and self.chatbot is not None:
            try:
                if hasattr(self.chatbot, 'close_async'):
                    await self.chatbot.close_async()
                elif hasattr(self.chatbot, 'close'):
                    self.chatbot.close()
                logger.info("WaydownWrapper的ChatBot已关闭")
            except Exception as e:
                print(f"关闭资源时出错 (非致命): {e}")
    
    def close(self):
        """
        关闭ChatBot资源
        """
        if hasattr(self, 'chatbot') and self.chatbot is not None:
            try:
                if hasattr(self.chatbot, 'close'):
                    self.chatbot.close()
                logger.info("WaydownWrapper的ChatBot已关闭")
            except Exception as e:
                print(f"关闭资源时出错 (非致命): {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()