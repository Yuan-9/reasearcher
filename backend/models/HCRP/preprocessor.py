import json
import re
from typing import List, Dict, Any, Tuple, Optional


class HCRPPreprocessor:
    """
    HCRP模型数据预处理类，负责将原始数据转换为模型所需的格式
    """
    
    def __init__(self, relation_name_path: str):
        """
        初始化预处理器
        
        Args:
            relation_name_path: 关系名称映射文件路径
        """
        self.relation_name_path = relation_name_path
        self._load_relation_mapping()
    
    def _load_relation_mapping(self):
        """加载关系名称到ID的映射"""
        try:
            with open(self.relation_name_path, 'r', encoding='utf-8') as f:
                self.relation_name_to_id = json.load(f)
            
            # 创建名称到ID的映射（考虑列表情况）
            self.name_to_id = {}
            for rel_id, names in self.relation_name_to_id.items():
                if isinstance(names, list):
                    for name in names:
                        self.name_to_id[name] = rel_id
                elif isinstance(names, str):
                    self.name_to_id[names] = rel_id
        except (FileNotFoundError, json.JSONDecodeError):
            # 如果文件不存在或格式错误，初始化为空字典
            self.relation_name_to_id = {}
            self.name_to_id = {}
    
    def tokenize_sentence(self, sentence: str) -> List[str]:
        """
        简单的句子分词
        
        Args:
            sentence: 原始句子
            
        Returns:
            分词后的token列表
        """
        # 使用空格分词，并处理标点符号
        tokens = []
        for word in sentence.split():
            # 简单处理标点符号
            if word and word[-1] in '.,!?;:':
                tokens.append(word[:-1])
                tokens.append(word[-1])
            else:
                tokens.append(word)
        return tokens
    
    def find_entity_positions(self, sentence: str, entity_name: str) -> List[int]:
        """
        在句子中查找实体的位置
        
        Args:
            sentence: 原始句子
            entity_name: 实体名称
            
        Returns:
            实体位置的列表（可能有多个匹配）
        """
        positions = []
        tokens = self.tokenize_sentence(sentence)
        
        # 简单匹配实体名称
        for i in range(len(tokens)):
            if tokens[i].lower() == entity_name.lower():
                positions.append(i)
        
        return positions
    
    def preprocess_entity(self, sentence: str, entity_info: Dict[str, Any]) -> Tuple[int, int]:
        """
        预处理实体信息，返回实体在token序列中的位置
        
        Args:
            sentence: 原始句子
            entity_info: 实体信息，包含name和可选的start、end位置
            
        Returns:
            实体的起始和结束位置
        """
        tokens = self.tokenize_sentence(sentence)
        
        # 如果已经提供了位置信息，直接使用
        if 'start' in entity_info and 'end' in entity_info:
            return entity_info['start'], entity_info['end']
        
        # 否则，尝试在句子中查找实体
        entity_name = entity_info['name']
        positions = self.find_entity_positions(sentence, entity_name)
        
        if positions:
            # 使用第一个匹配的位置
            start = positions[0]
            end = start
            return start, end
        
        # 如果找不到实体，返回-1
        return -1, -1
    
    def create_position_markers(self, tokens: List[str], entity1_pos: Tuple[int, int], 
                               entity2_pos: Tuple[int, int]) -> List[int]:
        """
        创建位置标记数组
        
        Args:
            tokens: token列表
            entity1_pos: 第一个实体的位置
            entity2_pos: 第二个实体的位置
            
        Returns:
            位置标记数组，0表示非实体，1表示第一个实体，2表示第二个实体
        """
        pos = [0] * len(tokens)
        
        # 标记第一个实体
        if entity1_pos[0] >= 0 and entity1_pos[1] >= 0:
            for i in range(entity1_pos[0], min(entity1_pos[1] + 1, len(tokens))):
                if 0 <= i < len(tokens):
                    pos[i] = 1
        
        # 标记第二个实体
        if entity2_pos[0] >= 0 and entity2_pos[1] >= 0:
            for i in range(entity2_pos[0], min(entity2_pos[1] + 1, len(tokens))):
                if 0 <= i < len(tokens):
                    pos[i] = 2
        
        return pos
    
    def preprocess_sentence(self, sentence: str, entity1: Dict[str, Any], 
                           entity2: Dict[str, Any]) -> Tuple[List[str], List[int]]:
        """
        预处理句子，返回token列表和位置标记
        
        Args:
            sentence: 原始句子
            entity1: 第一个实体信息
            entity2: 第二个实体信息
            
        Returns:
            tokens: 分词后的token列表
            pos: 位置标记数组
        """
        # 分词
        tokens = self.tokenize_sentence(sentence)
        
        # 获取实体位置
        entity1_pos = self.preprocess_entity(sentence, entity1)
        entity2_pos = self.preprocess_entity(sentence, entity2)
        
        # 创建位置标记
        pos = self.create_position_markers(tokens, entity1_pos, entity2_pos)
        
        return tokens, pos
    
    def preprocess_example(self, example: Dict[str, Any]) -> Tuple[List[str], List[int]]:
        """
        预处理单个样例
        
        Args:
            example: 样例数据
            
        Returns:
            tokens: 分词后的token列表
            pos: 位置标记数组
        """
        return self.preprocess_sentence(
            example['sentence'],
            example['entity1'],
            example['entity2']
        )
    
    def preprocess_examples(self, examples: Dict[str, List[Dict]]) -> Tuple[List[List[str]], List[List[int]], List[int]]:
        """
        预处理所有样例
        
        Args:
            examples: 每个关系的样例数据
            
        Returns:
            all_tokens: 所有样例的token列表
            all_pos: 所有样例的位置标记列表
            all_labels: 所有样例的标签列表
        """
        all_tokens = []
        all_pos = []
        all_labels = []
        
        for rel_idx, (rel_name, rel_examples) in enumerate(examples.items()):
            for example in rel_examples:
                tokens, pos = self.preprocess_example(example)
                all_tokens.append(tokens)
                all_pos.append(pos)
                all_labels.append(rel_idx)
        
        return all_tokens, all_pos, all_labels
    
    def relation_name_to_id_method(self, relation_name: str) -> str:
        """
        将关系名称转换为ID
        
        Args:
            relation_name: 关系名称
            
        Returns:
            关系ID
        """
        # 直接返回关系名称作为ID，不再依赖预定义映射
        # 这样可以支持任意关系类型，不受预定义关系列表限制
        return relation_name
    
    def get_relation_id_for_candidates(self, candidate_relations: List[str]) -> List[str]:
        """
        获取候选关系对应的ID列表
        
        Args:
            candidate_relations: 候选关系名称列表
            
        Returns:
            关系ID列表
        """
        # 直接返回关系名称列表，不再转换为预定义ID
        return candidate_relations
    
    def get_available_relations(self) -> Dict[str, List[str]]:
        """
        获取所有可用的关系
        
        Returns:
            关系ID到关系名称列表的映射
        """
        # 返回预定义的关系映射，但不再限制只能使用这些关系
        return self.relation_name_to_id