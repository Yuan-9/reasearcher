import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger

from .fewshot_re_kit.sentence_encoder import BERTSentenceEncoder
from .models.hcrp import HCRP
from .fewshot_re_kit.framework import FewShotREModel
from .fewshot_re_kit.data_loader import FewRelDataset


class HCRPWrapper:
    """
    HCRP模型封装类，提供简单的关系抽取接口
    """
    
    def __init__(self, model_path: str, bert_path: str, relation_name_path: str, device: str = 'cuda'):
        """
        初始化HCRP模型
        
        Args:
            model_path: HCRP模型权重文件路径
            bert_path: BERT模型路径
            relation_name_path: 关系名称映射文件路径
            device: 计算设备
        """
        logger.info(f"开始初始化HCRP模型，设备选择: {device}")
        # 检查设备是否可用
        if device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA不可用，使用CPU")
            device = 'cpu'
        elif device == 'cuda':
            # 检查CUDA设备是否真的可用
            try:
                # 尝试创建一个小的张量并移动到GPU
                test_tensor = torch.tensor([1.0])
                test_tensor = test_tensor.cuda()
                # 检查GPU计算能力是否兼容
                capability = torch.cuda.get_device_capability(0)
                # 检查是否支持sm_120
                arch_list = torch.cuda.get_arch_list()
                # 检查当前GPU的计算能力是否在支持列表中
                sm_capability = f"sm_{capability[0]}{capability[1]}"
                if sm_capability not in arch_list:
                    logger.warning(f"GPU计算能力{sm_capability}不在PyTorch支持列表中")
                    logger.warning(f"支持的计算能力: {arch_list}")
                    logger.warning("回退到CPU设备")
                    device = 'cpu'
                    self.device = torch.device(device)
                else:
                    # 如果成功，使用指定的设备
                    self.device = torch.device(device)
                    logger.info(f"使用GPU设备: {torch.cuda.get_device_name(0)}")
            except RuntimeError as e:
                logger.warning(f"CUDA设备不可用 ({e})，使用CPU")
                device = 'cpu'
                self.device = torch.device(device)
        else:
            self.device = torch.device(device)
            
        logger.info(f"最终使用设备: {self.device}")
        
        self.model_path = model_path
        self.bert_path = bert_path
        self.relation_name_path = relation_name_path
        
        # 加载关系名称映射
        self._load_relation_mapping()
        
        # 初始化BERT编码器
        self.sentence_encoder = BERTSentenceEncoder(
            pretrain_path=bert_path,
            max_length=128,
            path=None
        )
        
        # 确保BERT模型在正确的设备上
        self.sentence_encoder.bert.to(self.device)
        
        # 初始化HCRP模型
        self.model = HCRP(
            sentence_encoder=self.sentence_encoder,
            hidden_size=768,  # BERT-base的隐藏层大小
            max_len=128  # 与BERTSentenceEncoder的max_length一致
        )
        
        # 加载预训练权重
        self._load_model()
        
    def _load_relation_mapping(self):
        """加载关系名称到ID的映射"""
        logger.info(f"加载关系名称映射文件: {self.relation_name_path}")
        with open(self.relation_name_path, 'r', encoding='utf-8') as f:
            self.relation_name_to_id = json.load(f)
        
        logger.info(f"成功加载关系映射，共包含 {len(self.relation_name_to_id)} 个关系")
        
        # 创建反向映射
        self.id_to_relation_name = {}
        for rel_id, names in self.relation_name_to_id.items():
            if isinstance(names, list) and len(names) > 0:
                # 使用第一个名称作为主要名称
                self.id_to_relation_name[rel_id] = names[0]
            elif isinstance(names, str):
                self.id_to_relation_name[rel_id] = names
            else:
                self.id_to_relation_name[rel_id] = rel_id
        
        logger.debug(f"创建了反向映射，共包含 {len(self.id_to_relation_name)} 个关系")
    
    def _load_model(self):
        """加载预训练模型权重"""
        logger.info(f"开始加载模型权重: {self.model_path}")
        if self.model_path is not None and os.path.exists(self.model_path):
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                logger.debug(f"成功读取模型检查点: {self.model_path}")
                
                # 尝试加载模型权重，处理可能的键不匹配问题
                try:
                    self.model.load_state_dict(checkpoint['state_dict'])
                    logger.info("成功加载完整模型权重")
                except RuntimeError as e:
                    if "Unexpected key(s) in state_dict" in str(e):
                        logger.warning(f"模型权重键不匹配，尝试部分加载: {e}")
                        # 尝试只加载匹配的键
                        model_dict = self.model.state_dict()
                        pretrained_dict = {k: v for k, v in checkpoint['state_dict'].items() if k in model_dict}
                        logger.debug(f"匹配到 {len(pretrained_dict)} / {len(model_dict)} 个权重键")
                        model_dict.update(pretrained_dict)
                        self.model.load_state_dict(model_dict)
                        logger.info("成功部分加载模型权重")
                    else:
                        raise
                
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"模型成功加载并设置为评估模式: {self.model_path}")
                
            except Exception as e:
                logger.error(f"无法加载模型权重 {self.model_path}: {e}")
                # 初始化一个随机权重的模型用于测试
                self.model.to(self.device)
                self.model.eval()
                logger.warning("使用随机权重模型进行测试")
        elif self.model_path is None:
            logger.warning("模型文件路径为None，跳过模型加载")
            # 初始化一个随机权重的模型用于测试
            self.model.to(self.device)
            self.model.eval()
            logger.warning("使用随机权重模型进行测试")
        else:
            logger.error(f"模型文件不存在: {self.model_path}，跳过模型加载")
            # 初始化一个随机权重的模型用于测试
            self.model.to(self.device)
            self.model.eval()
            logger.warning("使用随机权重模型进行测试")
    
    def _preprocess_sentence(self, sentence: str, entity1: Dict[str, Any], entity2: Dict[str, Any]) -> Tuple[List[str], List[int]]:
        """
        预处理句子，标记实体位置
        
        Args:
            sentence: 原始句子
            entity1: 第一个实体信息
            entity2: 第二个实体信息
            
        Returns:
            tokens: 分词后的token列表
            pos: 实体位置标记
        """
        # 简单的空格分词
        tokens = sentence.split()
        
        # 初始化位置标记
        pos = [0] * len(tokens)
        
        # 标记第一个实体
        if 'start' in entity1 and 'end' in entity1:
            for i in range(entity1['start'], min(entity1['end'] + 1, len(tokens))):
                if 0 <= i < len(tokens):
                    pos[i] = 1
        
        # 标记第二个实体
        if 'start' in entity2 and 'end' in entity2:
            for i in range(entity2['start'], min(entity2['end'] + 1, len(tokens))):
                if 0 <= i < len(tokens):
                    pos[i] = 2
        
        return tokens, pos
    
    def _prepare_support_set(self, examples: Dict[str, List[Dict]]) -> Tuple[List[List[str]], List[List[int]], List[int]]:
        """
        准备支持集数据
        
        Args:
            examples: 每个关系的样例数据
            
        Returns:
            support_tokens: 支持集token列表
            support_pos: 支持集位置标记列表
            support_labels: 支持集标签列表
        """
        support_tokens = []
        support_pos = []
        support_labels = []
        
        for rel_idx, (rel_name, rel_examples) in enumerate(examples.items()):
            for example in rel_examples:
                tokens, pos = self._preprocess_sentence(
                    example['sentence'],
                    example['entity1'],
                    example['entity2']
                )
                support_tokens.append(tokens)
                support_pos.append(pos)
                support_labels.append(rel_idx)
        
        return support_tokens, support_pos, support_labels
    
    def predict(self, sentence: str, candidate_relations: List[str], 
                examples: Dict[str, List[Dict]], entity1: Dict[str, Any], 
                entity2: Dict[str, Any]) -> Tuple[str, float]:
        """
        预测两个实体之间的关系
        
        Args:
            sentence: 待预测的句子
            candidate_relations: 候选关系名称列表
            examples: 每个关系的样例数据
            entity1: 第一个实体信息
            entity2: 第二个实体信息
            
        Returns:
            relation_name: 预测的关系名称
            confidence: 预测的置信度
        """
        logger.info(f"开始HCRP预测，句子: {sentence[:50]}...")
        logger.debug(f"实体1: {entity1}, 实体2: {entity2}")
        logger.debug(f"候选关系: {candidate_relations}")
        logger.debug(f"样例数量: {sum(len(exs) for exs in examples.values())}")
        
        # 预处理查询句子
        logger.info("预处理查询句子")
        query_tokens, query_pos = self._preprocess_sentence(sentence, entity1, entity2)
        logger.debug(f"查询句子分词结果: {len(query_tokens)} 个token")
        
        # 准备支持集
        logger.info("准备支持集数据")
        support_tokens, support_pos, support_labels = self._prepare_support_set(examples)
        logger.debug(f"支持集大小: {len(support_tokens)} 个样本")
        
        # 准备关系描述文本
        logger.info("准备关系描述文本")
        rel_text_tokens = []
        rel_text_pos = []
        for rel_name in candidate_relations:
            # 使用关系名称作为关系描述
            tokens, pos = self._preprocess_sentence(rel_name, {'name': rel_name, 'start': 0, 'end': 0}, {'name': '', 'start': -1, 'end': -1})
            rel_text_tokens.append(tokens)
            rel_text_pos.append(pos)
        logger.debug(f"关系描述数量: {len(rel_text_tokens)}")
        
        # 直接使用候选关系名称作为ID，不再依赖预定义映射
        candidate_rel_ids = candidate_relations
        
        # 创建批次数据 - 使用BERT编码器需要的格式
        # 处理支持集
        logger.info("创建批次数据 - 处理支持集")
        support_word = []
        support_pos1 = []
        support_pos2 = []
        support_mask = []
        
        for tokens, pos in zip(support_tokens, support_pos):
            # 找到实体位置
            pos1 = [i for i, p in enumerate(pos) if p == 1]
            pos2 = [i for i, p in enumerate(pos) if p == 2]
            
            # 确保实体位置不为空
            if not pos1:
                pos1 = [0]  # 默认位置
            if not pos2:
                pos2 = [1]  # 默认位置
            
            # 使用BERT编码器的tokenize方法
            indexed_tokens, pos1_idx, pos2_idx, mask = self.sentence_encoder.tokenize(tokens, pos1, pos2)
            support_word.append(indexed_tokens)
            support_pos1.append(pos1_idx)
            support_pos2.append(pos2_idx)
            support_mask.append(mask)
        
        # 处理查询
        logger.info("创建批次数据 - 处理查询")
        query_pos1 = [i for i, p in enumerate(query_pos) if p == 1]
        query_pos2 = [i for i, p in enumerate(query_pos) if p == 2]
        
        # 确保实体位置不为空
        if not query_pos1:
            query_pos1 = [0]  # 默认位置
        if not query_pos2:
            query_pos2 = [1]  # 默认位置
            
        try:
            query_word, query_pos1_idx, query_pos2_idx, query_mask = self.sentence_encoder.tokenize(query_tokens, query_pos1, query_pos2)
            logger.debug("查询句子BERT编码成功")
        except Exception as e:
            logger.error(f"处理查询句子时出错: {e}")
            # 使用默认值
            query_word = [0] * self.sentence_encoder.max_length
            query_pos1_idx = 0
            query_pos2_idx = 1
            query_mask = [0] * self.sentence_encoder.max_length
        
        # 处理关系描述
        logger.info("创建批次数据 - 处理关系描述")
        rel_word = []
        rel_mask = []
        for tokens in rel_text_tokens:
            # 关系描述没有实体位置，使用默认值
            try:
                indexed_tokens, mask = self.sentence_encoder.tokenize_name(" ".join(tokens))
                rel_word.append(indexed_tokens)
                rel_mask.append(mask)
                logger.debug("关系描述BERT编码成功")
            except Exception as e:
                logger.error(f"处理关系描述时出错: {e}")
                # 使用默认值
                indexed_tokens = [0] * self.sentence_encoder.max_length_name
                mask = [0] * self.sentence_encoder.max_length_name
                rel_word.append(indexed_tokens)
                rel_mask.append(mask)
        
        # 转换为PyTorch张量
        logger.info("转换为PyTorch张量")
        support = {
            'word': torch.tensor(support_word, dtype=torch.long).to(self.device),
            'pos1': torch.tensor(support_pos1, dtype=torch.long).to(self.device),
            'pos2': torch.tensor(support_pos2, dtype=torch.long).to(self.device),
            'mask': torch.tensor(support_mask, dtype=torch.long).to(self.device)
        }
        logger.debug(f"支持集张量形状: {support['word'].shape}")
        
        query = {
            'word': torch.tensor([query_word], dtype=torch.long).to(self.device),
            'pos1': torch.tensor([query_pos1_idx], dtype=torch.long).to(self.device),
            'pos2': torch.tensor([query_pos2_idx], dtype=torch.long).to(self.device),
            'mask': torch.tensor([query_mask], dtype=torch.long).to(self.device)
        }
        logger.debug(f"查询张量形状: {query['word'].shape}")
        
        rel_text = {
            'word': torch.tensor(rel_word, dtype=torch.long).to(self.device),
            'mask': torch.tensor(rel_mask, dtype=torch.long).to(self.device)
        }
        logger.debug(f"关系描述张量形状: {rel_text['word'].shape}")
        
        # 执行预测
        logger.info("开始执行模型预测")
        with torch.no_grad():
            # 计算实际的N和K值
            N = len(candidate_relations)  # 类别数
            total_support = len(support_tokens)  # 支持集总样本数
            
            # 确保N至少为1
            N = max(1, N)
            
            # 计算每个类别的样本数K
            if N > 0:
                K = max(1, total_support // N)
            else:
                K = 1
                
            total_Q = 1  # 查询样本数
            
            logger.info(f"模型参数: N={N}, K={K}, total_support={total_support}, total_Q={total_Q}")
            
            # 确保支持集样本数量与N*K匹配
            expected_support_size = N * K
            if total_support < expected_support_size:
                logger.warning(f"支持集样本不足，需要 {expected_support_size} 个，实际只有 {total_support} 个，将复制样本")
                # 如果支持集样本不足，复制一些样本
                while len(support_word) < expected_support_size:
                    # 复制第一个样本
                    support_word.append(support_word[0].clone())
                    support_pos1.append(support_pos1[0].clone())
                    support_pos2.append(support_pos2[0].clone())
                    support_mask.append(support_mask[0].clone())
                logger.debug(f"支持集扩展后大小: {len(support_word)}")
            elif total_support > expected_support_size:
                logger.warning(f"支持集样本过多，需要 {expected_support_size} 个，实际有 {total_support} 个，将截断")
                # 如果支持集样本过多，截断
                support_word = support_word[:expected_support_size]
                support_pos1 = support_pos1[:expected_support_size]
                support_pos2 = support_pos2[:expected_support_size]
                support_mask = support_mask[:expected_support_size]
                logger.debug(f"支持集截断后大小: {len(support_word)}")
            
            # 重新创建支持集字典
            support = {
                'word': torch.tensor(support_word, dtype=torch.long).to(self.device),
                'pos1': torch.tensor(support_pos1, dtype=torch.long).to(self.device),
                'pos2': torch.tensor(support_pos2, dtype=torch.long).to(self.device),
                'mask': torch.tensor(support_mask, dtype=torch.long).to(self.device)
            }
            logger.debug(f"最终支持集张量形状: {support['word'].shape}")
            
            # 调用模型进行预测
            logger.info("调用模型进行预测")
            logits, pred, _, _, _ = self.model(support, query, rel_text, N, K, total_Q, is_eval=True)
            logger.debug(f"模型输出logits形状: {logits.shape}")
            
            probs = torch.softmax(logits, dim=-1)
            logger.debug(f"概率分布形状: {probs.shape}")
            
            # 获取最高概率的关系
            max_idx = torch.argmax(probs, dim=-1).item()
            logger.debug(f"最高概率索引: {max_idx}")
            
            # 安全地获取置信度
            confidence = 0.0
            if max_idx < probs.shape[2]:  # 修正：使用第3个维度
                confidence = probs[0, 0, max_idx].item()  # 修正：使用正确的索引
                logger.debug(f"置信度计算成功: {confidence:.4f}")
            else:
                confidence = 0.0  # 如果索引超出范围，设置默认置信度
                logger.warning(f"索引 {max_idx} 超出概率分布范围，设置置信度为0.0")
            
            # 获取关系名称 - 直接使用候选关系列表中的名称
            relation_name = "unknown"
            if max_idx < len(candidate_relations):
                relation_name = candidate_relations[max_idx]
                logger.debug(f"预测关系: {relation_name}")
            else:
                # 如果max_idx超出了候选关系的范围，使用第一个候选关系
                relation_name = candidate_relations[0] if candidate_relations else "unknown"
                logger.warning(f"索引 {max_idx} 超出候选关系范围，使用默认关系: {relation_name}")
        
        logger.info(f"HCRP预测完成，结果: {relation_name}，置信度: {confidence:.4f}")
        return relation_name, confidence
    
    def predict_batch(self, batch_sentences: List[str], batch_entity_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
                     candidate_relations: List[str], examples: Dict[str, List[Dict]]) -> List[Tuple[str, float]]:
        """
        批量预测多个实体对之间的关系
        
        Args:
            batch_sentences: 待预测的句子列表
            batch_entity_pairs: 实体对列表，每个元素是(entity1, entity2)元组
            candidate_relations: 候选关系名称列表
            examples: 每个关系的样例数据
            
        Returns:
            预测结果列表，每个元素是(关系名称, 置信度)元组
        """
        logger.info(f"开始HCRP批量预测，共处理 {len(batch_sentences)} 个样本")
        
        # 准备支持集
        logger.info("准备支持集数据")
        support_tokens, support_pos, support_labels = self._prepare_support_set(examples)
        logger.debug(f"支持集大小: {len(support_tokens)} 个样本")
        
        # 准备关系描述文本
        logger.info("准备关系描述文本")
        rel_text_tokens = []
        rel_text_pos = []
        for rel_name in candidate_relations:
            # 使用关系名称作为关系描述
            tokens, pos = self._preprocess_sentence(rel_name, {'name': rel_name, 'start': 0, 'end': 0}, {'name': '', 'start': -1, 'end': -1})
            rel_text_tokens.append(tokens)
            rel_text_pos.append(pos)
        logger.debug(f"关系描述数量: {len(rel_text_tokens)}")
        
        # 处理所有查询样本
        logger.info("处理查询样本")
        query_tokens_list = []
        query_pos_list = []
        
        for sentence, (entity1, entity2) in zip(batch_sentences, batch_entity_pairs):
            tokens, pos = self._preprocess_sentence(sentence, entity1, entity2)
            query_tokens_list.append(tokens)
            query_pos_list.append(pos)
        
        # 创建批次数据 - 使用BERT编码器需要的格式
        # 处理支持集
        logger.info("创建批次数据 - 处理支持集")
        support_word = []
        support_pos1 = []
        support_pos2 = []
        support_mask = []
        
        for tokens, pos in zip(support_tokens, support_pos):
            # 找到实体位置
            pos1 = [i for i, p in enumerate(pos) if p == 1]
            pos2 = [i for i, p in enumerate(pos) if p == 2]
            
            # 确保实体位置不为空
            if not pos1:
                pos1 = [0]  # 默认位置
            if not pos2:
                pos2 = [1]  # 默认位置
            
            # 使用BERT编码器的tokenize方法
            indexed_tokens, pos1_idx, pos2_idx, mask = self.sentence_encoder.tokenize(tokens, pos1, pos2)
            support_word.append(indexed_tokens)
            support_pos1.append(pos1_idx)
            support_pos2.append(pos2_idx)
            support_mask.append(mask)
        
        # 处理查询集
        logger.info("创建批次数据 - 处理查询集")
        query_word = []
        query_pos1 = []
        query_pos2 = []
        query_mask = []
        
        for tokens, pos in zip(query_tokens_list, query_pos_list):
            # 找到实体位置
            pos1 = [i for i, p in enumerate(pos) if p == 1]
            pos2 = [i for i, p in enumerate(pos) if p == 2]
            
            # 确保实体位置不为空
            if not pos1:
                pos1 = [0]  # 默认位置
            if not pos2:
                pos2 = [1]  # 默认位置
                
            try:
                indexed_tokens, pos1_idx, pos2_idx, mask = self.sentence_encoder.tokenize(tokens, pos1, pos2)
            except Exception as e:
                logger.error(f"处理查询句子时出错: {e}")
                # 使用默认值
                indexed_tokens = [0] * self.sentence_encoder.max_length
                pos1_idx = 0
                pos2_idx = 1
                mask = [0] * self.sentence_encoder.max_length
            
            query_word.append(indexed_tokens)
            query_pos1.append(pos1_idx)
            query_pos2.append(pos2_idx)
            query_mask.append(mask)
        
        # 处理关系描述
        logger.info("创建批次数据 - 处理关系描述")
        rel_word = []
        rel_mask = []
        for tokens in rel_text_tokens:
            # 关系描述没有实体位置，使用默认值
            try:
                indexed_tokens, mask = self.sentence_encoder.tokenize_name(" ".join(tokens))
            except Exception as e:
                logger.error(f"处理关系描述时出错: {e}")
                # 使用默认值
                indexed_tokens = [0] * self.sentence_encoder.max_length_name
                mask = [0] * self.sentence_encoder.max_length_name
            
            rel_word.append(indexed_tokens)
            rel_mask.append(mask)
        
        # 转换为PyTorch张量
        logger.info("转换为PyTorch张量")
        support = {
            'word': torch.tensor(support_word, dtype=torch.long).to(self.device),
            'pos1': torch.tensor(support_pos1, dtype=torch.long).to(self.device),
            'pos2': torch.tensor(support_pos2, dtype=torch.long).to(self.device),
            'mask': torch.tensor(support_mask, dtype=torch.long).to(self.device)
        }
        logger.debug(f"支持集张量形状: {support['word'].shape}")
        
        query = {
            'word': torch.tensor(query_word, dtype=torch.long).to(self.device),
            'pos1': torch.tensor(query_pos1, dtype=torch.long).to(self.device),
            'pos2': torch.tensor(query_pos2, dtype=torch.long).to(self.device),
            'mask': torch.tensor(query_mask, dtype=torch.long).to(self.device)
        }
        logger.debug(f"查询张量形状: {query['word'].shape}")
        
        rel_text = {
            'word': torch.tensor(rel_word, dtype=torch.long).to(self.device),
            'mask': torch.tensor(rel_mask, dtype=torch.long).to(self.device)
        }
        logger.debug(f"关系描述张量形状: {rel_text['word'].shape}")
        
        # 执行预测
        logger.info("开始执行模型预测")
        with torch.no_grad():
            # 计算实际的N和K值
            N = len(candidate_relations)  # 类别数
            total_support = len(support_tokens)  # 支持集总样本数
            
            # 确保N至少为1
            N = max(1, N)
            
            # 计算每个类别的样本数K
            if N > 0:
                K = max(1, total_support // N)
            else:
                K = 1
                
            total_Q = len(batch_sentences)  # 查询样本数
            
            logger.info(f"模型参数: N={N}, K={K}, total_support={total_support}, total_Q={total_Q}")
            
            # 确保支持集样本数量与N*K匹配
            expected_support_size = N * K
            if total_support < expected_support_size:
                logger.warning(f"支持集样本不足，需要 {expected_support_size} 个，实际只有 {total_support} 个，将复制样本")
                # 如果支持集样本不足，复制一些样本
                while len(support_word) < expected_support_size:
                    # 复制第一个样本
                    support_word.append(support_word[0].clone())
                    support_pos1.append(support_pos1[0].clone())
                    support_pos2.append(support_pos2[0].clone())
                    support_mask.append(support_mask[0].clone())
                logger.debug(f"支持集扩展后大小: {len(support_word)}")
            elif total_support > expected_support_size:
                logger.warning(f"支持集样本过多，需要 {expected_support_size} 个，实际有 {total_support} 个，将截断")
                # 如果支持集样本过多，截断
                support_word = support_word[:expected_support_size]
                support_pos1 = support_pos1[:expected_support_size]
                support_pos2 = support_pos2[:expected_support_size]
                support_mask = support_mask[:expected_support_size]
                logger.debug(f"支持集截断后大小: {len(support_word)}")
            
            # 重新创建支持集字典
            support = {
                'word': torch.tensor(support_word, dtype=torch.long).to(self.device),
                'pos1': torch.tensor(support_pos1, dtype=torch.long).to(self.device),
                'pos2': torch.tensor(support_pos2, dtype=torch.long).to(self.device),
                'mask': torch.tensor(support_mask, dtype=torch.long).to(self.device)
            }
            logger.debug(f"最终支持集张量形状: {support['word'].shape}")
            
            # 调用模型进行预测
            logger.info("调用模型进行预测")
            logits, pred, _, _, _ = self.model(support, query, rel_text, N, K, total_Q, is_eval=True)
            logger.debug(f"模型输出logits形状: {logits.shape}")
            
            probs = torch.softmax(logits, dim=-1)
            logger.debug(f"概率分布形状: {probs.shape}")
            
            # 获取所有样本的预测结果
            results = []
            for i in range(total_Q):
                # 获取当前样本的概率分布
                sample_probs = probs[i, 0, :]  # 假设logits形状为 [total_Q, 1, N]
                
                # 获取最高概率的关系
                max_idx = torch.argmax(sample_probs).item()
                
                # 安全地获取置信度
                confidence = 0.0
                if max_idx < sample_probs.shape[-1]:
                    confidence = sample_probs[max_idx].item()
                else:
                    confidence = 0.0
                    logger.warning(f"索引 {max_idx} 超出概率分布范围，设置置信度为0.0")
                
                # 获取关系名称 - 直接使用候选关系列表中的名称
                relation_name = "unknown"
                if max_idx < len(candidate_relations):
                    relation_name = candidate_relations[max_idx]
                else:
                    # 如果max_idx超出了候选关系的范围，使用第一个候选关系
                    relation_name = candidate_relations[0] if candidate_relations else "unknown"
                    logger.warning(f"索引 {max_idx} 超出候选关系范围，使用默认关系: {relation_name}")
                
                results.append((relation_name, confidence))
        
        logger.info(f"HCRP批量预测完成，共处理 {len(results)} 个样本")
        return results
    
    def close(self):
        """
        关闭HCRPWrapper资源，释放模型和设备内存
        """
        logger.info("Closing HCRPWrapper resources...")
        try:
            if hasattr(self, 'model') and self.model is not None:
                del self.model
                logger.info("HCRP model deleted")
        except Exception as e:
            logger.error(f"Failed to delete HCRP model: {e}")
        
        try:
            if hasattr(self, 'sentence_encoder') and self.sentence_encoder is not None:
                del self.sentence_encoder
                logger.info("Sentence encoder deleted")
        except Exception as e:
            logger.error(f"Failed to delete sentence encoder: {e}")
        
        try:
            if hasattr(self, 'device') and self.device.type == 'cuda':
                torch.cuda.empty_cache()
                logger.info("CUDA cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear CUDA cache: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()