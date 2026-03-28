import os
import json
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger

from .hcrp_wrapper import HCRPWrapper
from .preprocessor import HCRPPreprocessor


class HCRPInference:
    """
    HCRP模型推理接口，提供简单易用的关系抽取API
    """
    
    def __init__(self, model_dir: str, device: str = 'cuda'):
        """
        初始化推理接口
        
        Args:
            model_dir: HCRP模型目录路径
            device: 计算设备
        """
        logger.info(f"初始化HCRPInference，模型目录: {model_dir}")
        self.model_dir = model_dir
        
        # 模型文件路径
        self.model_path = os.path.join(model_dir, 'checkpoint', 'hcrp-da.pth.tar')
        self.bert_path = os.path.join(model_dir, 'bert')
        self.relation_name_path = os.path.join(model_dir, 'data', 'pid2name.json')
        
        logger.debug(f"模型文件路径: {self.model_path}")
        logger.debug(f"BERT模型路径: {self.bert_path}")
        logger.debug(f"关系名称映射文件路径: {self.relation_name_path}")
        
        # 检查模型文件是否存在，如果不存在则尝试另一个模型文件
        if not os.path.exists(self.model_path):
            logger.warning(f"模型文件不存在: {self.model_path}")
            # 尝试使用另一个模型文件
            self.model_path = os.path.join(model_dir, 'checkpoint', 'hcrp.pth.tar')
            logger.info(f"尝试使用备用模型文件: {self.model_path}")
            
            if not os.path.exists(self.model_path):
                logger.warning(f"备用模型文件也不存在: {self.model_path}")
                # 创建一个虚拟模型文件路径，用于测试
                self.model_path = None
                logger.warning("使用虚拟模型文件路径，将初始化随机权重模型")
        
        # 初始化预处理器
        logger.info(f"初始化预处理器，关系映射文件: {self.relation_name_path}")
        self.preprocessor = HCRPPreprocessor(self.relation_name_path)
        logger.info("预处理器初始化完成")
        
        # 初始化HCRP模型
        logger.info("初始化HCRP模型")
        self.wrapper = HCRPWrapper(
            model_path=self.model_path,
            bert_path=self.bert_path,
            relation_name_path=self.relation_name_path,
            device=device
        )
        logger.info("HCRPInference初始化完成")
    
    def predict_relation(self, sentence: str, candidate_relations: List[str], 
                        examples: Dict[str, List[Dict]], entity1: Dict[str, Any], 
                        entity2: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测两个实体之间的关系
        
        Args:
            sentence: 待预测的句子
            candidate_relations: 候选关系名称列表
            examples: 每个关系的样例数据，格式为 {关系名称: [样例1, 样例2, ...]}
            entity1: 第一个实体信息，包含name和可选的start、end位置
            entity2: 第二个实体信息，包含name和可选的start、end位置
            
        Returns:
            包含预测结果和置信度的字典
        """
        logger.info(f"开始关系预测，句子: {sentence[:50]}...")
        logger.debug(f"实体1: {entity1}, 实体2: {entity2}")
        logger.debug(f"候选关系数量: {len(candidate_relations)}")
        logger.debug(f"样例数据: {sum(len(exs) for exs in examples.values())} 个样例")
        
        # 验证输入参数
        if not sentence:
            logger.error("句子不能为空")
            raise ValueError("句子不能为空")
        
        if not candidate_relations:
            logger.error("候选关系列表不能为空")
            raise ValueError("候选关系列表不能为空")
        
        if not examples:
            logger.error("样例数据不能为空")
            raise ValueError("样例数据不能为空")
        
        if not entity1 or not entity2:
            logger.error("实体信息不能为空")
            raise ValueError("实体信息不能为空")
        
        # 预处理查询句子
        logger.info("预处理查询句子")
        query_tokens, query_pos = self.preprocessor.preprocess_sentence(sentence, entity1, entity2)
        logger.debug(f"查询句子预处理完成，得到 {len(query_tokens)} 个token")
        
        # 预处理样例数据
        logger.info("预处理样例数据")
        support_tokens, support_pos, support_labels = self.preprocessor.preprocess_examples(examples)
        logger.debug(f"样例数据预处理完成，得到 {len(support_tokens)} 个支持样本")
        
        # 获取候选关系对应的ID
        logger.info("获取候选关系对应的ID")
        candidate_rel_ids = self.preprocessor.get_relation_id_for_candidates(candidate_relations)
        logger.debug(f"候选关系ID映射: {candidate_rel_ids}")
        
        # 执行预测
        logger.info("调用HCRPWrapper.predict执行预测")
        relation_name, confidence = self.wrapper.predict(
            sentence, candidate_relations, examples, entity1, entity2
        )
        logger.info(f"预测完成，结果: {relation_name}，置信度: {confidence:.4f}")
        
        # 返回结果
        result = {
            'relation': relation_name,
            'confidence': confidence,
            'entity1': entity1,
            'entity2': entity2,
            'sentence': sentence
        }
        logger.debug(f"返回预测结果: {result}")
        
        return result
    
    def predict_batch(self, batch_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量预测关系
        
        Args:
            batch_data: 批量数据，每个元素包含sentence, candidate_relations, examples, entity1, entity2
            
        Returns:
            批量预测结果
        """
        logger.info(f"开始批量关系预测，批次大小: {len(batch_data)}")
        
        # 检查批次是否为空
        if not batch_data:
            logger.warning("批次数据为空，直接返回空列表")
            return []
        
        # 收集批量预测所需的数据
        sentences = []
        entity_pairs = []
        
        # 假设所有样本使用相同的候选关系和样例数据
        candidate_relations = batch_data[0]['candidate_relations']
        examples = batch_data[0]['examples']
        
        for data in batch_data:
            sentences.append(data['sentence'])
            entity_pairs.append((data['entity1'], data['entity2']))
        
        # 调用HCRPWrapper的批量预测方法
        logger.info("调用HCRPWrapper.predict_batch执行批量预测")
        batch_results = self.wrapper.predict_batch(
            batch_sentences=sentences,
            batch_entity_pairs=entity_pairs,
            candidate_relations=candidate_relations,
            examples=examples
        )
        
        # 处理返回结果
        results = []
        for i, (relation_name, confidence) in enumerate(batch_results):
            data = batch_data[i]
            result = {
                'relation': relation_name,
                'confidence': confidence,
                'entity1': data['entity1'],
                'entity2': data['entity2'],
                'sentence': data['sentence']
            }
            results.append(result)
        
        logger.info(f"批量预测完成，共处理 {len(results)} 个样本")
        return results
    
    @staticmethod
    def create_example(sentence: str, entity1: Dict[str, Any], entity2: Dict[str, Any]) -> Dict[str, Any]:
        """
        创建样例数据
        
        Args:
            sentence: 样例句子
            entity1: 第一个实体信息
            entity2: 第二个实体信息
            
        Returns:
            样例数据字典
        """
        return {
            'sentence': sentence,
            'entity1': entity1,
            'entity2': entity2
        }
    
    @staticmethod
    def create_entity(name: str, start: int = -1, end: int = -1) -> Dict[str, Any]:
        """
        创建实体信息
        
        Args:
            name: 实体名称
            start: 实体起始位置（可选）
            end: 实体结束位置（可选）
            
        Returns:
            实体信息字典
        """
        return {
            'name': name,
            'start': start,
            'end': end
        }
    
    def get_available_relations(self) -> Dict[str, List[str]]:
        """
        获取所有可用的关系
        
        Returns:
            关系ID到关系名称列表的映射
        """
        # 返回预定义的关系映射，但不再限制只能使用这些关系
        # 模型现在可以处理任意关系类型，不受预定义关系列表限制
        return self.preprocessor.relation_name_to_id
    
    def close(self):
        """
        关闭HCRPInference资源
        """
        logger.info("Closing HCRPInference resources...")
        try:
            if hasattr(self, 'wrapper') and self.wrapper is not None:
                self.wrapper.close()
                logger.info("HCRPWrapper closed successfully")
        except Exception as e:
            logger.error(f"Failed to close HCRPWrapper: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()