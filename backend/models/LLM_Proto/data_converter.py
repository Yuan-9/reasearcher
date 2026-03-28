"""
数据格式转换器

负责Waydown输出与HCRP输入之间的格式转换，确保两个模型能够协同工作。
"""

from typing import Dict, List, Any, Tuple


class DataConverter:
    """
    数据转换器，负责Waydown输出与HCRP输入之间的格式转换
    """
    
    @staticmethod
    def waydown_output_to_hcrp_input(waydown_output: Dict[str, Any], 
                                    original_sentence: str,
                                    original_entity1: Dict[str, Any],
                                    original_entity2: Dict[str, Any]) -> Tuple[str, List[str], Dict[str, List[Dict]], Dict[str, Any], Dict[str, Any]]:
        """
        将Waydown输出转换为HCRP输入格式
        
        Args:
            waydown_output: Waydown模型的输出，包含relation、meta_train和back_map
            original_sentence: 原始句子
            original_entity1: 原始第一个实体信息
            original_entity2: 原始第二个实体信息
            
        Returns:
            Tuple包含:
            - sentence: 句子
            - candidate_relations: 候选关系列表
            - examples: 每个关系的样例数据
            - entity1: 第一个实体信息
            - entity2: 第二个实体信息
        """
        try:
            # 提取候选关系列表
            candidate_relations = waydown_output.get('relation', [])
            if not candidate_relations:
                raise ValueError("Waydown输出中没有候选关系")
            
            # 提取meta_train数据作为样例
            meta_train = waydown_output.get('meta_train', [])
            if not meta_train:
                raise ValueError("Waydown输出中没有训练数据")
            
            # 构建样例数据
            examples = {}
            for i, relation in enumerate(candidate_relations):
                if i < len(meta_train):
                    # 提取meta_train中的数据 - 现在是该关系的样例列表
                    relation_samples = meta_train[i]
                    
                    # 遍历该关系的所有样例
                    for train_data in relation_samples:
                        # 构建样例句子
                        tokens = train_data.get('tokens', [])
                        sentence = ' '.join(tokens)
                        
                        # 提取实体信息
                        h = train_data.get('h', [])
                        t = train_data.get('t', [])
                        
                        # 处理实体信息
                        entity1_name = h[0] if h and isinstance(h[0], str) else ""
                        entity2_name = t[0] if t and isinstance(t[0], str) else ""
                        
                        # 创建样例实体
                        example_entity1 = {'name': entity1_name}
                        example_entity2 = {'name': entity2_name}
                        
                        # 添加到样例字典
                        if relation not in examples:
                            examples[relation] = []
                        
                        examples[relation].append({
                            'sentence': sentence,
                            'entity1': example_entity1,
                            'entity2': example_entity2
                        })
            
            return original_sentence, candidate_relations, examples, original_entity1, original_entity2
            
        except Exception as e:
            raise ValueError(f"Waydown输出转换为HCRP输入失败: {str(e)}")
    
    @staticmethod
    def unified_input_to_waydown_format(sentence: str, 
                                     entity1: Dict[str, Any], 
                                     entity2: Dict[str, Any],
                                     candidate_relations: List[str],
                                     examples: Dict[str, List[Dict]],
                                     samples_per_relation: int = None) -> Dict[str, Any]:
        """
        将统一输入格式转换为Waydown所需的episode格式
        
        Args:
            sentence: 待预测的句子
            entity1: 第一个实体信息
            entity2: 第二个实体信息
            candidate_relations: 候选关系列表
            examples: 每个关系的样例数据
            samples_per_relation: 每个关系取样的样例数量，默认为None表示有多少取多少
            
        Returns:
            Waydown所需的episode格式数据
        """
        try:
            # 构建meta_test数据
            tokens = sentence.split()
            meta_test = {
                'tokens': tokens,
                'h': [entity1.get('name', '')],
                't': [entity2.get('name', '')]
            }
            
            # 构建meta_train数据 - 现在是dict的列表的列表结构
            meta_train = []
            for relation in candidate_relations:
                relation_samples = []
                if relation in examples and examples[relation]:
                    # 确定要使用的样例数量
                    available_samples = examples[relation]
                    if samples_per_relation is None:
                        # 使用所有可用样例
                        samples_to_use = available_samples
                    else:
                        # 限制样例数量
                        samples_to_use = available_samples[:samples_per_relation]
                    
                    # 为每个样例构建数据
                    for example in samples_to_use:
                        example_tokens = example['sentence'].split()
                        relation_samples.append({
                            'tokens': example_tokens,
                            'h': [example['entity1'].get('name', '')],
                            't': [example['entity2'].get('name', '')]
                        })
                
                meta_train.append(relation_samples)
            
            # 构建episode
            episode = {
                'meta_test': meta_test,
                'meta_train': meta_train,
                'relation': candidate_relations
            }
            
            return episode
            
        except Exception as e:
            raise ValueError(f"统一输入转换为Waydown格式失败: {str(e)}")
    
    @staticmethod
    def hcrp_output_to_unified_format(hcrp_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        将HCRP输出转换为统一格式
        
        Args:
            hcrp_output: HCRP模型的输出
            
        Returns:
            统一格式的输出
        """
        try:
            # 提取关系和置信度
            relation = hcrp_output.get('relation', '')
            confidence = hcrp_output.get('confidence', 0.0)
            
            # 构建统一格式输出
            unified_output = {
                'relation': relation,
                'confidence': confidence
            }
            
            return unified_output
            
        except Exception as e:
            raise ValueError(f"HCRP输出转换为统一格式失败: {str(e)}")