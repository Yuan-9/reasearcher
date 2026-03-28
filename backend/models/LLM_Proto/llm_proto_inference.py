"""
LLM_Proto推理接口

LLM_Proto是一个nwaykshot小样本关系抽取模型，由Waydown作为上层、hcrp作为下层。
Waydown输出给hcrp继续预测，实现更准确的关系抽取。
"""

import sys
import os
import asyncio
import importlib
from typing import Dict, List, Any, Optional, Union
from loguru import logger

# 添加模型路径到系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(os.path.join(backend_dir, 'models', 'Waydown'))
sys.path.append(os.path.join(backend_dir, 'models', 'HCRP-main'))

from models.Waydown.waydown_inference import WaydownInference

# 导入HCRP推理模块
from models.HCRP.inference import HCRPInference

from .data_converter import DataConverter


class LLM_ProtoInference:
    """
    LLM_Proto模型推理接口，提供同步、异步和批量预测能力
    
    该类作为中间层，衔接Waydown和HCRP模型：
    1. 接收统一格式的输入（句子、实体、关系候选列表和示例）
    2. 使用Waydown模型进行初步预测
    3. 将Waydown输出转换为HCRP输入格式
    4. 使用HCRP模型进行最终预测
    5. 返回预测的关系和置信度
    """
    
    def __init__(self, waydown_model_dir: str = None, hcrp_model_dir: str = None, device: str = 'cuda',
                 chatbot_type: str = "zhipu", chatbot_config: Dict[str, Any] = None):
        """
        初始化LLM_Proto推理接口
        
        Args:
            waydown_model_dir: Waydown模型目录路径，默认为当前目录下的Waydown
            hcrp_model_dir: HCRP模型目录路径，默认为当前目录下的HCRP-main
            device: 计算设备，默认为cuda
            chatbot_type: ChatBot类型，默认为zhipu
            chatbot_config: ChatBot配置，默认为智谱AI配置
        """
        logger.info("初始化LLM_Proto推理接口")
        
        # 设置默认模型路径
        if waydown_model_dir is None:
            waydown_model_dir = os.path.join(backend_dir, 'models', 'Waydown')
        logger.info(f"Waydown模型目录: {waydown_model_dir}")
        
        if hcrp_model_dir is None:
            hcrp_model_dir = os.path.join(backend_dir, 'models', 'HCRP')
        logger.info(f"HCRP模型目录: {hcrp_model_dir}")
        
        # 设置默认的智谱AI配置
        if chatbot_config is None:
            chatbot_config = {
                "api_key": os.environ.get("ZHIPU_API_KEY", ""),
                "model": "glm-4-flash",
                "base_url": "https://open.bigmodel.cn/api/paas/v4/"
            }
        logger.info(f"使用ChatBot类型: {chatbot_type}")
        logger.debug(f"ChatBot配置: {chatbot_config}")
        
        # 初始化Waydown模型 - 默认使用火山引擎
        logger.info("初始化Waydown模型")
        self.waydown_inference = WaydownInference(
            chatbot_type=chatbot_type,
            chatbot_config=chatbot_config
        )
        logger.info("Waydown模型初始化完成")
        
        # 初始化HCRP模型
        logger.info("初始化HCRP模型")
        self.hcrp_inference = HCRPInference(model_dir=hcrp_model_dir, device=device)
        logger.info("HCRP模型初始化完成")
        
        # 初始化数据转换器
        logger.info("初始化数据转换器")
        self.data_converter = DataConverter()
        logger.info("LLM_Proto推理接口初始化完成")
    
    def predict(self, sentence: str, entity1: Dict[str, Any], entity2: Dict[str, Any],
                candidate_relations: List[str], examples: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """
        同步预测两个实体之间的关系
        
        Args:
            sentence: 待预测的句子
            entity1: 第一个实体信息，包含name和可选的start、end位置
            entity2: 第二个实体信息，包含name和可选的start、end位置
            candidate_relations: 候选关系名称列表
            examples: 每个关系的样例数据，格式为 {关系名称: [样例1, 样例2, ...]}
            
        Returns:
            包含预测结果和置信度的字典，格式为 {'relation': str, 'confidence': float}
        """
        logger.info(f"开始LLM_Proto同步预测，句子: {sentence[:50]}...")
        logger.debug(f"实体1: {entity1}, 实体2: {entity2}")
        logger.debug(f"候选关系: {candidate_relations}")
        logger.debug(f"样例数量: {sum(len(exs) for exs in examples.values())}")
        
        try:
            # 1. 将统一输入转换为Waydown格式
            logger.info("步骤1: 将统一输入转换为Waydown格式")
            waydown_episode = self.data_converter.unified_input_to_waydown_format(
                sentence, entity1, entity2, candidate_relations, examples
            )
            logger.debug(f"Waydown格式转换完成，包含 {len(waydown_episode.get('support_set', []))} 个支持样本")
            
            # 2. 使用Waydown进行初步预测
            logger.info("步骤2: 使用Waydown进行初步预测")
            waydown_output = self.waydown_inference.predict(waydown_episode)
            logger.info("Waydown预测完成")
            logger.debug(f"Waydown输出类型: {type(waydown_output).__name__}")
            logger.debug(f"Waydown输出内容: {waydown_output}")
            
            # 3. 将Waydown输出转换为HCRP输入格式
            logger.info("步骤3: 将Waydown输出转换为HCRP输入格式")
            hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2 = \
                self.data_converter.waydown_output_to_hcrp_input(
                    waydown_output, sentence, entity1, entity2
                )
            logger.debug(f"HCRP输入转换完成")
            logger.debug(f"转换后的HCRP句子: {hcrp_sentence[:50]}...")
            logger.debug(f"转换后的HCRP候选关系: {hcrp_candidate_relations}")
            logger.debug(f"转换后的HCRP样例数量: {sum(len(exs) for exs in hcrp_examples.values())}")
            
            # 4. 使用HCRP进行最终预测
            logger.info("步骤4: 使用HCRP进行最终预测")
            hcrp_output = self.hcrp_inference.predict_relation(
                hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2
            )
            logger.info("HCRP预测完成")
            logger.debug(f"HCRP输出: {hcrp_output}")
            
            # 5. 将HCRP输出转换为统一格式
            logger.info("步骤5: 将HCRP输出转换为统一格式")
            unified_output = self.data_converter.hcrp_output_to_unified_format(hcrp_output)
            logger.info(f"LLM_Proto预测完成，最终结果: {unified_output}")
            
            return unified_output
            
        except Exception as e:
            logger.error(f"LLM_Proto预测失败: {str(e)}")
            logger.exception("完整错误堆栈:")
            raise RuntimeError(f"LLM_Proto预测失败: {str(e)}")
    
    async def predict_async(self, sentence: str, entity1: Dict[str, Any], entity2: Dict[str, Any],
                          candidate_relations: List[str], examples: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """
        异步预测两个实体之间的关系
        
        Args:
            sentence: 待预测的句子
            entity1: 第一个实体信息，包含name和可选的start、end位置
            entity2: 第二个实体信息，包含name和可选的start、end位置
            candidate_relations: 候选关系名称列表
            examples: 每个关系的样例数据，格式为 {关系名称: [样例1, 样例2, ...]}
            
        Returns:
            包含预测结果和置信度的字典，格式为 {'relation': str, 'confidence': float}
        """
        try:
            # 1. 将统一输入转换为Waydown格式
            waydown_episode = self.data_converter.unified_input_to_waydown_format(
                sentence, entity1, entity2, candidate_relations, examples
            )
            
            # 2. 使用Waydown进行异步初步预测
            waydown_output = await self.waydown_inference.predict_async(waydown_episode)
            
            # 3. 将Waydown输出转换为HCRP输入格式
            hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2 = \
                self.data_converter.waydown_output_to_hcrp_input(
                    waydown_output, sentence, entity1, entity2
                )
            
            # 4. 使用HCRP进行最终预测（HCRP本身不支持异步，所以在线程池中执行）
            loop = asyncio.get_event_loop()
            hcrp_output = await loop.run_in_executor(
                None, 
                self.hcrp_inference.predict_relation,
                hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2
            )
            
            # 5. 将HCRP输出转换为统一格式
            unified_output = self.data_converter.hcrp_output_to_unified_format(hcrp_output)
            
            return unified_output
            
        except Exception as e:
            raise RuntimeError(f"LLM_Proto异步预测失败: {str(e)}")
    
    def predict_batch(self, batch_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量预测关系
        
        Args:
            batch_data: 批量数据，每个元素包含sentence, entity1, entity2, candidate_relations, examples
            
        Returns:
            批量预测结果，每个元素格式为 {'relation': str, 'confidence': float}
        """
        try:
            # 1. 将批量数据转换为Waydown格式
            waydown_episodes = []
            for data in batch_data:
                episode = self.data_converter.unified_input_to_waydown_format(
                    data['sentence'], 
                    data['entity1'], 
                    data['entity2'],
                    data['candidate_relations'], 
                    data['examples']
                )
                waydown_episodes.append(episode)
            
            # 2. 使用Waydown进行批量初步预测
            waydown_outputs = self.waydown_inference.predict_batch(waydown_episodes)
            
            # 3. 将Waydown输出转换为HCRP输入格式
            hcrp_inputs = []
            for i, waydown_output in enumerate(waydown_outputs):
                try:
                    # 转换格式
                    hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2 = \
                        self.data_converter.waydown_output_to_hcrp_input(
                            waydown_output, 
                            batch_data[i]['sentence'], 
                            batch_data[i]['entity1'], 
                            batch_data[i]['entity2']
                        )
                    
                    hcrp_inputs.append({
                        'sentence': hcrp_sentence,
                        'candidate_relations': hcrp_candidate_relations,
                        'examples': hcrp_examples,
                        'entity1': hcrp_entity1,
                        'entity2': hcrp_entity2,
                        'original_data_index': i
                    })
                    
                except Exception as e:
                    # 如果单个转换失败，添加一个错误结果
                    hcrp_inputs.append({
                        'error': str(e),
                        'original_data_index': i
                    })
            
            # 4. 将HCRP输入分组，相同参数的输入一起处理
            # 目前假设所有样本使用相同的候选关系和样例数据
            # 实际应用中可能需要更复杂的分组策略
            valid_hcrp_inputs = [input for input in hcrp_inputs if 'error' not in input]
            error_hcrp_inputs = [input for input in hcrp_inputs if 'error' in input]
            
            results = [None] * len(batch_data)
            
            # 处理转换错误的样本
            for input in error_hcrp_inputs:
                results[input['original_data_index']] = {
                    'relation': 'error',
                    'confidence': 0.0,
                    'error': input['error']
                }
            
            # 处理有效的HCRP输入
            if valid_hcrp_inputs:
                # 提取批量预测所需的数据
                hcrp_sentences = [input['sentence'] for input in valid_hcrp_inputs]
                hcrp_entity_pairs = [(input['entity1'], input['entity2']) for input in valid_hcrp_inputs]
                original_indices = [input['original_data_index'] for input in valid_hcrp_inputs]
                
                # 假设所有样本使用相同的候选关系和样例数据
                hcrp_candidate_relations = valid_hcrp_inputs[0]['candidate_relations']
                hcrp_examples = valid_hcrp_inputs[0]['examples']
                
                # 构建HCRP批量预测数据格式
                hcrp_batch_data = []
                for input in valid_hcrp_inputs:
                    hcrp_batch_data.append({
                        'sentence': input['sentence'],
                        'candidate_relations': hcrp_candidate_relations,
                        'examples': hcrp_examples,
                        'entity1': input['entity1'],
                        'entity2': input['entity2']
                    })
                
                # 4. 使用HCRP进行批量最终预测
                hcrp_outputs = self.hcrp_inference.predict_batch(hcrp_batch_data)
                
                # 转换为统一格式
                for i, hcrp_output in enumerate(hcrp_outputs):
                    original_idx = original_indices[i]
                    if 'error' not in hcrp_output:
                        unified_output = self.data_converter.hcrp_output_to_unified_format(hcrp_output)
                        results[original_idx] = unified_output
                    else:
                        results[original_idx] = {
                            'relation': 'error',
                            'confidence': 0.0,
                            'error': hcrp_output['error']
                        }
            
            return results
            
        except Exception as e:
            logger.error(f"LLM_Proto批量预测失败: {str(e)}")
            logger.exception("完整错误堆栈:")
            raise RuntimeError(f"LLM_Proto批量预测失败: {str(e)}")
    
    async def predict_batch_async(self, batch_data: List[Dict[str, Any]], max_concurrent: int = 10) -> List[Dict[str, Any]]:
        """
        异步批量预测关系
        
        Args:
            batch_data: 批量数据，每个元素包含sentence, entity1, entity2, candidate_relations, examples
            max_concurrent: 最大并发数
            
        Returns:
            批量预测结果，每个元素格式为 {'relation': str, 'confidence': float}
        """
        try:
            # 1. 将批量数据转换为Waydown格式
            waydown_episodes = []
            for data in batch_data:
                episode = self.data_converter.unified_input_to_waydown_format(
                    data['sentence'], 
                    data['entity1'], 
                    data['entity2'],
                    data['candidate_relations'], 
                    data['examples']
                )
                waydown_episodes.append(episode)
            
            # 2. 使用Waydown进行异步批量初步预测
            waydown_outputs = await self.waydown_inference.predict_batch_async(waydown_episodes, max_concurrent)
            
            # 3. 将Waydown输出转换为HCRP输入格式，并使用HCRP进行最终预测
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_single_prediction(i, waydown_output):
                async with semaphore:
                    try:
                        # 转换格式
                        hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2 = \
                            self.data_converter.waydown_output_to_hcrp_input(
                                waydown_output, 
                                batch_data[i]['sentence'], 
                                batch_data[i]['entity1'], 
                                batch_data[i]['entity2']
                            )
                        
                        # 使用HCRP进行最终预测（在线程池中执行）
                        loop = asyncio.get_event_loop()
                        hcrp_output = await loop.run_in_executor(
                            None, 
                            self.hcrp_inference.predict_relation,
                            hcrp_sentence, hcrp_candidate_relations, hcrp_examples, hcrp_entity1, hcrp_entity2
                        )
                        
                        # 转换为统一格式
                        unified_output = self.data_converter.hcrp_output_to_unified_format(hcrp_output)
                        return unified_output
                        
                    except Exception as e:
                        # 如果单个预测失败，返回一个错误结果
                        return {
                            'relation': 'error',
                            'confidence': 0.0,
                            'error': str(e)
                        }
            
            # 并发处理所有预测
            tasks = [process_single_prediction(i, waydown_output) for i, waydown_output in enumerate(waydown_outputs)]
            results = await asyncio.gather(*tasks)
            
            return results
            
        except Exception as e:
            raise RuntimeError(f"LLM_Proto异步批量预测失败: {str(e)}")
    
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
    
    async def close_async(self):
        """
        异步关闭LLM_ProtoInference资源
        """
        logger.info("Closing LLM_ProtoInference resources...")
        try:
            if hasattr(self, 'waydown_inference') and self.waydown_inference is not None:
                await self.waydown_inference.close_async()
                logger.info("WaydownInference closed successfully")
        except Exception as e:
            logger.error(f"Failed to close WaydownInference: {e}")
        
        try:
            if hasattr(self, 'hcrp_inference') and self.hcrp_inference is not None:
                self.hcrp_inference.close()
                logger.info("HCRPInference closed successfully")
        except Exception as e:
            logger.error(f"Failed to close HCRPInference: {e}")
    
    def close(self):
        """
        关闭LLM_ProtoInference资源
        """
        logger.info("Closing LLM_ProtoInference resources...")
        try:
            if hasattr(self, 'waydown_inference') and self.waydown_inference is not None:
                self.waydown_inference.close()
                logger.info("WaydownInference closed successfully")
        except Exception as e:
            logger.error(f"Failed to close WaydownInference: {e}")
        
        try:
            if hasattr(self, 'hcrp_inference') and self.hcrp_inference is not None:
                self.hcrp_inference.close()
                logger.info("HCRPInference closed successfully")
        except Exception as e:
            logger.error(f"Failed to close HCRPInference: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()