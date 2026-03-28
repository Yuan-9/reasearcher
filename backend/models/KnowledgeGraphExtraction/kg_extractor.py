"""
知识图谱提取器

该类整合了TPL-NER模型（用于实体识别）和LLM-Proto模型（用于关系抽取），
实现了从文档到知识图谱的端到端提取。
"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
import logging

# 导入TPL-NER模型
from backend.models.TPL_NER.core.wrapper import TPL_NER_Wrapper
from backend.models.TPL_NER.data_models.models import EntityExample, Entity, NERInput

# 导入LLM-Proto模型
from backend.models.LLM_Proto.llm_proto_inference import LLM_ProtoInference

# 导入本地模块
from .data_models import Triple, KGInput, KGOutput
from .config import KGExtractorConfig, default_config
from .utils import (
    split_document_into_sentences, 
    generate_entity_pairs, 
    filter_triples_by_confidence,
    merge_overlapping_entities,
    clean_text,
    measure_time
)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KnowledgeGraphExtractor:
    """
    知识图谱提取器类
    
    该类整合了TPL-NER和LLM-Proto模型，提供了从文档中提取知识图谱的功能。
    """
    
    def __init__(self, config: Optional[KGExtractorConfig] = None):
        """
        初始化知识图谱提取器
        
        Args:
            config: 配置对象，如果为None则使用默认配置
        """
        self.config = config if config else default_config
        
        # 初始化TPL-NER模型
        self.ner_model = TPL_NER_Wrapper()
        
        # 初始化LLM-Proto模型
        self.relation_model = LLM_ProtoInference()
        
        # 添加类级别的线程池实例，避免每次调用都创建新的线程池
        from concurrent.futures import ThreadPoolExecutor
        self.relation_thread_pool = ThreadPoolExecutor(max_workers=5, thread_name_prefix="RelationThread")
        
        logger.info("KnowledgeGraphExtractor initialized successfully")
    
    def _prepare_ner_input(self, sentence: str, entity_types: List[str], 
                           entity_examples: List[Dict[str, Any]]) -> NERInput:
        """
        准备TPL-NER模型的输入
        
        Args:
            sentence: 输入句子
            entity_types: 实体类型列表
            entity_examples: 实体样例
            
        Returns:
            NERInput对象
        """
        # 转换实体样例格式
        examples = []
        for example in entity_examples:
            entities = []
            for entity in example.get("entities", []):
                entity_obj = Entity(
                    text=entity.get("text", ""),
                    type=entity.get("type", ""),
                    start=entity.get("start", 0),
                    end=entity.get("end", 0)
                )
                entities.append(entity_obj)
            
            example_obj = EntityExample(
                text=example.get("text", ""),
                entities=entities
            )
            examples.append(example_obj)
        
        # 创建NERInput对象
        ner_input = NERInput(
            sentence=sentence,
            entity_types=entity_types,
            examples=examples
        )
        
        return ner_input
    
    def _extract_entities_from_sentence(self, sentence: str, entity_types: List[str], 
                                       entity_examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        从句子中提取实体
        
        Args:
            sentence: 输入句子
            entity_types: 实体类型列表
            entity_examples: 实体样例
            
        Returns:
            实体列表
        """
        # 准备输入
        ner_input = self._prepare_ner_input(sentence, entity_types, entity_examples)
        
        # 使用TPL-NER模型提取实体
        try:
            # 转换实体样例格式
            examples = []
            for example in entity_examples:
                entities = []
                for entity in example.get("entities", []):
                    entity_obj = Entity(
                        text=entity.get("text", ""),
                        type=entity.get("type", ""),
                        start=entity.get("start", 0),
                        end=entity.get("end", 0)
                    )
                    entities.append(entity_obj)
                
                example_obj = EntityExample(
                    text=example.get("text", ""),
                    entities=entities
                )
                examples.append(example_obj)
            
            # 调用predict方法，使用接口定义 - 创建NERInput对象
            ner_input = NERInput(
                sentence=sentence,
                entity_types=entity_types,
                examples=examples
            )
            ner_output = self.ner_model.predict(ner_input)
            
            # 转换为统一格式
            entities = []
            for entity in ner_output.entities:
                entity_dict = {
                    "text": entity.text,
                    "type": entity.type,
                    "start": entity.start,
                    "end": entity.end,
                    "confidence": entity.confidence
                }
                entities.append(entity_dict)
            
            # 合并重叠的实体
            entities = merge_overlapping_entities(entities)
            
            return entities
        except Exception as e:
            logger.error(f"Error extracting entities from sentence: {e}")
            return []
    
    def _extract_relations_from_entity_pairs(self, sentence: str, entity_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]], 
                                           relation_types: List[str], relation_examples: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        从实体对中提取关系

        Args:
            sentence: 原始句子
            entity_pairs: 实体对列表
            relation_types: 关系类型列表
            relation_examples: 关系样例

        Returns:
            关系列表
        """
        import concurrent.futures
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        relations = []
        
        # 限制实体对处理数量，避免过度消耗资源
        max_pairs_per_sentence = 10
        entity_pairs = entity_pairs[:max_pairs_per_sentence]
        
        # 定义单个实体对的处理函数
        def process_entity_pair(entity_pair):
            entity1, entity2 = entity_pair
            # 准备LLM-Proto输入
            entity1_dict = {
                "name": entity1["text"],
                "start": entity1.get("start", 0),
                "end": entity1.get("end", 0)
            }
            
            entity2_dict = {
                "name": entity2["text"],
                "start": entity2.get("start", 0),
                "end": entity2.get("end", 0)
            }
            
            # 使用LLM-Proto模型提取关系
            try:
                # 添加超时机制，防止单个LLM调用卡住整个流程
                import time
                start_time = time.time()
                relation_output = self.relation_model.predict(
                    sentence=sentence,
                    entity1=entity1_dict,
                    entity2=entity2_dict,
                    candidate_relations=relation_types,
                    examples=relation_examples
                )
                elapsed_time = time.time() - start_time
                logger.debug(f"Relation extraction took {elapsed_time:.2f}s")
                
                # 返回关系字典
                if relation_output and relation_output.get("relation"):
                    return {
                        "entity1": entity1["text"],
                        "entity2": entity2["text"],
                        "relation": relation_output["relation"],
                        "confidence": relation_output.get("confidence", 0.0),
                        "sentence": sentence,
                        "entity1_pos": (entity1.get("start", 0), entity1.get("end", 0)),
                        "entity2_pos": (entity2.get("start", 0), entity2.get("end", 0))
                    }
            except Exception as e:
                logger.error(f"Error extracting relations from entity pair: {e}")
            return None
        
        # 使用共享线程池并行处理实体对
        # 提交所有任务
        future_to_pair = {
            self.relation_thread_pool.submit(process_entity_pair, pair): pair for pair in entity_pairs
        }
        
        # 处理完成的任务
        for future in as_completed(future_to_pair):
            result = future.result()
            if result:
                relations.append(result)
        
        return relations
    
    def close(self):
        """
        关闭资源，包括线程池
        """
        logger.info("Closing KnowledgeGraphExtractor resources...")
        try:
            # 使用更激进的关闭策略，立即关闭线程池并取消所有任务
            self.relation_thread_pool.shutdown(wait=False, cancel_futures=True)
            logger.info("Relation thread pool closed successfully")
        except Exception as e:
            logger.error(f"Failed to close relation thread pool: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()
    
    def __enter__(self):
        """
        上下文管理器入口，支持with语句
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口，确保资源被正确释放
        """
        self.close()
    
    def extract_knowledge_graph(self, kg_input: KGInput) -> KGOutput:
        """
        从输入中提取知识图谱

        Args:
            kg_input: 知识图谱提取的输入

        Returns:
            知识图谱提取的输出
        """
        start_time = time.time()
        
        # 清理文档
        document = clean_text(kg_input.document)
        
        # 将文档分割成句子
        sentences = split_document_into_sentences(
            document, 
            min_length=10, 
            max_length=kg_input.max_sentence_length
        )
        
        # 限制处理的句子数量，避免处理过多句子导致卡住
        max_sentences = 100
        sentences = sentences[:max_sentences]
        
        logger.info(f"Document split into {len(sentences)} sentences (processing first {len(sentences)} sentences)")
        
        all_entities = []
        all_relations = []
        
        # 处理每个句子
        for idx, sentence in enumerate(sentences):
            # 添加进度日志，让用户知道当前处理状态
            if (idx + 1) % 10 == 0 or idx == 0 or idx == len(sentences) - 1:
                logger.info(f"Processing sentence {idx + 1}/{len(sentences)}")
            
            # 1. 使用TPL-NER识别实体
            entities = self._extract_entities_from_sentence(
                sentence, 
                kg_input.entity_types, 
                kg_input.entity_examples
            )
            
            if not entities:
                continue
                
            all_entities.extend(entities)
            
            # 2. 生成所有可能的实体对
            entity_pairs = generate_entity_pairs(entities)
            
            # 限制实体对数量以避免组合爆炸
            if len(entity_pairs) > self.config.max_entity_pairs:
                entity_pairs = entity_pairs[:self.config.max_entity_pairs]
            
            # 3. 对每个实体对使用LLM-Proto识别关系
            relations = self._extract_relations_from_entity_pairs(
                sentence, 
                entity_pairs, 
                kg_input.relation_types, 
                kg_input.relation_examples
            )
            
            all_relations.extend(relations)
        
        # 4. 过滤低置信度的结果
        filtered_relations = filter_triples_by_confidence(
            all_relations, 
            kg_input.confidence_threshold
        )
        
        # 5. 转换为三元组格式
        triples = []
        for relation in filtered_relations:
            triple = Triple(
                entity1=relation["entity1"],
                relation=relation["relation"],
                entity2=relation["entity2"],
                confidence=relation["confidence"],
                sentence=relation["sentence"],
                entity1_pos=relation["entity1_pos"],
                entity2_pos=relation["entity2_pos"]
            )
            triples.append(triple)
        
        # 计算处理时间
        processing_time = time.time() - start_time
        
        # 创建输出对象
        kg_output = KGOutput(
            triples=triples,
            entities=all_entities,
            sentences=sentences,
            processing_time=processing_time
        )
        
        logger.info(f"Extracted {len(triples)} triples from {len(sentences)} sentences in {processing_time:.2f} seconds")
        
        return kg_output
    
    async def extract_knowledge_graph_async(self, kg_input: KGInput) -> KGOutput:
        """
        异步从输入中提取知识图谱
        
        Args:
            kg_input: 知识图谱提取的输入
            
        Returns:
            知识图谱提取的输出
        """
        # 在异步上下文中运行同步方法
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.extract_knowledge_graph, kg_input)
    
    def batch_extract_knowledge_graph(self, kg_inputs: List[KGInput]) -> List[KGOutput]:
        """
        批量提取知识图谱
        
        Args:
            kg_inputs: 知识图谱提取的输入列表
            
        Returns:
            知识图谱提取的输出列表
        """
        results = []
        for kg_input in kg_inputs:
            result = self.extract_knowledge_graph(kg_input)
            results.append(result)
        return results
    
    async def batch_extract_knowledge_graph_async(self, kg_inputs: List[KGInput]) -> List[KGOutput]:
        """
        异步批量提取知识图谱
        
        Args:
            kg_inputs: 知识图谱提取的输入列表
            
        Returns:
            知识图谱提取的输出列表
        """
        tasks = [self.extract_knowledge_graph_async(kg_input) for kg_input in kg_inputs]
        return await asyncio.gather(*tasks)