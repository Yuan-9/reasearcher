# -*- coding: utf-8 -*-
"""
KnowledgeGraphExtraction集成测试
最简单的端到端集成测试，使用真实数据运行，打印输出结果
"""
import sys
import os
from pathlib import Path

# 导入待测试的模块
from backend.models.KnowledgeGraphExtraction import KnowledgeGraphExtractor, KGInput


def test_knowledge_graph_extraction_end_to_end():
    """
    最简单的端到端集成测试
    使用真实输入数据，打印输出结果，不验证特定结果
    """
    print("=== KnowledgeGraphExtraction 集成测试开始 ===")
    
    # 初始化提取器
    print("1. 初始化KnowledgeGraphExtractor...")
    extractor = KnowledgeGraphExtractor()
    print("   提取器初始化完成")
    
    # 准备简单的测试文档
    document = """
    Apple Inc. is a technology company headquartered in Cupertino, California.
    Tim Cook is the CEO of Apple Inc.
    Apple Inc. was founded by Steve Jobs.
    """
    
    # 实体类型
    entity_types = ["organization", "person", "location"]
    
    # 简单的实体样例
    entity_examples = [
        {
            "text": "Microsoft Corporation is headquartered in Washington State, USA.",
            "entities": [
                {"text": "Microsoft Corporation", "type": "organization", "start": 0, "end": 21},
                {"text": "Washington State, USA", "type": "location", "start": 39, "end": 60}
            ]
        }
    ]
    
    # 关系类型
    relation_types = ["headquartered in", "CEO of", "founded by"]
    
    # 简单的关系样例
    relation_examples = {
        "headquartered in": [
            {
                "sentence": "Microsoft Corporation is headquartered in Washington State, USA.",
                "entity1": {"name": "Microsoft Corporation", "start": 0, "end": 21},
                "entity2": {"name": "Washington State, USA", "start": 39, "end": 60}
            }
        ],
        "CEO of": [
            {
                "sentence": "Bill Gates is the CEO of Microsoft Corporation.",
                "entity1": {"name": "Bill Gates", "start": 0, "end": 10},
                "entity2": {"name": "Microsoft Corporation", "start": 24, "end": 45}
            }
        ],
        "founded by": [
            {
                "sentence": "Microsoft Corporation was founded by Bill Gates.",
                "entity1": {"name": "Microsoft Corporation", "start": 0, "end": 21},
                "entity2": {"name": "Bill Gates", "start": 35, "end": 45}
            }
        ]
    }
    
    # 创建输入对象
    print("2. 创建输入数据...")
    kg_input = KGInput(
        document=document,
        entity_types=entity_types,
        entity_examples=entity_examples,
        relation_types=relation_types,
        relation_examples=relation_examples,
        confidence_threshold=0.3  # 降低阈值以获得更多结果
    )
    print(f"   文档长度: {len(document)} 字符")
    print(f"   实体类型: {entity_types}")
    print(f"   关系类型: {relation_types}")
    
    # 提取知识图谱
    print("3. 开始提取知识图谱...")
    try:
        kg_output = extractor.extract_knowledge_graph(kg_input)
        
        # 打印处理统计信息
        print("\n=== 处理结果 ===")
        print(f"处理时间: {kg_output.processing_time:.2f} 秒")
        print(f"处理的句子数: {len(kg_output.sentences)}")
        print(f"识别的实体数: {len(kg_output.entities)}")
        print(f"提取的三元组数: {len(kg_output.triples)}")
        
        # 打印识别的句子
        print(f"\n=== 处理的句子 ===")
        for i, sentence in enumerate(kg_output.sentences, 1):
            print(f"{i}. {sentence.strip()}")
        
        # 打印识别的实体
        print(f"\n=== 识别的实体 ===")
        if kg_output.entities:
            for entity in kg_output.entities:
                print(f"- {entity['text']} ({entity['type']}) [置信度: {entity.get('confidence', 'N/A')}]")
        else:
            print("未识别到实体")
        
        # 打印提取的三元组
        print(f"\n=== 提取的三元组 ===")
        if kg_output.triples:
            for i, triple in enumerate(kg_output.triples, 1):
                print(f"{i}. ({triple.entity1}, {triple.relation}, {triple.entity2}) [置信度: {triple.confidence:.2f}]")
                if triple.sentence:
                    print(f"   来源句子: {triple.sentence}")
        else:
            print("未提取到三元组")
        
        print("\n=== 集成测试完成 ===")
        
        # 确保至少有一些输出（即使是空的也要打印）
        assert kg_output is not None
        assert hasattr(kg_output, 'triples')
        assert hasattr(kg_output, 'entities')
        assert hasattr(kg_output, 'sentences')
        assert hasattr(kg_output, 'processing_time')
        
    except Exception as e:
        print(f"提取过程中发生错误: {e}")
        print(f"错误类型: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    # 直接运行测试
    test_knowledge_graph_extraction_end_to_end()