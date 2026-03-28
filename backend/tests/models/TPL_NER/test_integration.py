# -*- coding: utf-8 -*-
"""
TPL_NER集成测试
基于标准n-way k-shot设定的端到端集成测试，使用真实数据运行，打印输出结果
"""
import sys
import os
from pathlib import Path

# 导入待测试的模块
from backend.models.TPL_NER import TPL_NER_Wrapper, NERInput, EntityExample, Entity


def test_tpl_ner_end_to_end():
    """
    基于标准3-way 2-shot设定的端到端集成测试
    使用真实输入数据，打印输出结果，不验证特定结果
    """
    print("=== TPL_NER集成测试开始 ===")
    
    # 初始化封装器
    print("1. 初始化TPL_NER_Wrapper...")
    wrapper = TPL_NER_Wrapper()
    print("   封装器初始化完成")
    
    # # 准备测试文本（包含所有三种实体类型的实例）
    # text = """
    # Apple Inc. is a technology company headquartered in Cupertino, California.
    # Tim Cook is the CEO of Apple Inc.
    # Microsoft was founded by Bill Gates and Paul Allen.
    # Google has offices in Mountain View and San Francisco.
    # """

    text = """
    Apple Inc. is a technology company headquartered in Cupertino, California.
    """
    
    # 实体类型（仅使用三个标准类型）
    entity_types = ["organization", "person", "location"]
    
    # 标准的3-way 2-shot示例设定
    # 每个示例都包含完整的实体边界信息，覆盖所有三种实体类型
    entity_examples = [
        EntityExample(
            text="Microsoft Corporation is headquartered in Washington State, USA.",
            entities=[
                Entity(text="Microsoft Corporation", type="organization", start=0, end=21),
                Entity(text="Washington State, USA", type="location", start=39, end=60)
            ]
        ),
        EntityExample(
            text="Bill Gates is the founder of Microsoft Corporation.",
            entities=[
                Entity(text="Bill Gates", type="person", start=0, end=10),
                Entity(text="Microsoft Corporation", type="organization", start=24, end=43)
            ]
        ),
        EntityExample(
            text="Google Inc. has offices in Mountain View, California.",
            entities=[
                Entity(text="Google Inc.", type="organization", start=0, end=11),
                Entity(text="Mountain View, California", type="location", start=30, end=55)
            ]
        ),
        EntityExample(
            text="Tim Cook is the CEO of Apple Inc.",
            entities=[
                Entity(text="Tim Cook", type="person", start=0, end=8),
                Entity(text="Apple Inc.", type="organization", start=25, end=35)
            ]
        ),
        EntityExample(
            text="Amazon was founded by Jeff Bezos in Seattle.",
            entities=[
                Entity(text="Amazon", type="organization", start=0, end=6),
                Entity(text="Jeff Bezos", type="person", start=20, end=30),
                Entity(text="Seattle", type="location", start=34, end=41)
            ]
        ),
        EntityExample(
            text="Facebook has headquarters in Menlo Park, California.",
            entities=[
                Entity(text="Facebook", type="organization", start=0, end=8),
                Entity(text="Menlo Park, California", type="location", start=26, end=48)
            ]
        )
    ]
    
    # 创建输入对象
    print("2. 创建输入数据...")
    ner_input = NERInput(
        sentence=text.strip(),
        entity_types=entity_types,
        examples=entity_examples,
        language="english",
        mode="sync",
        max_retries=3,
        timeout=30
    )
    print(f"   文本长度: {len(text)} 字符")
    print(f"   实体类型: {entity_types}")
    print(f"   示例数量: {len(entity_examples)}")
    print(f"   设定: 3-way {len(entity_examples)}-shot")
    
    # 执行NER预测
    print("3. 开始NER预测...")
    try:
        ner_output = wrapper.predict(ner_input)
        
        # 打印处理统计信息
        print("\n=== 处理结果 ===")
        print(f"处理时间: {ner_output.processing_time:.2f} 秒" if ner_output.processing_time else "处理时间: 无")
        print(f"识别实体数量: {len(ner_output.entities)}")
        print(f"置信度: {ner_output.confidence:.2f}" if ner_output.confidence else "置信度: 无")
        
        # 按类型统计实体
        entity_type_counts = {}
        for entity in ner_output.entities:
            entity_type = entity.type
            entity_type_counts[entity_type] = entity_type_counts.get(entity_type, 0) + 1
        
        print(f"实体类型分布: {entity_type_counts}")
        
        # 打印识别的实体
        print(f"\n=== 识别的实体 ===")
        if ner_output.entities:
            for i, entity in enumerate(ner_output.entities, 1):
                confidence_str = f" [置信度: {entity.confidence:.2f}]" if entity.confidence else ""
                print(f"{i}. {entity.text} ({entity.type}){confidence_str}")
        else:
            print("未识别到实体")
        
        # 打印模型信息（如果可用）
        if ner_output.model_info:
            print("\n=== 模型信息 ===")
            for key, value in ner_output.model_info.items():
                print(f"{key}: {value}")
        
        # 打印原始响应（如果可用，用于调试）
        if ner_output.raw_response:
            print("\n=== 原始响应 ===")
            print(f"原始响应长度: {len(ner_output.raw_response)} 字符")
            # 截断过长的响应
            if len(ner_output.raw_response) > 200:
                print(f"响应预览: {ner_output.raw_response[:200]}...")
            else:
                print(f"原始响应: {ner_output.raw_response}")
        
        # 检查错误
        if ner_output.error:
            print(f"\n=== 错误信息 ===")
            print(f"错误: {ner_output.error}")
        
        print("\n=== 集成测试完成 ===")
        
        # 基本断言以确保输出有效
        assert ner_output is not None
        assert hasattr(ner_output, 'entities')
        assert isinstance(ner_output.entities, list)
        assert hasattr(ner_output, 'processing_time') or ner_output.processing_time is None
        assert hasattr(ner_output, 'confidence') or ner_output.confidence is None
        assert hasattr(ner_output, 'model_info') or ner_output.model_info is None
        assert hasattr(ner_output, 'raw_response') or ner_output.raw_response is None
        assert hasattr(ner_output, 'error') or ner_output.error is None
        
        # 如果有实体，验证其结构
        for entity in ner_output.entities:
            assert hasattr(entity, 'text')
            assert hasattr(entity, 'type')
            assert hasattr(entity, 'start')
            assert hasattr(entity, 'end')
            assert isinstance(entity.text, str)
            assert isinstance(entity.type, str)
            assert isinstance(entity.start, int)
            assert isinstance(entity.end, int)
        
    except Exception as e:
        print(f"预测过程中发生错误: {e}")
        print(f"错误类型: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    # 直接运行测试
    test_tpl_ner_end_to_end()