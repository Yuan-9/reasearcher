#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LLM_Proto使用示例

本脚本展示了如何使用LLM_Proto模型进行关系抽取，包括：
1. 基本使用方法
2. 异步预测
3. 批量预测
4. 使用真实API
"""

import asyncio
import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../'))

from models.LLM_Proto import LLM_ProtoInference


def basic_usage_example():
    """基本使用示例"""
    print("=" * 50)
    print("基本使用示例")
    print("=" * 50)
    
    # 初始化模型
    model = LLM_ProtoInference()
    
    # 创建实体
    entity1 = {"name": "Apple", "start": 0, "end": 5}
    entity2 = {"name": "iPhone", "start": 25, "end": 31}
    
    # 创建样例
    examples = {
        "producer": [
            {
                "sentence": "Samsung produces Galaxy phones",
                "entity1": {"name": "Samsung"},
                "entity2": {"name": "Galaxy"}
            }
        ],
        "founder": [
            {
                "sentence": "Steve Jobs founded Apple",
                "entity1": {"name": "Steve Jobs"},
                "entity2": {"name": "Apple"}
            }
        ]
    }
    
    # 预测关系
    result = model.predict(
        sentence="Apple announced the new iPhone yesterday",
        entity1=entity1,
        entity2=entity2,
        candidate_relations=["producer", "founder"],
        examples=examples
    )
    
    print(f"句子: Apple announced the new iPhone yesterday")
    print(f"实体1: {entity1['name']}, 实体2: {entity2['name']}")
    print(f"预测关系: {result['relation']}, 置信度: {result['confidence']:.4f}")
    print()


async def async_prediction_example():
    """异步预测示例"""
    print("=" * 50)
    print("异步预测示例")
    print("=" * 50)
    
    # 初始化模型
    model = LLM_ProtoInference()
    
    # 创建实体
    entity1 = {"name": "Steve", "start": 0, "end": 5}
    entity2 = {"name": "Apple", "start": 20, "end": 25}
    
    # 创建样例
    examples = {
        "producer": [
            {
                "sentence": "Samsung produces Galaxy phones",
                "entity1": {"name": "Samsung"},
                "entity2": {"name": "Galaxy"}
            }
        ],
        "founder": [
            {
                "sentence": "Steve Jobs founded Apple",
                "entity1": {"name": "Steve Jobs"},
                "entity2": {"name": "Apple"}
            }
        ]
    }
    
    # 异步预测
    result = await model.predict_async(
        sentence="Steve co-founded Apple in 1976",
        entity1=entity1,
        entity2=entity2,
        candidate_relations=["producer", "founder"],
        examples=examples
    )
    
    print(f"句子: Steve co-founded Apple in 1976")
    print(f"实体1: {entity1['name']}, 实体2: {entity2['name']}")
    print(f"预测关系: {result['relation']}, 置信度: {result['confidence']:.4f}")
    print()


def batch_prediction_example():
    """批量预测示例"""
    print("=" * 50)
    print("批量预测示例")
    print("=" * 50)
    
    # 初始化模型
    model = LLM_ProtoInference()
    
    # 创建样例
    examples = {
        "producer": [
            {
                "sentence": "Samsung produces Galaxy phones",
                "entity1": {"name": "Samsung"},
                "entity2": {"name": "Galaxy"}
            }
        ],
        "founder": [
            {
                "sentence": "Steve Jobs founded Apple",
                "entity1": {"name": "Steve Jobs"},
                "entity2": {"name": "Apple"}
            }
        ]
    }
    
    # 准备批量数据
    batch_data = [
        {
            'sentence': "Apple announced the new iPhone yesterday",
            'entity1': {"name": "Apple", "start": 0, "end": 5},
            'entity2': {"name": "iPhone", "start": 25, "end": 31},
            'candidate_relations': ["producer", "founder"],
            'examples': examples
        },
        {
            'sentence': "Steve co-founded Apple in 1976",
            'entity1': {"name": "Steve", "start": 0, "end": 5},
            'entity2': {"name": "Apple", "start": 20, "end": 25},
            'candidate_relations': ["producer", "founder"],
            'examples': examples
        },
        {
            'sentence': "Microsoft acquired GitHub for $7.5 billion",
            'entity1': {"name": "Microsoft", "start": 0, "end": 9},
            'entity2': {"name": "GitHub", "start": 19, "end": 25},
            'candidate_relations': ["producer", "founder"],
            'examples': examples
        }
    ]
    
    # 批量预测
    results = model.predict_batch(batch_data)
    
    # 处理结果
    for i, result in enumerate(results):
        print(f"样本 {i+1}:")
        print(f"  句子: {batch_data[i]['sentence']}")
        print(f"  实体1: {batch_data[i]['entity1']['name']}, 实体2: {batch_data[i]['entity2']['name']}")
        print(f"  预测关系: {result['relation']}, 置信度: {result['confidence']:.4f}")
        print()


def real_api_example():
    """使用真实API的示例"""
    print("=" * 50)
    print("使用真实API的示例")
    print("=" * 50)
    print("注意: 此示例需要有效的API密钥才能运行")
    print()
    
    try:
        from models.Waydown.waydown_inference import WaydownInference
        from models.HCRP_main.inference import HCRPInference
        
        # 真实API配置 - 请替换为您的实际API密钥
        volcengine_config = {
            "api_key": "your_api_key_here",  # 替换为您的实际API密钥
            "model": "deepseek-v3-1-terminus",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3"
        }
        
        # 初始化模型
        model = LLM_ProtoInference()
        
        # 替换为真实的推理实例
        model.waydown_inference = WaydownInference(
            chatbot_type="volcengine",
            chatbot_config=volcengine_config,
            m=2
        )
        
        # 获取HCRP模型路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        backend_dir = os.path.dirname(os.path.dirname(current_dir))
        hcrp_model_dir = os.path.join(backend_dir, 'models', 'HCRP-main')
        
        model.hcrp_inference = HCRPInference(model_dir=hcrp_model_dir, device='cuda')
        
        # 创建实体和样例（同上）
        entity1 = {"name": "Apple", "start": 0, "end": 5}
        entity2 = {"name": "iPhone", "start": 25, "end": 31}
        
        examples = {
            "producer": [
                {
                    "sentence": "Samsung produces Galaxy phones",
                    "entity1": {"name": "Samsung"},
                    "entity2": {"name": "Galaxy"}
                }
            ],
            "founder": [
                {
                    "sentence": "Steve Jobs founded Apple",
                    "entity1": {"name": "Steve Jobs"},
                    "entity2": {"name": "Apple"}
                }
            ]
        }
        
        # 使用真实API进行预测
        result = model.predict(
            sentence="Apple announced the new iPhone yesterday",
            entity1=entity1,
            entity2=entity2,
            candidate_relations=["producer", "founder"],
            examples=examples
        )
        
        print(f"句子: Apple announced the new iPhone yesterday")
        print(f"实体1: {entity1['name']}, 实体2: {entity2['name']}")
        print(f"预测关系: {result['relation']}, 置信度: {result['confidence']:.4f}")
        print()
        
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保Waydown和HCRP模型已正确安装")
    except Exception as e:
        print(f"运行错误: {e}")
        print("请检查API密钥是否正确")


def main():
    """主函数"""
    print("LLM_Proto使用示例")
    print("=" * 50)
    print()
    
    # 运行基本使用示例
    basic_usage_example()
    
    # 运行异步预测示例
    asyncio.run(async_prediction_example())
    
    # 运行批量预测示例
    batch_prediction_example()
    
    # 运行真实API示例
    real_api_example()


if __name__ == "__main__":
    main()