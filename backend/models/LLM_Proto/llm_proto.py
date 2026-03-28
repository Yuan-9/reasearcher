"""
LLM_Proto主模块

LLM_Proto是一个nwaykshot小样本关系抽取模型，由Waydown作为上层、hcrp作为下层。
Waydown输出给hcrp继续预测，实现更准确的关系抽取。

基本使用示例:
```python
from models.LLM_Proto import LLM_ProtoInference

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

print(f"预测关系: {result['relation']}, 置信度: {result['confidence']}")
```

使用真实API的示例:
```python
from models.LLM_Proto import LLM_ProtoInference
from models.Waydown.waydown_inference import WaydownInference
from models.HCRP_main.inference import HCRPInference
import os

# 真实API配置
volcengine_config = {
    "api_key": "your_api_key_here",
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

# 使用真实API进行预测
result = model.predict(
    sentence="Apple announced the new iPhone yesterday",
    entity1=entity1,
    entity2=entity2,
    candidate_relations=["producer", "founder"],
    examples=examples
)
```

异步预测示例:
```python
import asyncio
from models.LLM_Proto import LLM_ProtoInference

async def async_predict():
    model = LLM_ProtoInference()
    
    # 准备输入数据（同上）
    # ...
    
    # 异步预测
    result = await model.predict_async(
        sentence="Apple announced the new iPhone yesterday",
        entity1=entity1,
        entity2=entity2,
        candidate_relations=["producer", "founder"],
        examples=examples
    )
    
    print(f"预测关系: {result['relation']}, 置信度: {result['confidence']}")

# 运行异步预测
asyncio.run(async_predict())
```

批量预测示例:
```python
from models.LLM_Proto import LLM_ProtoInference

model = LLM_ProtoInference()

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
    }
]

# 批量预测
results = model.predict_batch(batch_data)

# 处理结果
for i, result in enumerate(results):
    print(f"样本 {i+1}: 预测关系={result['relation']}, 置信度={result['confidence']}")
```
"""

from .llm_proto_inference import LLM_ProtoInference

__all__ = ['LLM_ProtoInference']