# LLM_Proto: 小样本关系抽取模型

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

LLM_Proto是一个n-way-shot小样本关系抽取模型，采用双层架构设计，由Waydown作为上层、HCRP作为下层。Waydown输出给HCRP继续预测，实现更准确的关系抽取。

## 🚀 特性

- **小样本学习**: 支持少样本甚至零样本关系抽取
- **双层架构**: 结合Waydown和HCRP两个模型的优势
- **多种预测模式**: 支持同步、异步和批量预测
- **灵活的输入格式**: 统一的输入接口，简化使用流程
- **高精度**: 通过双层模型级联提升关系抽取精度

## 📁 项目结构

```
LLM_Proto/
├── __init__.py                 # 包初始化文件
├── llm_proto_inference.py      # 主要推理接口
├── data_converter.py           # 数据格式转换器
├── llm_proto.py                # 主模块文件
└── README.md                   # 项目文档
```

## 🔧 安装

### 依赖要求

- Python 3.7+
- PyTorch 1.9+
- 其他依赖见 `requirments.txt`

### 安装步骤

1. 克隆项目到本地：
```bash
git clone <repository_url>
cd reasearcher/backend
```

2. 安装依赖：
```bash
pip install -r requirments.txt
```

3. 确保以下模型已正确安装：
   - Waydown模型 (`models/Waydown/`)
   - HCRP模型 (`models/HCRP-main/`)

## 📖 使用方法

### 基本用法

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

### 异步预测

```python
import asyncio

async def async_predict():
    # 初始化模型
    model = LLM_ProtoInference()
    
    # 创建实体和样例（同上）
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

### 批量预测

```python
# 初始化模型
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

### 使用真实API

```python
from models.LLM_Proto import LLM_ProtoInference
from models.Waydown.waydown_inference import WaydownInference
from models.HCRP_main.inference import HCRPInference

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
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(os.path.dirname(current_dir))
hcrp_model_dir = os.path.join(backend_dir, 'models', 'HCRP-main')

model.hcrp_inference = HCRPInference(model_dir=hcrp_model_dir, device='cuda')

# 使用真实API进行预测（代码同上）
result = model.predict(
    sentence="Apple announced the new iPhone yesterday",
    entity1=entity1,
    entity2=entity2,
    candidate_relations=["producer", "founder"],
    examples=examples
)
```

## 🏗️ 架构设计

LLM_Proto采用双层架构设计：

1. **上层 - Waydown模型**:
   - 基于大语言模型的小样本关系抽取
   - 支持多种大语言模型后端（VolcEngine、OpenAI等）
   - 输出候选关系和初步预测结果

2. **下层 - HCRP模型**:
   - 基于BERT的关系抽取模型
   - 接收Waydown的输出作为输入
   - 进行精细化的关系分类

3. **数据转换器**:
   - 负责Waydown输出与HCRP输入之间的格式转换
   - 确保两个模型能够协同工作

## 📊 API 参考

### LLM_ProtoInference 类

#### 初始化参数

- `waydown_model_dir` (str, 可选): Waydown模型目录路径，默认为当前目录下的Waydown
- `hcrp_model_dir` (str, 可选): HCRP模型目录路径，默认为当前目录下的HCRP-main
- `device` (str, 可选): 计算设备，默认为'cuda'

#### 主要方法

##### predict()

同步预测两个实体之间的关系。

**参数:**
- `sentence` (str): 待预测的句子
- `entity1` (Dict[str, Any]): 第一个实体信息，包含name和可选的start、end位置
- `entity2` (Dict[str, Any]): 第二个实体信息，包含name和可选的start、end位置
- `candidate_relations` (List[str]): 候选关系名称列表
- `examples` (Dict[str, List[Dict]]): 每个关系的样例数据

**返回:**
- `Dict[str, Any]`: 包含预测结果和置信度的字典，格式为 {'relation': str, 'confidence': float}

##### predict_async()

异步预测两个实体之间的关系。参数和返回值与predict()相同。

##### predict_batch()

批量预测关系。

**参数:**
- `batch_data` (List[Dict[str, Any]]): 批量数据，每个元素包含sentence, entity1, entity2, candidate_relations, examples

**返回:**
- `List[Dict[str, Any]]`: 批量预测结果，每个元素格式为 {'relation': str, 'confidence': float}

### DataConverter 类

数据转换器，负责Waydown输出与HCRP输入之间的格式转换。

#### 主要方法

##### waydown_output_to_hcrp_input()

将Waydown输出转换为HCRP输入格式。

##### unified_input_to_waydown_format()

将统一输入格式转换为Waydown所需的episode格式。

##### hcrp_output_to_unified_format()

将HCRP输出转换为统一格式。

## 🧪 测试

运行测试：

```bash
# 运行所有测试
python -m pytest tests/models/LLM_Proto/test_llm_proto.py -v

# 运行Mock测试
python -m pytest tests/models/LLM_Proto/test_llm_proto.py::TestLLM_ProtoInference -v

# 运行真实API测试
python -m pytest tests/models/LLM_Proto/test_llm_proto.py::TestLLM_ProtoInferenceWithRealAPI -v
```

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 📄 许可证

本项目采用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

- 感谢Waydown和HCRP模型的原作者
- 感谢所有为这个项目做出贡献的开发者

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 提交Issue: [项目Issues页面](<repository_url>/issues)
- 邮箱: [your-email@example.com]

---

**注意**: 使用真实API需要配置相应的API密钥，请确保妥善保管您的密钥信息。