# 知识图谱提取器 (KnowledgeGraphExtraction)

该模块提供了一个统一的接口，用于从文档中提取知识图谱。它整合了TPL-NER模型（用于实体识别）和LLM-Proto模型（用于关系抽取），实现了从原始文本到结构化知识图谱的端到端处理。

## 功能特点

- **端到端处理**：从原始文档直接提取知识图谱三元组
- **模块化设计**：整合TPL-NER和LLM-Proto模型，提供统一接口
- **同步/异步支持**：支持同步和异步处理模式
- **批量处理**：支持批量处理多个文档
- **可配置参数**：支持自定义置信度阈值、句子长度等参数
- **灵活输入**：支持自定义实体类型、关系类型和样例

## 工作流程

1. 接收文档、实体类型、实体样例、关系类型和关系样例
2. 将文档拆分成合适长度的句子
3. 使用TPL-NER识别每句的实体
4. 生成所有可能的实体对
5. 对每个实体对使用LLM-Proto识别关系
6. 过滤低置信度的结果
7. 返回三元组列表

## 安装依赖

确保已安装以下依赖：

```bash
pip install nltk
pip install torch
pip install transformers
```

## 使用方法

### 基本用法

```python
from models.KnowledgeGraphExtraction import KnowledgeGraphExtractor, KGInput

# 初始化提取器
extractor = KnowledgeGraphExtractor()

# 准备输入数据
document = "苹果公司是一家总部位于美国加利福尼亚州库比蒂诺的跨国科技公司。"
entity_types = ["组织", "地点"]
entity_examples = [...]  # TPL-NER格式的实体样例
relation_types = ["总部位于"]
relation_examples = {...}  # LLM-Proto格式的关系统计

# 创建输入对象
kg_input = KGInput(
    document=document,
    entity_types=entity_types,
    entity_examples=entity_examples,
    relation_types=relation_types,
    relation_examples=relation_examples
)

# 提取知识图谱
kg_output = extractor.extract_knowledge_graph(kg_input)

# 输出结果
for triple in kg_output.triples:
    print(f"({triple.entity1}, {triple.relation}, {triple.entity2})")
```

### 异步用法

```python
import asyncio
from models.KnowledgeGraphExtraction import KnowledgeGraphExtractor, KGInput

async def async_extract():
    extractor = KnowledgeGraphExtractor()
    kg_input = KGInput(...)
    
    kg_output = await extractor.extract_knowledge_graph_async(kg_input)
    # 处理结果...

# 运行异步函数
asyncio.run(async_extract())
```

### 批量处理

```python
from models.KnowledgeGraphExtraction import KnowledgeGraphExtractor, KGInput

extractor = KnowledgeGraphExtractor()
kg_inputs = [KGInput(...), KGInput(...), ...]  # 多个输入

# 同步批量处理
kg_outputs = extractor.batch_extract_knowledge_graph(kg_inputs)

# 异步批量处理
kg_outputs = await extractor.batch_extract_knowledge_graph_async(kg_inputs)
```

## 数据格式

### 实体样例格式 (TPL-NER)

```python
entity_examples = [
    {
        "text": "微软公司由比尔·盖茨和保罗·艾伦创立于1975年。",
        "entities": [
            {"text": "微软公司", "type": "组织", "start": 0, "end": 4},
            {"text": "比尔·盖茨", "type": "人物", "start": 7, "end": 11},
            {"text": "1975年", "type": "时间", "start": 20, "end": 25}
        ]
    }
]
```

### 关系样例格式 (LLM-Proto)

```python
relation_examples = {
    "总部位于": [
        {
            "sentence": "微软总部位于美国华盛顿州雷德蒙德。",
            "entity1": {"name": "微软", "start": 0, "end": 2},
            "entity2": {"name": "美国华盛顿州雷德蒙德", "start": 7, "end": 18}
        }
    ]
}
```

## 配置参数

可以通过`KGExtractorConfig`类自定义配置参数：

```python
from models.KnowledgeGraphExtraction.config import KGExtractorConfig

config = KGExtractorConfig(
    default_confidence_threshold=0.6,  # 默认置信度阈值
    max_sentence_length=300,           # 最大句子长度
    max_entity_pairs=20,               # 每个句子处理的最大实体对数
    batch_size=8,                      # 批处理大小
    device="cpu"                       # 使用的设备
)

extractor = KnowledgeGraphExtractor(config)
```

## 输出格式

输出为`KGOutput`对象，包含以下字段：

- `triples`: 提取的三元组列表
- `entities`: 识别出的实体列表
- `sentences`: 处理的句子列表
- `processing_time`: 处理时间（秒）

每个三元组包含以下字段：

- `entity1`: 第一个实体
- `relation`: 实体间的关系
- `entity2`: 第二个实体
- `confidence`: 置信度分数 (0-1)
- `sentence`: 原始句子（可选）
- `entity1_pos`: 实体1在句子中的位置（可选）
- `entity2_pos`: 实体2在句子中的位置（可选）

## 示例

运行示例代码：

```bash
python models/KnowledgeGraphExtraction/example.py
```

这将运行一个完整的示例，展示如何使用知识图谱提取器从文档中提取三元组。

## 注意事项

1. 确保TPL-NER和LLM-Proto模型已正确安装和配置
2. 实体样例和关系样例的格式必须符合相应模型的要求
3. 对于长文档，建议适当设置`max_sentence_length`和`max_entity_pairs`参数以避免性能问题
4. 置信度阈值应根据具体应用场景调整

## API参考

### KnowledgeGraphExtractor

主要的提取器类，提供以下方法：

- `extract_knowledge_graph(kg_input: KGInput) -> KGOutput`: 同步提取知识图谱
- `extract_knowledge_graph_async(kg_input: KGInput) -> KGOutput`: 异步提取知识图谱
- `batch_extract_knowledge_graph(kg_inputs: List[KGInput]) -> List[KGOutput]`: 同步批量提取
- `batch_extract_knowledge_graph_async(kg_inputs: List[KGInput]) -> List[KGOutput]`: 异步批量提取

### 数据模型

- `Triple`: 表示知识图谱三元组
- `KGInput`: 知识图谱提取的输入数据
- `KGOutput`: 知识图谱提取的输出数据
- `KGExtractorConfig`: 提取器配置类