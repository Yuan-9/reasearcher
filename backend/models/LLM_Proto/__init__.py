"""
LLM_Proto模型包

LLM_Proto是一个nwaykshot小样本关系抽取模型，由Waydown作为上层、hcrp作为下层。
Waydown输出给hcrp继续预测，实现更准确的关系抽取。
"""

from .llm_proto_inference import LLM_ProtoInference

__all__ = ['LLM_ProtoInference']