# -*- coding: utf-8 -*-
"""
搜索器基础接口

提供统一的搜索功能抽象接口，支持各种搜索服务的实现。
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
from loguru import logger


class BaseSearcher(ABC):
    """
    抽象搜索器基类，定义所有搜索器实现必须遵循的接口
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化搜索器
        
        Args:
            config: 搜索器配置参数
        """
        self.config = config or {}
    
    @abstractmethod
    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        """
        执行搜索
        
        Args:
            query: 搜索查询字符串
            **kwargs: 额外的搜索参数
            
        Returns:
            搜索结果字典，包含:
            - results: 搜索结果列表
            - total_count: 总结果数量
        """
        pass
    
    def validate_query(self, query: str) -> bool:
        """
        验证搜索查询的有效性
        
        Args:
            query: 搜索查询字符串
            
        Returns:
            查询是否有效
        """
        if not query or not isinstance(query, str):
            return False
        
        # 移除空白字符后检查长度
        query = query.strip()
        return len(query) > 0 and len(query) <= 1000
    
    def format_results(self, raw_results: List[Dict[str, Any]], 
                      max_results: int = 10) -> List[Dict[str, Any]]:
        """
        格式化搜索结果
        
        Args:
            raw_results: 原始搜索结果列表
            max_results: 最大返回结果数量
            
        Returns:
            格式化后的搜索结果列表，每个结果包含:
            - title: 结果标题
            - url: 结果链接
            - snippet: 结果摘要
            - source: 结果来源
        """
        formatted_results = []
        
        for i, result in enumerate(raw_results[:max_results]):
            formatted_result = {
                'title': result.get('title', ''),
                'url': result.get('url', ''),
                'snippet': result.get('snippet', ''),
                'source': result.get('source', 'unknown'),
                'rank': i + 1
            }
            formatted_results.append(formatted_result)
        
        return formatted_results