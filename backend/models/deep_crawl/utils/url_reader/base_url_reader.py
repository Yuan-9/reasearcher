# -*- coding: utf-8 -*-
"""
URL读取器基础接口

提供统一的URL内容读取功能抽象接口，支持各种格式的内容返回。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union
from enum import Enum
from loguru import logger


class ContentFormat(Enum):
    """
    内容格式枚举
    """
    TEXT = "text"
    HTML = "html"
    MARKDOWN = "markdown"


class BaseUrlReader(ABC):
    """
    抽象URL读取器基类，定义所有URL读取器实现必须遵循的接口
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化URL读取器
        
        Args:
            config: 读取器配置参数
        """
        self.config = config or {}
        self.default_timeout = self.config.get('timeout', 30)
        self.default_headers = self.config.get('headers', {})
    
    @abstractmethod
    def read(self, url: str, format: ContentFormat = ContentFormat.HTML, 
             **kwargs) -> Dict[str, Any]:
        """
        读取URL内容
        
        Args:
            url: 要读取的URL
            format: 期望的内容格式
            **kwargs: 额外的读取参数
            
        Returns:
            读取结果字典，包含:
            - content: 读取的内容
        """
        pass
    
    def validate_url(self, url: str) -> bool:
        """
        验证URL的有效性
        
        Args:
            url: 要验证的URL
            
        Returns:
            URL是否有效
        """
        if not url or not isinstance(url, str):
            return False
        
        # 基本的URL格式验证
        url = url.strip()
        if len(url) > 2048:  # 限制URL长度
            return False
        
        # 检查是否以http://或https://开头
        return url.startswith(('http://', 'https://'))
    
