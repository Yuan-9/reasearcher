# -*- coding: utf-8 -*-
from loguru import logger
from typing import Dict, List, Any, Optional

# 假设上面的 DDGS 源码在同一项目或已安装
from ddgs import DDGS
from backend.models.deep_crawl.utils.searcher.base_searcher import BaseSearcher


class DDGSSearcher(BaseSearcher):
    """
    基于 DDGS (Dux Distributed Global Search) 实现的搜索器
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 DDGS 搜索器

        Args:
            config: 配置参数，支持:
                - proxy: 代理地址 (str)
                - timeout: 超时时间 (int, 默认 10)
                - verify: 是否校验 SSL (bool, 默认 True)
                - max_results: 默认返回结果数 (int, 默认 10)
        """
        super().__init__(config)
        self.proxy = self.config.get("proxy")
        self.timeout = self.config.get("timeout", 10)
        self.verify = self.config.get("verify", True)
        self.default_max_results = self.config.get("max_results", 10)

        # 实例化 DDGS 核心类
        self._client = DDGS(
            proxy=self.proxy,
            timeout=self.timeout,
            verify=self.verify
        )

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        """
        执行 DuckDuckGo 聚合搜索

        Args:
            query: 搜索关键词
            **kwargs:
                - max_results: 本次搜索最大结果数
                - region: 地区 (如 'us-en', 'zh-cn')
                - safesearch: 安全搜索 (on, moderate, off)
                - timelimit: 时间限制 (d, w, m, y)
                - backend: 指定后端 (api, html, lite)

        Returns:
            包含 results 和 total_count 的字典
        """
        if not self.validate_query(query):
            logger.warning(f"无效查询: {query}")
            return {"results": [], "total_count": 0}

        max_results = kwargs.get("max_results", self.default_max_results)

        try:
            # 调用 DDGS 的 text 方法
            # 注意：DDGS 内部会处理并发和结果聚合
            raw_results = self._client.text(
                query,
                max_results=max_results,
                region=kwargs.get("region", "wt-wt"),
                safesearch=kwargs.get("safesearch", "moderate"),
                timelimit=kwargs.get("timelimit"),
                backend=kwargs.get("backend", "auto")
            )

            # 映射 DDGS 的字段到 BaseSearcher 期望的格式
            # DDGS 返回的字典通常包含: 'title', 'href', 'body'
            mapped_results = []
            for item in raw_results:
                mapped_results.append({
                    "title": item.get("title", ""),
                    "url": item.get("href", item.get("url", "")),  # DDGS 使用 href
                    "snippet": item.get("body", item.get("snippet", "")),  # DDGS 使用 body
                    "source": "DuckDuckGo"
                })

            # 使用基类的格式化方法进行最终处理
            formatted_results = self.format_results(mapped_results, max_results=max_results)

            return {
                "results": formatted_results,
                "total_count": len(formatted_results)
            }

        except Exception as e:
            logger.error(f"DDGS搜索错误: {str(e)}")
            # 根据需求可以抛出自定义异常或返回空结果
            return {"results": [], "total_count": 0}

