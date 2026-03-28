#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Crawl4Ai URL Reader 简单测试
"""

import sys
import os
from pathlib import Path

from backend.models.deep_crawl.utils.url_reader.crawl4ai_url_reader import Crawl4AiReader, ContentFormat


class TestCrawl4AiSimple:
    """Crawl4Ai URL Reader 简单测试类"""

    def test_simple_usage(self):
        """最简单的使用测试"""
        print("\n=== Testing Crawl4AiReader Simple Usage ===")

        config = {
            "timeout": 60,
            "headers": {"User-Agent": "MyCustomBot/1.0"}
        }

        reader = Crawl4AiReader(config)

        # 1. 读取为 Markdown (适合 LLM)
        result_md = reader.read(
            "https://web.archive.org/web/20231126215722/http://casad.cas.cn/yszx/yszx2023/tzgg/202311/t20231122_4986678.html",
            format=ContentFormat.MARKDOWN
        )
        print("Markdown Content Length:", len(result_md['content']))
        print("Markdown Content :\n", result_md['content'])
        print("✓ Simple usage test completed")

        segments = [s.strip() for s in result_md['content'].split('\n\n') if s.strip()]

        print(f"\n--- Total Segments Found: {len(segments)} ---")
        for i, segment in enumerate(segments, 1):
            print(f"[{i}] " + "=" * 50)
            print(segment)
            print("-" * 60)


