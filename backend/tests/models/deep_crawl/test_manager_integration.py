import unittest
import os
import shutil
import glob
from dotenv import load_dotenv
from sympy import false
from loguru import logger

from backend. models.deep_crawl.managerV5 import DeepCrawlManager

class TestDeepCrawlIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """测试前的环境准备"""
        cls.test_storage_path = "./test_output_corpus"
        load_dotenv()

        # 确保清理旧的测试数据
        if os.path.exists(cls.test_storage_path):
            shutil.rmtree(cls.test_storage_path)

    def test_end_to_end_flow(self):
        """
        测试全链路：从搜索到存储的完整闭环
        """
        # 1. 初始化处理器
        processor = DeepCrawlManager(
            storage_path=self.test_storage_path
        )

        # 2. 执行爬取任务
        # 我们选择一个著名的科学家，确保第一轮搜索就有高价值内容
        keyword = "颜宁 清华大学 深圳医学科学院"

        logger.info(f"\n[Test] Starting integration test for: {keyword}")

        processor.run(root_keyword=keyword,max_loops=2)

    @classmethod
    def tearDownClass(cls):
        """测试后的清理（可选，如果想保留结果查看可以注释掉这行）"""
        # shutil.rmtree(cls.test_storage_path)
        pass

