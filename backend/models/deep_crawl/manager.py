from datetime import datetime
import os
from backend.models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from backend.models.deep_crawl.utils.url_reader.crawl4ai_url_reader import Crawl4AiReader, ContentFormat
from backend.models.deep_crawl.utils.searcher.duckduckgo_searcher import DDGSSearcher

import os
import json
import time
from loguru import logger


class DeepCrawlManager:
    def __init__(self, api_key, model_name, storage_path,debug_information=False):
        self.storage_path = storage_path
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        # 初始化工具
        self.bot = VolcEngineChatBot(
            api_key=api_key,
            model=model_name,
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            debug_information=debug_information
        )
        self.searcher = DDGSSearcher(config={"max_results": 5})
        self.reader = Crawl4AiReader(config={"headless": True})
        self.debug_information = debug_information
        self.visited_urls = set()  # 避免重复抓取

    def run(self, keyword, max_loops=3):
        """
        核心执行流
        """
        # 1. 初始关键词
        current_keywords = [f"{keyword}"]

        for loop_round in range(1, max_loops + 1):
            logger.info(f"开始第 {loop_round} 轮搜索")
            if(self.debug_information):
                logger.debug(f"当前关键词: {current_keywords}")
            new_derived_keywords = []


            for kw in current_keywords:
                # 2. 搜索阶段
                search_res = self.searcher.search(query=kw)
                urls = [item['url'] for item in search_res.get('results', [])]

                for url in urls:
                    if url in self.visited_urls: continue
                    self.visited_urls.add(url)

                    # 3. 抓取阶段
                    crawl_res = self.reader.read(url=url, format=ContentFormat.MARKDOWN)
                    if "error" in crawl_res: continue

                    content = crawl_res['content']
                    if len(content) < 300: continue  # 过滤噪声短文

                    # 4. LLM 评分与提取阶段
                    try:
                        prompt = self._build_prompt(keyword, content)
                        # 使用 send_single_sync 保证单次独立处理
                        response_str = self.bot.send_single_sync(prompt)


                        # 假设返回的是标准JSON字符串
                        analysis = json.loads(response_str)
                        score = analysis.get("score", 0)

                        # 5. 存储与衍生
                        if score >= 7:  # 阈值过滤
                            self._save_to_disk(keyword, url,crawl_res, analysis)
                            # 收集衍生词用于下一轮
                            new_derived_keywords.extend(analysis.get("derivative_keywords", []))
                            logger.info(f"成功保存内容从 {url} (评分: {score})")
                        else:
                            logger.debug(f"相关性较低，丢弃 {url} (评分: {score})")

                    except Exception as e:
                        logger.error(f"使用LLM时出错: {e}")

            # 6. 更新下一轮关键词 (去重并限制数量)
            current_keywords = list(set(new_derived_keywords))
            # current_keywords=current_keywords[:5]
            if not current_keywords:
                logger.info("没有更多衍生关键词，停止搜索")
                break

    def _build_prompt(self, keyword, text):
        # 注入上述设计的 Prompt
        # ### 中文翻译注释：
        # ### 角色：学术数据分析师
        # ### 任务：评估并精炼与特定研究人员相关的文本。
        # ### 输入：目标、原始文本。
        # ### 要求：
        # 1.
        # 相关性评分：0 - 10分（基于人物履历、项目、研究的相关度）。
        # 2.
        # 衍生关键词：识别新的搜索项，如紧密合作者姓名、具体项目代号或文中提到的细分研究领域。
        # ### 输出格式：严格的JSON。
        return f"""
            ### Role: Academic Data Analyst
            ### Task: Evaluate and refine text related to a specific researcher.
            
            ### Input Data:
            - Target Person: {keyword}
            - Raw Text: {text}
            
            ### Requirements:
            1. Relevance Score: Rate from 0 to 10 based on how closely the text relates to the target person's biography, projects, research content, associated institutions, and related personnel.
            2. Derivative Search Terms: Identify new search directions mentioned in the text, such as further details regarding the target person's biography, projects, and research content, or information about close collaborators and affiliated institutions.
            
            ### Output Format (Strict JSON):
            {{
              "score": int,
              "derivative_keywords": ["keyword1", "keyword2"]
            }}
        """

    def _save_to_disk(self, keyword, url,crawl_res, data):
        # 生成唯一文件名
        filename = f"{keyword}_{int(datetime.now().strftime('%Y%m%d_%H%M%S'))}_{data['score']}_{hash(url) % 1000}.txt"
        file_path = os.path.join(self.storage_path, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"Source URL: {url}\n")
            f.write(f"Relevance Score: {data['score']}\n")
            f.write("-" * 20 + "\n")
            f.write(crawl_res['content'])