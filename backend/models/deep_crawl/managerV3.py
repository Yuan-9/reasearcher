import os
import json
import re
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

# 假设导入依然存在
from backend.models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from backend.models.Chatbots.zhipu_chatbot import ZhiPuChatBot
from backend.models.deep_crawl.utils.url_reader.crawl4ai_url_reader import Crawl4AiReader, ContentFormat
from backend.models.deep_crawl.utils.searcher.duckduckgo_searcher import DDGSSearcher


class DeepCrawlManager:
    def __init__(self, storage_path):
        self.storage_path = storage_path
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        self.bot = VolcEngineChatBot()  # 用于提取衍生关键词
        self.filter_bot = ZhiPuChatBot()  # 用于并行清洗分类
        self.searcher = DDGSSearcher(config={"max_results": 5})
        self.reader = Crawl4AiReader()
        self.visited_urls = set()

    def _classify_segment(self, keyword, segment):
        """核心分类逻辑：保持不变，通过分类过滤无关内容"""
        if len(segment.strip()) < 10:
            return None

        prompt = f"""
        Analyze the text segment based on the researcher "{keyword}".
        Classify the segment into ONE of the following categories:

        1. "DIRECT_INFO": The text contains direct academic or professional facts about "{keyword}" (e.g., bio, publications, affiliations, expertise).
        2. "POTENTIAL_URL": The text contains or refers to links/sources that likely lead to more info about "{keyword}".
        3. "IRRELEVANT": No meaningful connection or purely navigational/advertisement text.

        Output MUST be a JSON object:
        {{
            "category": "DIRECT_INFO" | "POTENTIAL_URL" | "IRRELEVANT",
            "reason": "Brief justification",
            "extracted_urls": ["url1", "url2"]
        }}

        Text:
        {segment}
        """

        try:
            response_str = self.filter_bot.send_single_sync(prompt).strip()
            if "```json" in response_str:
                response_str = response_str.split("```json")[1].split("```")[0].strip()

            res_json = json.loads(response_str)
            return {
                "category": res_json.get("category", "IRRELEVANT"),
                "content": segment,
                "urls": res_json.get("extracted_urls", [])
            }
        except Exception as e:
            logger.error(f"分类解析出错: {e}")
            logger.error(f"用户输入: {prompt}")
            logger.error(f"LLM输出: {response_str}")
            return None

    def _process_content(self, keyword, full_text):
        """并行处理段落并分拣"""
        segments = [s.strip() for s in full_text.split('\n') if s.strip()]
        direct_info_buffer = []
        new_found_urls = []

        logger.info(f"正在分类处理 {len(segments)} 个段落...")

        with ThreadPoolExecutor(max_workers=150) as executor:
            futures = [executor.submit(self._classify_segment, keyword, seg) for seg in segments]
            for future in as_completed(futures):
                result = future.result()
                if not result:
                    continue

                cat = result["category"]
                if cat == "DIRECT_INFO":
                    direct_info_buffer.append(result["content"])

                if cat in ["DIRECT_INFO", "POTENTIAL_URL"] and result["urls"]:
                    new_found_urls.extend(result["urls"])

        return "\n\n".join(direct_info_buffer), list(set(new_found_urls))

    def _extract_derivative_keywords(self, keyword, text):
        """从聚合后的相关文本中提取下一轮的关键词"""
        prompt = f"""
        Task: Extract new search entities from the following text about "{keyword}".
        Look for: specific project names, research labs, frequent collaborators, or specialized sub-fields.

        Output MUST be a JSON object:
        {{
            "derivative_keywords": ["keyword1", "keyword2"]
        }}

        Text:
        {text}
        """
        try:
            response_str = self.bot.send_single_sync(prompt).strip()
            if "```json" in response_str:
                response_str = response_str.split("```json")[1].split("```")[0].strip()
            return json.loads(response_str).get("derivative_keywords", [])
        except Exception as e:
            logger.error(f"提取关键词失败: {e}")
            return []

    def run(self, keyword, max_loops=2):
        current_keywords = [keyword]
        pending_url_pool = set()

        for loop_round in range(1, max_loops + 1):
            logger.info(f"=== 第 {loop_round} 轮开始 ===")

            for kw in current_keywords:
                search_res = self.searcher.search(query=kw)
                for item in search_res.get('results', []):
                    pending_url_pool.add(item['url'])

            next_round_urls = []
            next_round_keywords = []
            urls_to_process = [u for u in pending_url_pool if u not in self.visited_urls]
            pending_url_pool.clear()

            for url in urls_to_process:
                # --- 开始计时 ---
                start_time = time.time()

                self.visited_urls.add(url)
                logger.info(f"正在爬取: {url}")

                crawl_res = self.reader.read(url=url, format=ContentFormat.MARKDOWN)
                if "error" in crawl_res:
                    continue

                # 1. 分类与过滤 (逐句精析)
                relevant_text, extracted_urls = self._process_content(keyword, crawl_res.get('content', ''))

                # 2. 收集潜在 URL 种子
                if extracted_urls:
                    for e_url in extracted_urls:
                        if e_url.startswith("http") and e_url not in self.visited_urls:
                            next_round_urls.append(e_url)

                # 3. 处理已清洗的文本
                if len(relevant_text.strip()) > 50:
                    # 提取下一轮关键词 (这部分也计入处理时间)
                    new_kws = self._extract_derivative_keywords(keyword, relevant_text)
                    next_round_keywords.extend(new_kws)

                    # --- 计算总耗时 ---
                    elapsed_time = time.time() - start_time

                    # 直接保存相关信息，并传入耗时
                    self._save_to_disk(keyword, url, relevant_text, elapsed_time)
                else:
                    # 即使没保存，也可以记录一下未命中目标内容的耗时
                    elapsed_time = time.time() - start_time
                    logger.info(f"URL 处理完毕但无相关内容，耗时: {elapsed_time:.2f}s")

            current_keywords = list(set(next_round_keywords))
            pending_url_pool.update(next_round_urls)

            if not current_keywords and not pending_url_pool:
                logger.info("无新线索，停止任务")
                break

    def _save_to_disk(self, keyword, url, content, duration):
        """保存已过滤的相关文本，并写入耗时"""
        # 生成唯一的文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        # 截取 URL 的关键部分避免路径过长
        url_snippet = re.sub(r'\W+', '_', url)[-20:]
        filename = f"{keyword}_{timestamp}_{url_snippet}.txt"

        file_path = os.path.join(self.storage_path, filename)
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"Source URL: {url}\n")
                f.write(f"Processed Date: {datetime.now().isoformat()}\n")
                # 写入耗时
                f.write(f"Total Time Elapsed: {duration:.2f} seconds\n")
                f.write("=" * 30 + "\n")
                f.write(content)
            logger.success(f"已保存清洗后的相关信息: {filename} (耗时: {duration:.2f}s)")
        except Exception as e:
            logger.error(f"保存文件失败: {e}")