import os
import json
import re
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

# 假设导入依然存在
from backend.models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from backend.models.Chatbots.zhipu_chatbot import ZhiPuChatBot
from backend.models.deep_crawl.utils.url_reader.crawl4ai_url_reader import Crawl4AiReader, ContentFormat
from backend.models.deep_crawl.utils.searcher.duckduckgo_searcher import DDGSSearcher


class DeepCrawlManager:
    def __init__(self, storage_path, max_zhipu_concurrency=180, max_volc_concurrency=5):
        self.storage_path = storage_path
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        self.bot = VolcEngineChatBot()
        self.filter_bot = ZhiPuChatBot()
        self.searcher = DDGSSearcher(config={"max_results": 5})
        self.reader = Crawl4AiReader()
        self.visited_urls = set()

        # 使用信号量控制 LLM 并发访问总数
        self.zhipu_semaphore = threading.Semaphore(max_zhipu_concurrency)
        self.volc_semaphore = threading.Semaphore(max_volc_concurrency)

    def _classify_segment(self, keyword, segment):
        """Step 1: Classification & Filtering (English Prompt)"""
        if len(segment.strip()) < 10:
            return None

        prompt = f"""
        Task: Analyze the following text segment related to the researcher/entity "{keyword}".
        Requirement: Classify the segment into ONE of the following categories:

        1. "DIRECT_INFO": Contains specific academic/professional facts (e.g., biography, publications, affiliations, expertise).
        2. "POTENTIAL_URL": Refers to links or sources likely containing more information about "{keyword}".
        3. "IRRELEVANT": Navigation text, ads, or content unrelated to "{keyword}".

        Output MUST be a JSON object:
        {{
            "category": "DIRECT_INFO" | "POTENTIAL_URL" | "IRRELEVANT",
            "reason": "Brief justification in English",
            "extracted_urls": ["url1", "url2"]
        }}

        Text:
        {segment}
        """

        # 使用信号量限制并发
        with self.zhipu_semaphore:
            try:
                response_str = ""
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
                logger.error(f"Classification failed: {e}")
                logger.error(f"prompt: {prompt}")
                if response_str:
                    logger.error(f"response_str: {response_str}")
                return None

    def _refine_for_extraction(self, keyword, raw_content):
        """Step 2: Knowledge Refinement for NER/RE (English Prompt)"""
        if not raw_content.strip():
            return ""

        prompt = f"""
        Task: Refine and normalize the following unstructured text about "{keyword}" to prepare for downstream Named Entity Recognition (NER) and Relation Extraction (RE).

        Guidelines:
        1. Anaphora Resolution: Replace pronouns (e.g., "he", "she", "the professor", "the researcher") with the specific entity name "{keyword}" or the relevant organization name.
        2. Noise Removal: Eliminate oral expressions, transitional phrases, decorative adjectives, and web artifacts.
        3. Fact Preservation: Strictly keep dates, titles, project names, publication titles, collaborators, and technical terms.
        4. Sentence Simplification: Decompose complex sentences into clear, declarative "Subject-Verb-Object" statements.
        5. Zero Hallucination: Do NOT add any information not present in the source text.

        Output MUST be a JSON object:
        {{
            "content": "Normalized text content here..."
        }}

        Source Text:
        {raw_content}
        """

        with self.zhipu_semaphore:
            try:
                response_str = self.filter_bot.send_single_sync(prompt).strip()
                if "```json" in response_str:
                    response_str = response_str.split("```json")[1].split("```")[0].strip()

                res_json = json.loads(response_str)
                logger.debug("重写之前："+prompt)
                logger.debug("重写之后："+raw_content)
                return res_json.get("content", "")
            except Exception as e:
                logger.error(f"Refinement failed: {e}")
                return raw_content

    def _process_content(self, keyword, full_text):
        """Parallel processing of segments using ThreadPool + Semaphore"""
        segments = [s.strip() for s in full_text.split('\n\n') if s.strip()]
        direct_info_buffer = []
        new_found_urls = []

        logger.info(f"Classifying {len(segments)} segments...")

        # 这里使用较大的线程池，但实际限流由信号量控制
        with ThreadPoolExecutor(max_workers=50) as executor:
            futures = [executor.submit(self._classify_segment, keyword, seg) for seg in segments]
            for future in as_completed(futures):
                result = future.result()
                if not result:
                    continue

                if result["category"] == "DIRECT_INFO":
                    direct_info_buffer.append(result["content"])

                if result["category"] in ["DIRECT_INFO", "POTENTIAL_URL"] and result["urls"]:
                    new_found_urls.extend(result["urls"])

        return "\n\n".join(direct_info_buffer), list(set(new_found_urls))

    def _extract_derivative_keywords(self, keyword, text):
        """Extract next-round search keywords (English Prompt)"""
        prompt = f"""
        Task: Extract new search entities from the following refined text about "{keyword}".
        Focus on: Specific project names, research labs, key collaborators, or specialized sub-fields.

        Output MUST be a JSON object:
        {{
            "derivative_keywords": ["keyword1", "keyword2"]
        }}

        Text:
        {text}
        """
        with self.volc_semaphore:
            try:
                response_str = self.bot.send_single_sync(prompt).strip()
                if "```json" in response_str:
                    response_str = response_str.split("```json")[1].split("```")[0].strip()
                return json.loads(response_str).get("derivative_keywords", [])
            except Exception as e:
                logger.error(f"Keyword extraction failed: {e}")
                return []

    def run(self, root_keyword, max_loops=2):
        current_keywords = [root_keyword]
        pending_url_pool = set()

        for loop_round in range(1, max_loops + 1):
            logger.info(f"=== Round {loop_round} Started ===")

            for kw in current_keywords:
                search_res = self.searcher.search(query=kw)
                for item in search_res.get('results', []):
                    pending_url_pool.add(item['url'])

            next_round_urls = []
            next_round_keywords = []
            urls_to_process = [u for u in pending_url_pool if u not in self.visited_urls]
            pending_url_pool.clear()

            # 处理每个 URL (此处也可以改为并行，但为了日志清晰保持串行爬取)
            for url in urls_to_process:
                start_time = time.time()
                self.visited_urls.add(url)
                logger.info(f"Crawling: {url}")

                crawl_res = self.reader.read(url=url, format=ContentFormat.MARKDOWN)
                if "error" in crawl_res:
                    continue

                # 1. 粗筛分类
                relevant_raw, extracted_urls = self._process_content(root_keyword, crawl_res.get('content', ''))

                # 2. 收集 URL 种子
                if extracted_urls:
                    for e_url in extracted_urls:
                        if e_url.startswith("http") and e_url not in self.visited_urls:
                            next_round_urls.append(e_url)

                # 3. 如果有 DIRECT_INFO，进行二次清洗规整
                if len(relevant_raw.strip()) > 50:
                    logger.info(f"Refining content for KG extraction from {url}...")
                    refined_text = self._refine_for_extraction(root_keyword, relevant_raw)

                    # 4. 提取关键词
                    new_kws = self._extract_derivative_keywords(root_keyword, refined_text)
                    next_round_keywords.extend(new_kws)

                    elapsed_time = time.time() - start_time
                    self._save_to_disk(root_keyword, url, refined_text, elapsed_time)
                else:
                    elapsed_time = time.time() - start_time
                    logger.info(f"No direct info found, elapsed: {elapsed_time:.2f}s")

            current_keywords = list(set(next_round_keywords))
            pending_url_pool.update(next_round_urls)

            if not current_keywords and not pending_url_pool:
                logger.info("No more leads found. Task stopped.")
                break

    def _save_to_disk(self, keyword, url, content, duration):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        url_snippet = re.sub(r'\W+', '_', url)[-20:]
        filename = f"{keyword}_{timestamp}_{url_snippet}.txt"
        file_path = os.path.join(self.storage_path, filename)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"Source: {url}\n")
                f.write(f"Processed: {datetime.now().isoformat()}\n")
                f.write(f"Total Time: {duration:.2f}s\n")
                f.write("-" * 50 + "\n")
                f.write(content)
            logger.success(f"Saved refined data: {filename}")
        except Exception as e:
            logger.error(f"Save failed: {e}")