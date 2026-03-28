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

# NER、RE步骤的前置类，用于收集有价值的信息
class DeepCrawlManager:
    def __init__(self, storage_path, task_id=None, task_service=None, max_zhipu_concurrency=180, max_volc_concurrency=5):
        self.storage_path = storage_path
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        self.bot = VolcEngineChatBot()
        self.filter_bot = ZhiPuChatBot()
        self.searcher = DDGSSearcher(config={"max_results": 5})
        self.reader = Crawl4AiReader()
        self.visited_urls = set()
        
        # 进度跟踪相关
        self.task_id = task_id
        self.task_service = task_service
        self.url_processing_times = []
        self.total_articles_processed = 0
        self.total_articles_pending = 0

        # 使用信号量控制 LLM 并发访问总数
        self.zhipu_semaphore = threading.Semaphore(max_zhipu_concurrency)
        self.volc_semaphore = threading.Semaphore(max_volc_concurrency)
        
        # 添加类级别的线程池实例
        self.llm_thread_pool = ThreadPoolExecutor(max_workers=10, thread_name_prefix="LLMThread")
        self.segment_thread_pool = ThreadPoolExecutor(max_workers=50, thread_name_prefix="SegmentThread")
        
        logger.info(f"Created thread pools: llm_thread_pool={self.llm_thread_pool._max_workers}, segment_thread_pool={self.segment_thread_pool._max_workers}")

    def _is_page_relevant(self, keyword, full_text):
        """
        Step 0: Page-level Pre-screening (Coarse Filter)
        判断整篇网页内容是否与目标人物/实体高度相关。
        """
        if not full_text or len(full_text.strip()) < 100:
            return False

        # 为了节省 Token，只取网页的前 4000 个字符进行快速判断
        preview_text = full_text[:4000]

        prompt = f"""
        Task: Determine if the following web content contains valuable academic or professional information about the researcher/entity "{keyword}".

        Criteria for RELEVANT:
        - Biography, CV, academic positions, or department listings.
        - Publication lists, research projects, or lab descriptions.
        - Awards, news coverage, or professional social profiles (LinkedIn, ResearchGate).
        - Mentions of "{keyword}" in a professional context.

        Criteria for IRRELEVANT:
        - General university landing pages without specific details of "{keyword}".
        - Search engine results pages (SERPs).
        - Generic news sites where the name is only mentioned in a sidebar or footer.
        - 404 pages or "Access Denied" messages.

        Output MUST be a JSON object:
        {{
            "is_relevant": true | false,
            "confidence": 0-1,
            "brief_reason": "Reason in English"
        }}

        Web Content (Snippet):
        {preview_text}
        """

        with self.zhipu_semaphore:
            try:
                response_str = ""
                # 使用共享线程池，添加超时控制
                future = self.llm_thread_pool.submit(self.filter_bot.send_single_sync, prompt)
                response_str = future.result(timeout=30).strip()  # 30秒超时
                if "```json" in response_str:
                    response_str = response_str.split("```json")[1].split("```")[0].strip()

                res_json = json.loads(response_str)
                is_relevant = res_json.get("is_relevant", False)
                logger.info(
                    f"Page Pre-screening: {'RELEVANT' if is_relevant else 'IRRELEVANT'} (Reason: {res_json.get('brief_reason')})")
                return is_relevant
            except Exception as e:
                logger.error(f"Pre-screening failed: {e}")
                # 容错处理：如果判断失败，默认允许继续处理，以免漏掉重要信息
                return True

    def get_essential_queries(self,name: str):
        """
        生成科研人物深度搜索的最必要模板
        """
        # 1. 核心身份与学术主页
        bio_identity_templates = [
            f'{name} homepage',
            f'{name} official website',
            f'{name} CV',
            f'{name} Curriculum Vitae',
            f'{name} University',
            f'{name} Institute',
            f'{name} LinkedIn',
            f'{name} ORCID',
        ]

        # 2. 研究方向与学术产出
        publications_research_templates = [
            f'{name} Google Scholar',
            f'{name} ResearchGate',
            f'{name} PubMed',
            f'{name} arXiv',
            f'{name} IEEE Xplore',
            f'{name} publications',
            f'{name} selected papers',
            f'{name} dblp',
            f'{name} Web of Science',
            f'{name} Scopus',
            f'{name} research interests',
            f'{name} current research',
            f'{name} lab',
            f'{name} group',
            f'"{name}" research topic'
        ]

        # 3. 基金资助与科研项目
        funding_project_templates = [
            f'{name} NSFC',
            f'{name} NIH grants',
            f'{name} NSF grants',
            f'{name} project leader',
            f'{name} principal investigator',
            f'{name} funding',
        ]

        # 4. 荣誉奖项与学术兼职
        honors_appointments_templates = [
            f'{name} awards',
            f'{name} prizes',
            f'{name} honors',
            f'{name} Fellow',
            f'{name} editorial board',
            f'{name} keynote speech',
            f'{name} program committee'
        ]

        # 5. 社会影响与评价（含学术诚信）
        impact_reputation_templates = [
            f'{name} news',
            f'{name} interview',
            f'{name} 采访',
            f'{name} YouTube',
            f'{name} Bilibili',
            f'{name} patents',
            f'{name} spin-off',
            f'{name} startup',
            f'{name} blog',
            f'{name} Twitter',
            f'{name} X',
            f'{name} PubPeer',
            f'{name} retraction',
            f'{name} controversy',
            f'{name} criticism',
            f'{name} Rate My Professors'
        ]

        # 6. 学术关系网
        academic_network_templates = [
            f'{name} co-authors',
            f'{name} students',
            f'{name} alumni',
            f'{name} PhD advisor',
            f'{name} mentor',
            f'{name} Neurotree'
        ]

        # 返回所有生成的 Query
        return bio_identity_templates+ publications_research_templates+funding_project_templates+honors_appointments_templates+impact_reputation_templates+impact_reputation_templates+academic_network_templates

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
                # 使用共享线程池，添加超时控制
                future = self.llm_thread_pool.submit(self.filter_bot.send_single_sync, prompt)
                response_str = future.result(timeout=30).strip()  # 30秒超时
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
                logger.error(f"prompt: {prompt[:200]}...")  # 只记录部分prompt，避免日志过大
                if response_str:
                    logger.error(f"response_str: {response_str[:200]}...")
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
                # 使用共享线程池，添加超时控制
                future = self.llm_thread_pool.submit(self.filter_bot.send_single_sync, prompt)
                response_str = future.result(timeout=30).strip()  # 30秒超时
                if "```json" in response_str:
                    response_str = response_str.split("```json")[1].split("```")[0].strip()

                res_json = json.loads(response_str)
                logger.debug("重写之前："+prompt[:100]+"...")  # 只记录部分prompt，避免日志过大
                logger.debug("重写之后："+raw_content[:100]+"...")  # 只记录部分内容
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

        # 使用共享线程池，实际限流由信号量控制
        futures = [self.segment_thread_pool.submit(self._classify_segment, keyword, seg) for seg in segments]
        for future in as_completed(futures):
            try:
                result = future.result(timeout=60)  # 60秒超时
                if not result:
                    continue

                if result["category"] == "DIRECT_INFO":
                    direct_info_buffer.append(result["content"])

                if result["category"] in ["DIRECT_INFO", "POTENTIAL_URL"] and result["urls"]:
                    new_found_urls.extend(result["urls"])
            except Exception as e:
                logger.error(f"Segment classification task timed out or failed: {e}")
                continue

        logger.info(f"Processed {len(direct_info_buffer)} direct info segments")
        return "\n\n".join(direct_info_buffer), list(set(new_found_urls))

    def _extract_derivative_keywords(self, root_keyword, text):
        """Extract next-round search keywords (English Prompt)"""
        """
        root_keyword: 初始搜索的目标（如：深度学习专家 A）
        context_text: 当前网页提取出的清洗后文本
        """
        prompt = f"""
        Extract 3-5 high-value search queries to find more professional/academic information about "{root_keyword}".
        Based on this text: "{text[:2000]}"

        Rules:
        1. Each query MUST include or directly relate to "{root_keyword}".
        2. Focus on: Collaborators, specific project names, Lab names, or specific award names mentioned.
        3. EXCLUDE: General technology names (PyTorch, Linux), installation guides, or broad concepts.

        Output format:
        {{
            "derivative_queries": [
                "combined search query 1",
                "combined search query 2"
            ]
        }}
        """
        with self.volc_semaphore:
            try:
                # 使用共享线程池，添加超时控制
                future = self.llm_thread_pool.submit(self.bot.send_single_sync, prompt)
                response_str = future.result(timeout=30).strip()  # 30秒超时
                if "```json" in response_str:
                    response_str = response_str.split("```json")[1].split("```")[0].strip()
                return json.loads(response_str).get("derivative_keywords", [])
            except Exception as e:
                logger.error(f"Keyword extraction failed: {e}")
                return []

    def run(self, root_keyword, max_loops=1):
        initial_queries = self.get_essential_queries(root_keyword)
        current_keywords = [root_keyword] + initial_queries

        # 存储本轮待爬取的 URL 种子（来源于上一轮 LLM 提取的内容）
        # 我们将其视为一个特殊的来源分类
        pending_extracted_urls = set()
        
        logger.info(f"Starting deep crawl with root keyword: {root_keyword}, max_loops: {max_loops}")
        logger.info(f"Current thread pools: llm_thread_pool={self.llm_thread_pool._max_workers}, segment_thread_pool={self.segment_thread_pool._max_workers}")
        logger.info(f"Current semaphores: zhipu_semaphore={self.zhipu_semaphore._value}, volc_semaphore={self.volc_semaphore._value}")
        
        # 初始化进度信息
        if self.task_id and self.task_service:
            self.task_service.update_task_progress(
                self.task_id,
                crawl_stage='爬取',
                current_round=0,
                urls_processed=0,
                urls_pending=0,
                articles_processed=0,
                articles_pending=0
            )

        for loop_round in range(1, max_loops + 1):
            round_begin_time = time.time()
            logger.info(f"=== Round {loop_round} Started ===")
            
            # 更新当前轮次
            if self.task_id and self.task_service:
                self.task_service.update_task_progress(
                    self.task_id,
                    current_round=loop_round
                )

            # 修改点 1：使用字典 + 列表 记录：来源搜索词 -> [URL1, URL2...]
            source_to_urls = {}

            # --- 步骤 A: 搜索引擎搜集 ---
            for kw in current_keywords:
                search_query = kw
                if kw.lower() != root_keyword.lower() and root_keyword.lower() not in kw.lower():
                    search_query = f"{root_keyword} {kw}"

                logger.info(f"Searching for: {search_query}")
                try:
                    search_res = self.searcher.search(query=search_query)
                    # 初始化该搜索词的列表
                    source_to_urls[search_query] = []

                    for item in search_res.get('results', []):
                        u = item['url']
                        if u not in self.visited_urls:
                            # 避免同一个搜索词结果里有重复 URL
                            if u not in source_to_urls[search_query]:
                                source_to_urls[search_query].append(u)
                except Exception as e:
                    logger.error(f"Search failed for {search_query}: {e}")

            # 处理上一轮网页中通过 LLM 提取到的新 URL (如果有的话)
            if pending_extracted_urls:
                source_to_urls["LLM_EXTRACTED_FROM_PREVIOUS_PAGES"] = [
                    u for u in pending_extracted_urls if u not in self.visited_urls
                ]
                pending_extracted_urls.clear()

            # 修改点 2：在正式爬取前，遍历来源并打日志
            logger.info(f"--- URLs Found in Round {loop_round} (Grouped by Source) ---")
            total_count = 0
            for source, urls in source_to_urls.items():
                if urls:  # 仅打印有结果的来源
                    logger.info(f"Source [{source}]: {urls}")
                    total_count += len(urls)

            # 准备本轮处理的扁平化 URL 列表（去重）
            urls_to_process = []
            seen_this_round = set()
            for urls in source_to_urls.values():
                for u in urls:
                    if u not in seen_this_round:
                        urls_to_process.append(u)
                        seen_this_round.add(u)

            if not urls_to_process:
                logger.warning(f"No new URLs found in Round {loop_round}.")
                if not current_keywords: break
                continue
            
            # 更新待处理URL数量
            total_urls = len(urls_to_process)
            if self.task_id and self.task_service:
                self.task_service.update_task_progress(
                    self.task_id,
                    urls_pending=total_urls
                )

            # --- 步骤 B: 爬取与处理 ---
            next_round_keywords = []
            
            # 添加进度更新控制变量
            last_progress_update_time = time.time()
            progress_update_interval = 1.0  # 每秒更新一次进度
            min_urls_between_updates = 5  # 至少处理5个URL才更新一次进度
            
            for url_idx, url in enumerate(urls_to_process):
                start_time = time.time()
                self.visited_urls.add(url)
                logger.info(f"Crawling: {url}")

                crawl_res = self.reader.read(url=url, format=ContentFormat.MARKDOWN)
                content = crawl_res.get('content', '')
                if "error" in crawl_res:
                    # 更新已处理URL数量，添加频率控制
                    if self.task_id and self.task_service:
                        current_time = time.time()
                        if (current_time - last_progress_update_time >= progress_update_interval or 
                            (url_idx + 1) % min_urls_between_updates == 0 or 
                            (url_idx + 1) == total_urls):
                            self.task_service.update_task_progress(
                                self.task_id,
                                urls_processed=url_idx + 1,
                                urls_pending=total_urls - (url_idx + 1)
                            )
                            last_progress_update_time = current_time
                    continue

                if not self._is_page_relevant(root_keyword, content):
                    logger.info(f"Skipping page (irrelevant): {url}")
                    # 更新已处理URL数量，添加频率控制
                    if self.task_id and self.task_service:
                        current_time = time.time()
                        if (current_time - last_progress_update_time >= progress_update_interval or 
                            (url_idx + 1) % min_urls_between_updates == 0 or 
                            (url_idx + 1) == total_urls):
                            self.task_service.update_task_progress(
                                self.task_id,
                                urls_processed=url_idx + 1,
                                urls_pending=total_urls - (url_idx + 1)
                            )
                            last_progress_update_time = current_time
                    continue

                # 1. 粗筛分类
                relevant_raw, extracted_urls = self._process_content(root_keyword, crawl_res.get('content', ''))

                # 2. 收集 URL 种子 (进入下一轮的 pending_extracted_urls)
                # 只有当当前轮次小于最大深度时，才添加新提取的URL到下一轮队列
                if extracted_urls and loop_round < max_loops:
                    for e_url in extracted_urls:
                        if e_url.startswith("http") and e_url not in self.visited_urls:
                            pending_extracted_urls.add(e_url)

                # 3. 如果有内容，提取关键词用于下一轮搜索
                if len(relevant_raw.strip()) > 50:
                    refined_text = self._refine_for_extraction(root_keyword, relevant_raw)
                    new_kws = self._extract_derivative_keywords(root_keyword, refined_text)
                    next_round_keywords.extend(new_kws)

                    elapsed_time = time.time() - start_time
                    self.url_processing_times.append(elapsed_time)
                    self._save_to_disk(root_keyword, url, refined_text, elapsed_time)
                    
                    # 更新文章处理计数
                    self.total_articles_processed += 1
                else:
                    logger.info(f"No valid info in {url}")
                    elapsed_time = time.time() - start_time
                    self.url_processing_times.append(elapsed_time)
                
                # 计算平均URL处理时间
                avg_url_time = sum(self.url_processing_times) / len(self.url_processing_times) if self.url_processing_times else 0.0
                
                # 更新进度信息，添加频率控制
                if self.task_id and self.task_service:
                    current_time = time.time()
                    if (current_time - last_progress_update_time >= progress_update_interval or 
                        (url_idx + 1) % min_urls_between_updates == 0 or 
                        (url_idx + 1) == total_urls):
                        self.task_service.update_task_progress(
                            self.task_id,
                            urls_processed=url_idx + 1,
                            urls_pending=total_urls - (url_idx + 1),
                            articles_processed=self.total_articles_processed,
                            average_url_time=avg_url_time
                        )
                        last_progress_update_time = current_time

            # --- 步骤 C: 更新状态进入下一轮 ---
            current_keywords = list(set(next_round_keywords))
            round_end_time = time.time()
            logger.info(f"=== Round {loop_round} Ended, took {round_end_time - round_begin_time:.2f}s ===")

            if not current_keywords and not pending_extracted_urls:
                logger.info("No more leads found. Task stopped.")
                break
        
        # 爬取完成，进入抽取阶段
        if self.task_id and self.task_service:
            self.task_service.update_task_progress(
                self.task_id,
                crawl_stage='抽取',
                urls_processed=len(self.visited_urls),
                urls_pending=0
            )
        
        # 抽取阶段的进度更新将在后续步骤中实现（如果有）
        # 这里假设抽取阶段处理文章数量与已爬取的URL数量相关
        if self.task_id and self.task_service:
            self.total_articles_pending = self.total_articles_processed  # 假设每篇文章都需要抽取
            self.task_service.update_task_progress(
                self.task_id,
                articles_pending=self.total_articles_pending
            )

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
    
    def close(self):
        """
        关闭所有资源，包括线程池和chatbot实例
        """
        logger.info("Closing all resources...")
        
        try:
            # 关闭chatbot实例
            if hasattr(self, 'bot'):
                self.bot.close()
                logger.info("Bot closed successfully")
        except Exception as e:
            logger.error(f"Failed to close bot: {e}")
        
        try:
            # 关闭filter_bot实例
            if hasattr(self, 'filter_bot'):
                self.filter_bot.close()
                logger.info("Filter bot closed successfully")
        except Exception as e:
            logger.error(f"Failed to close filter bot: {e}")
        
        try:
            # 使用更激进的关闭策略，立即关闭线程池并取消所有任务
            self.llm_thread_pool.shutdown(wait=False, cancel_futures=True)
            logger.info("LLM thread pool closed successfully")
        except Exception as e:
            logger.error(f"Failed to close LLM thread pool: {e}")
        
        try:
            # 使用更激进的关闭策略，立即关闭线程池并取消所有任务
            self.segment_thread_pool.shutdown(wait=False, cancel_futures=True)
            logger.info("Segment thread pool closed successfully")
        except Exception as e:
            logger.error(f"Failed to close segment thread pool: {e}")
    
    def __del__(self):
        """
        析构函数，确保资源被正确释放
        """
        self.close()
    
    def __enter__(self):
        """
        上下文管理器入口，支持with语句
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器出口，确保资源被正确释放
        """
        self.close()