import os
import json
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

# 假设你的目录结构如下，并导入对应的类
from backend.models.Chatbots.volcengine_chatbot import VolcEngineChatBot
from backend.models.Chatbots.zhipu_chatbot import ZhiPuChatBot
from backend.models.deep_crawl.utils.url_reader.crawl4ai_url_reader import Crawl4AiReader, ContentFormat
from backend.models.deep_crawl.utils.searcher.duckduckgo_searcher import DDGSSearcher


class DeepCrawlManager:
    def __init__(self, storage_path):
        self.storage_path = storage_path
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        # 1. 初始化豆包 (用于最终评分和提取)
        self.bot = VolcEngineChatBot()

        # 2. 初始化智谱 (用于并行清洗无关段落)
        # 假设 ZhiPuChatBot 内部使用的是 OpenAI 兼容 SDK
        self.filter_bot = ZhiPuChatBot()

        self.searcher = DDGSSearcher(config={"max_results": 5})
        self.reader = Crawl4AiReader()
        self.visited_urls = set()

    def _is_segment_relevant(self, keyword, segment):
        """
        使用 JSON 格式判定单个段落的相关性
        """
        if len(segment.strip()) < 20:
            return None

        # 构建更加严谨的提示词，要求输出标准 JSON
        prompt = f"""
        Analyze if the text segment provides any substantive information or context regarding the researcher: "{keyword}".

        Objective:
        Determine if this text helps build a professional or academic profile for "{keyword}". 
        Relevant information includes, but is not limited to: their background, current or past affiliations, areas of expertise, collaborative network, specific contributions, or any descriptive context that goes beyond a mere name mention.

        Output MUST be a valid JSON object:
        {{
            "relevant": boolean,
            "reason": "Briefly describe what information was found about the researcher, or why the text is insufficient."
        }}

        Text: 
        {segment}
        """

        try:
            # 获取 LLM 响应
            response_str = self.filter_bot.send_single_sync(prompt).strip()

            # 预处理：防止模型返回带有 Markdown 代码块包裹的 JSON (如 ```json ... ```)
            if response_str.startswith("```json"):
                response_str = response_str.split("```json")[1].split("```")[0].strip()
            elif response_str.startswith("```"):
                response_str = response_str.split("```")[1].split("```")[0].strip()

            # 解析 JSON
            res_json = json.loads(response_str)

            # 判断逻辑
            if res_json.get("relevant") is True:
                return segment

        except json.JSONDecodeError:
                logger.error(f"JSON解析错误，段落: {segment[:50]}..., 回答：{response_str}")
        except Exception as e:
                logger.error(f"过滤错误: {e}")

        return None

    def _filter_content_parallel(self, keyword, full_text):
        """并行过滤掉无关段落"""
        # 按双换行切分段落
        segments = [s.strip() for s in full_text.split('\n') if s.strip()]
        relevant_segments = []

        logger.info(f"开始过滤 {len(segments)} 个段落")

        # 使用线程池并行请求 API
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_seg = {executor.submit(self._is_segment_relevant, keyword, seg): seg for seg in segments}
            for future in as_completed(future_to_seg):
                result = future.result()
                if result:
                    relevant_segments.append(result)

        return "\n\n".join(relevant_segments)

    def run(self, keyword, max_loops=2):
        current_keywords = [f"{keyword}"]

        for loop_round in range(1, max_loops + 1):
            logger.info(f"开始第 {loop_round} 轮搜索")
            new_derived_keywords = []

            for kw in current_keywords:
                search_res = self.searcher.search(query=kw)
                urls = [item['url'] for item in search_res.get('results', [])]

                for url in urls:
                    if url in self.visited_urls: continue
                    self.visited_urls.add(url)

                    crawl_res = self.reader.read(url=url, format=ContentFormat.MARKDOWN)
                    if "error" in crawl_res: continue

                    # --- 新增过滤逻辑 ---
                    raw_content = crawl_res['content']
                    logger.info(f"开始过滤 {url} 的内容...")
                    cleaned_content = self._filter_content_parallel(keyword, raw_content)

                    if not cleaned_content or len(cleaned_content) < 20:
                        logger.debug(f"过滤后无相关内容，跳过 {url}")
                        continue
                    # ------------------

                    # 替换原始内容为清洗后的内容进入评分阶段
                    try:
                        prompt = self._build_prompt(keyword, cleaned_content)
                        response_str = self.bot.send_single_sync(prompt)

                        analysis = json.loads(response_str)
                        score = analysis.get("score", 0)

                        if score >= 7:
                            # 存储时保存清洗后的版本
                            crawl_res['content'] = cleaned_content
                            self._save_to_disk(keyword, url, crawl_res, analysis)
                            new_derived_keywords.extend(analysis.get("derivative_keywords", []))
                            logger.info(f"成功保存清洗后的内容从 {url} (评分: {score})")
                        else:
                            logger.debug(f"相关性较低，丢弃 {url} (评分: {score})")

                    except Exception as e:
                        logger.error(f"使用LLM时出错: {e}")

            current_keywords = list(set(new_derived_keywords))
            if not current_keywords:
                logger.info("没有更多衍生关键词，停止搜索")
                break

    def _build_prompt(self, keyword, text):
        # 这里的 text 已经是清洗过的相关内容了
        return f"""
            ### Role: Academic Data Analyst
            ### Task: Analyze the following pre-filtered relevant text about a researcher.

            ### Input Data:
            - Target Person: {keyword}
            - Filtered Text: {text}

            ### Requirements:
            1. Relevance Score: Rate from 0 to 10 based on the quality and depth of info about {keyword}.
            2. Derivative Search Terms: Identify specific next-step search terms (collaborators, project names, etc).

            ### Output Format (Strict JSON):
            {{
              "score": int,
              "derivative_keywords": ["keyword1", "keyword2"]
            }}
        """

    def _save_to_disk(self, keyword, url, crawl_res, data):
        # ... 原有的保存逻辑保持不变 ...
        filename = f"{keyword}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{data['score']}_{hash(url) % 1000}.txt"
        file_path = os.path.join(self.storage_path, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"Source URL: {url}\n")
            f.write(f"Relevance Score: {data['score']}\n")
            f.write("-" * 20 + "\n")
            f.write(crawl_res['content'])