import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List
from backend.entity.graph import KnowledgeGraph, Node, Edge
from backend.service.crawler_service import CrawlerService
import uuid
from loguru import logger

class KGBuilderService:
    """知识图谱构建服务"""
    def __init__(self):
        # 直接导入KnowledgeGraphExtractor，不使用mock实现
        from backend.models.KnowledgeGraphExtraction.kg_extractor import KnowledgeGraphExtractor
        self.kg_extractor = KnowledgeGraphExtractor()
        # 初始化爬虫服务
        self.crawler_service = CrawlerService()
        # 初始化类级别的线程池，用于段落处理
        self.segment_thread_pool = ThreadPoolExecutor(max_workers=5, thread_name_prefix="SegmentThread")
    
    def build_from_one_click(self, keyword: str, task_id: str = None, task_service: any = None) -> KnowledgeGraph:
        """一键生成知识图谱"""
        logger.info(f"开始一键生成知识图谱，关键词: {keyword}")
        
        # 1. 调用爬虫获取文章，传递task_id和task_service用于进度跟踪
        articles = self.crawler_service.crawl_articles(keyword=keyword, max_loops=1, task_id=task_id, task_service=task_service)
        if not articles:
            logger.warning(f"未获取到任何文章，关键词: {keyword}")
            return KnowledgeGraph()
        
        # 2. 对每篇文章进行处理
        all_subgraphs = []
        for article in articles:
            logger.info(f"处理文章: {article['filename']}")
            
            # 3. 将文章按markdown分段
            segments = self._segment_markdown(article['content'])
            logger.info(f"文章分段完成，共 {len(segments)} 段")
            
            # 4. 对每段进行信息抽取，生成子图
            for i, segment in enumerate(segments):
                logger.debug(f"处理第 {i+1} 段")
                subgraph = self._extract_subgraph_from_segment(segment)
                if subgraph:
                    all_subgraphs.append(subgraph)
        
        # 5. 组合所有子图为完整知识图谱
        logger.info(f"子图提取完成，共 {len(all_subgraphs)} 个子图，开始组合")
        final_graph = self._merge_subgraphs(all_subgraphs)
        logger.info(f"知识图谱组合完成，节点数: {len(final_graph.nodes)}, 边数: {len(final_graph.edges)}")
        
        return final_graph
    
    def build_from_deep_search(self, keyword: str, depth: int = 1, task_id: str = None, task_service: any = None) -> KnowledgeGraph:
        """深度搜索生成知识图谱"""
        logger.info(f"开始深度搜索，关键词: {keyword}, 深度: {depth}")
        
        # 1. 调用爬虫获取文章，传递task_id和task_service用于进度跟踪
        articles = self.crawler_service.crawl_articles(keyword=keyword, max_loops=depth, task_id=task_id, task_service=task_service)
        if not articles:
            logger.warning(f"未获取到任何文章，关键词: {keyword}")
            return KnowledgeGraph()
        
        logger.info(f"深度搜索完成，共获取 {len(articles)} 篇文章")
        
        # 2. 简单处理：将所有文章内容合并，生成一个知识图谱
        # 实际应用中可以保存文章供下载
        merged_content = "\n\n".join([article['content'] for article in articles])
        segments = self._segment_markdown(merged_content)
        
        all_subgraphs = []
        for i, segment in enumerate(segments):
            logger.debug(f"处理第 {i+1} 段")
            subgraph = self._extract_subgraph_from_segment(segment)
            if subgraph:
                all_subgraphs.append(subgraph)
        
        final_graph = self._merge_subgraphs(all_subgraphs)
        logger.info(f"知识图谱构建完成，节点数: {len(final_graph.nodes)}, 边数: {len(final_graph.edges)}")
        
        return final_graph
    
    def build_from_text(self, text: str) -> KnowledgeGraph:
        """从文本构建知识图谱"""
        logger.info(f"开始从文本构建知识图谱，文本长度: {len(text)}")
        
        # 1. 将文本按自然分段
        segments = self._segment_markdown(text)
        logger.info(f"文本分段完成，共 {len(segments)} 段")
        
        # 2. 对每段进行信息抽取，生成子图
        all_subgraphs = []
        for i, segment in enumerate(segments):
            logger.debug(f"处理第 {i+1} 段")
            subgraph = self._extract_subgraph_from_segment(segment)
            if subgraph:
                all_subgraphs.append(subgraph)
        
        # 3. 组合所有子图为完整知识图谱
        logger.info(f"子图提取完成，共 {len(all_subgraphs)} 个子图，开始组合")
        final_graph = self._merge_subgraphs(all_subgraphs)
        logger.info(f"知识图谱组合完成，节点数: {len(final_graph.nodes)}, 边数: {len(final_graph.edges)}")
        
        return final_graph
    
    def _segment_markdown(self, markdown_text: str) -> List[str]:
        """将markdown文本分段"""
        segments = []
        
        # 按空行分割段落
        raw_segments = [s.strip() for s in markdown_text.split('\n\n') if s.strip()]
        
        for segment in raw_segments:
            # # 过滤过短的段落
            # if len(segment) < 50:
            #     continue
            
            # 进一步按标题分割
            lines = segment.split('\n')
            current_segment = []
            
            for line in lines:
                line = line.strip()
                if line.startswith('#'):
                    # 遇到标题，保存当前段落并开始新段落
                    if current_segment:
                        segments.append('\n'.join(current_segment))
                        current_segment = []
                    # 标题本身也作为一个段落
                    segments.append(line)
                else:
                    current_segment.append(line)
            
            # 保存最后一个段落
            if current_segment:
                segments.append('\n'.join(current_segment))
        
        return segments
    
    def _extract_subgraph_from_segment(self, segment: str) -> KnowledgeGraph:
        """从文本段提取知识图谱子图"""
        from backend.models.KnowledgeGraphExtraction.data_models import KGInput
        
        try:
            # 使用现有的KnowledgeGraphExtractor提取知识
            kg_input = KGInput(
                document=segment,
                entity_types=["Person", "Organization", "Work", "Concept"],
                entity_examples=[
                    {
                        "text": "Albert Einstein was a theoretical physicist who developed the theory of relativity while working at the Institute for Advanced Study in Princeton.",
                        "entities": [
                            {"text": "Albert Einstein", "type": "Person", "start": 0, "end": 15},
                            {"text": "Institute for Advanced Study", "type": "Organization", "start": 75, "end": 102},
                            {"text": "theory of relativity", "type": "Concept", "start": 49, "end": 68},
                            {"text": "Princeton", "type": "Organization", "start": 106, "end": 115}
                        ]
                    },
                    {
                        "text": "The book \"A Brief History of Time\" was written by Stephen Hawking and published by Bantam Books.",
                        "entities": [
                            {"text": "A Brief History of Time", "type": "Work", "start": 11, "end": 35},
                            {"text": "Stephen Hawking", "type": "Person", "start": 48, "end": 64},
                            {"text": "Bantam Books", "type": "Organization", "start": 83, "end": 96}
                        ]
                    }
                ],
                relation_types=["affiliate_with", "educated_at",#人物与机构
                                "author_of",#人物与成果
                                "co_operate", "advise",#人物与人物
                                "related_to","cite","publish_in",# 成果与成果/概念/组织
                                "hyponym_of","related_context"#概念与概念
                                ],
                relation_examples={
                    "affiliate_with": [
                        {
                            "sentence": "Elon Musk is affiliated with Tesla, Inc.",
                            "entity1": {"name": "Elon Musk", "start": 0, "end": 10},
                            "entity2": {"name": "Tesla, Inc.", "start": 26, "end": 37}
                        }
                    ],
                    "educated_at": [
                        {
                            "sentence": "Bill Gates was educated at Harvard University.",
                            "entity1": {"name": "Bill Gates", "start": 0, "end": 10},
                            "entity2": {"name": "Harvard University", "start": 26, "end": 44}
                        }
                    ],
                    "author_of": [
                        {
                            "sentence": "J.K. Rowling is the author of Harry Potter.",
                            "entity1": {"name": "J.K. Rowling", "start": 0, "end": 12},
                            "entity2": {"name": "Harry Potter", "start": 31, "end": 44}
                        }
                    ],
                    "co_operate": [
                        {
                            "sentence": "Steve Jobs and Steve Wozniak co-operated to create Apple.",
                            "entity1": {"name": "Steve Jobs", "start": 0, "end": 10},
                            "entity2": {"name": "Steve Wozniak", "start": 15, "end": 29}
                        }
                    ],
                    "advise": [
                        {
                            "sentence": "Warren Buffett advises Bill Gates on investment strategies.",
                            "entity1": {"name": "Warren Buffett", "start": 0, "end": 14},
                            "entity2": {"name": "Bill Gates", "start": 23, "end": 33}
                        }
                    ],
                    "related_to": [
                        {
                            "sentence": "Machine learning is related to artificial intelligence.",
                            "entity1": {"name": "Machine learning", "start": 0, "end": 17},
                            "entity2": {"name": "artificial intelligence", "start": 32, "end": 55}
                        }
                    ],
                    "cite": [
                        {
                            "sentence": "This paper cites the work of Einstein.",
                            "entity1": {"name": "This paper", "start": 0, "end": 10},
                            "entity2": {"name": "work of Einstein", "start": 21, "end": 37}
                        }
                    ],
                    "publish_in": [
                        {
                            "sentence": "The research was published in Nature.",
                            "entity1": {"name": "The research", "start": 0, "end": 13},
                            "entity2": {"name": "Nature", "start": 33, "end": 39}
                        }
                    ],
                    "hyponym_of": [
                        {
                            "sentence": "A dog is a hyponym of mammal.",
                            "entity1": {"name": "dog", "start": 2, "end": 5},
                            "entity2": {"name": "mammal", "start": 23, "end": 30}
                        }
                    ],
                    "related_context": [
                        {
                            "sentence": "Climate change is related to global warming in context.",
                            "entity1": {"name": "Climate change", "start": 0, "end": 14},
                            "entity2": {"name": "global warming", "start": 33, "end": 49}
                        }
                    ]
                },
                confidence_threshold=0.45  # 降低置信度阈值，解决关系被过滤的问题
            )
            
            kg_output = self.kg_extractor.extract_knowledge_graph(kg_input)
            
            # 转换为自定义的KnowledgeGraph对象
            graph = KnowledgeGraph()
            
            # 处理实体
            entity_map = {}
            for entity in kg_output.entities:
                node = Node(
                    name=entity["text"],
                    category=entity["type"],
                    properties={"confidence": entity["confidence"]}
                )
                graph.add_node(node)
                entity_map[entity["text"]] = node.id
            
            # 处理关系
            for triple in kg_output.triples:
                if triple.entity1 in entity_map and triple.entity2 in entity_map:
                    edge = Edge(
                        source=entity_map[triple.entity1],
                        target=entity_map[triple.entity2],
                        relationship=triple.relation,
                        properties={"confidence": triple.confidence, "sentence": triple.sentence}
                    )
                    graph.add_edge(edge)
            
            return graph
        except Exception as e:
            logger.error(f"子图提取失败: {e}")
            return None
    
    def _merge_subgraphs(self, subgraphs: List[KnowledgeGraph]) -> KnowledgeGraph:
        """合并多个知识图谱子图"""
        merged_graph = KnowledgeGraph()
        
        # 用于记录节点名称到id的映射，避免重复节点
        node_name_map = {}
        
        for subgraph in subgraphs:
            # 处理节点
            for node_id, node in subgraph.nodes.items():
                # 如果节点名称已经存在，跳过
                if node.name in node_name_map:
                    continue
                
                # 创建新节点，添加到合并图
                new_node = Node(
                    name=node.name,
                    category=node.category,
                    properties=node.properties
                )
                merged_graph.add_node(new_node)
                node_name_map[node.name] = new_node.id
            
            # 处理边
            for edge_id, edge in subgraph.edges.items():
                # 获取源节点和目标节点在合并图中的id
                source_node = subgraph.nodes[edge.source]
                target_node = subgraph.nodes[edge.target]
                
                if source_node.name not in node_name_map or target_node.name not in node_name_map:
                    continue
                
                source_id = node_name_map[source_node.name]
                target_id = node_name_map[target_node.name]
                
                # 检查边是否已经存在
                edge_exists = False
                for existing_edge in merged_graph.edges.values():
                    if (existing_edge.source == source_id and 
                        existing_edge.target == target_id and 
                        existing_edge.relationship == edge.relationship):
                        edge_exists = True
                        break
                
                if not edge_exists:
                    # 创建新边，添加到合并图
                    new_edge = Edge(
                        source=source_id,
                        target=target_id,
                        relationship=edge.relationship,
                        properties=edge.properties
                    )
                    merged_graph.add_edge(new_edge)
        
        return merged_graph
    
    def _mock_build_from_text(self, text: str) -> KnowledgeGraph:
        """从文本构建知识图谱的mock实现"""
        graph = KnowledgeGraph()
        
        # 简单的mock实现：提取前几个单词作为节点
        words = text.split()[:5]
        if len(words) < 2:
            # 如果文本太短，添加默认节点
            node1 = Node(name="默认概念1", category="概念")
            node2 = Node(name="默认概念2", category="概念")
            edge = Edge(source=node1.id, target=node2.id, relationship="相关")
            graph.add_node(node1)
            graph.add_node(node2)
            graph.add_edge(edge)
            return graph
        
        # 添加节点
        nodes = []
        for word in words:
            node = Node(name=word, category="概念")
            graph.add_node(node)
            nodes.append(node)
        
        # 添加边
        for i in range(len(nodes) - 1):
            edge = Edge(
                source=nodes[i].id,
                target=nodes[i+1].id,
                relationship="相关"
            )
            graph.add_edge(edge)
        
        return graph
    
    def build_from_persistent_articles(self, articles_dir: str, task_id: str = None, task_service: any = None) -> KnowledgeGraph:
        """
        从持久化文章开始抽取知识图谱
        
        Args:
            articles_dir: 持久化文章所在目录
            task_id: 任务ID，用于进度跟踪
            task_service: 任务服务实例，用于进度更新
            
        Returns:
            KnowledgeGraph: 生成的知识图谱
        """
        logger.info(f"开始从持久化文章抽取知识图谱，目录: {articles_dir}")
        
        # 1. 读取持久化文章
        articles = []
        article_files = []
        
        # 获取目录中的所有.txt文件
        for filename in os.listdir(articles_dir):
            if filename.endswith(".txt"):
                article_files.append(filename)
        
        total_articles = len(article_files)
        logger.info(f"发现 {total_articles} 篇持久化文章")
        
        # 初始化进度信息
        if task_id and task_service:
            task_service.update_task_progress(
                task_id,
                crawl_stage='抽取',
                articles_processed=0,
                articles_pending=total_articles,
                average_article_time=0.0
            )
        
        # 2. 解析每篇文章
        for filename in article_files:
            file_path = os.path.join(articles_dir, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # 使用爬虫服务的解析方法解析文章
                article = self.crawler_service._parse_article_file(content, filename)
                articles.append(article)
                logger.debug(f"读取文章: {filename}")
            except Exception as e:
                logger.error(f"读取文件失败: {filename}, 错误: {e}")
        
        if not articles:
            logger.warning(f"未读取到任何有效文章，目录: {articles_dir}")
            return KnowledgeGraph()
        
        # 3. 处理每篇文章，更新进度
        all_subgraphs = []
        article_processing_times = []
        
        for idx, article in enumerate(articles):
            logger.info(f"处理文章: {article['filename']} ({idx + 1}/{len(articles)})")
            
            article_start_time = time.time()
            
            try:
                # 将文章按markdown分段
                segments = self._segment_markdown(article['content'])
                logger.info(f"文章分段完成，共 {len(segments)} 段")
                
                # 对每段进行信息抽取，生成子图
                for i, segment in enumerate(segments):
                    segment_start_time = time.time()
                    logger.info(f"处理文章 {article['filename']} 的第 {i+1}/{len(segments)} 段")
                    
                    # 为每段处理添加超时控制，使用共享线程池
                    future = self.segment_thread_pool.submit(self._extract_subgraph_from_segment, segment)
                    subgraph = future.result(timeout=300)  # 5分钟超时
                    
                    if subgraph:
                        all_subgraphs.append(subgraph)
                    
                    segment_elapsed_time = time.time() - segment_start_time
                    logger.info(f"文章 {article['filename']} 的第 {i+1}/{len(segments)} 段处理完成，耗时 {segment_elapsed_time:.2f}s")
                
                # 计算单篇文章处理时间
                article_elapsed_time = time.time() - article_start_time
                article_processing_times.append(article_elapsed_time)
                
                # 计算平均文章处理时间
                avg_article_time = sum(article_processing_times) / len(article_processing_times)
                
                # 更新进度信息
                if task_id and task_service:
                    task_service.update_task_progress(
                        task_id,
                        articles_processed=idx + 1,
                        articles_pending=total_articles - (idx + 1),
                        average_article_time=avg_article_time
                    )
                
                logger.info(f"文章 {article['filename']} 处理完成，耗时 {article_elapsed_time:.2f}s")
            except Exception as e:
                logger.error(f"处理文章 {article['filename']} 失败: {e}")
                # 即使出错，也要更新进度，避免任务卡住
                if task_id and task_service:
                    task_service.update_task_progress(
                        task_id,
                        articles_processed=idx + 1,
                        articles_pending=total_articles - (idx + 1),
                        average_article_time=sum(article_processing_times) / len(article_processing_times) if article_processing_times else 0.0
                    )
                continue
        
        # 4. 组合所有子图为完整知识图谱
        logger.info(f"子图提取完成，共 {len(all_subgraphs)} 个子图，开始组合")
        final_graph = self._merge_subgraphs(all_subgraphs)
        logger.info(f"知识图谱组合完成，节点数: {len(final_graph.nodes)}, 边数: {len(final_graph.edges)}")
        
        return final_graph
    
    def close(self):
        """
        关闭资源，包括线程池和KG提取器
        """
        logger.info("Closing KGBuilderService resources...")
        try:
            # 使用更激进的关闭策略，立即关闭线程池并取消所有任务
            self.segment_thread_pool.shutdown(wait=False, cancel_futures=True)
            logger.info("Segment thread pool closed successfully")
        except Exception as e:
            logger.error(f"Failed to close segment thread pool: {e}")
        
        try:
            # 关闭KG提取器
            self.kg_extractor.close()
            logger.info("KG extractor closed successfully")
        except Exception as e:
            logger.error(f"Failed to close KG extractor: {e}")
    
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
