from typing import List, Dict, Any, Optional
import os
import tempfile
from loguru import logger
from backend.models.deep_crawl.managerV5 import DeepCrawlManager

class CrawlerService:
    """爬虫服务"""
    
    def __init__(self, storage_path: str = None):
        # 使用固定目录作为存储路径，默认使用项目根目录下的 crawler_results
        self.storage_path = storage_path or os.path.join(os.getcwd(), "crawler_results")
        # 确保目录存在
        if not os.path.exists(self.storage_path):
            os.makedirs(self.storage_path)
            logger.info(f"Created storage directory: {self.storage_path}")
        else:
            logger.info(f"Using existing storage directory: {self.storage_path}")
    
    def crawl_articles(self, keyword: str, max_loops: int = 1, storage_path: str = None, task_id: str = None, task_service: any = None) -> List[Dict[str, Any]]:
        """
        从关键词爬取多篇文章
        
        Args:
            keyword: 搜索关键词
            max_loops: 爬虫的最大循环次数
            storage_path: 存储路径，优先使用该参数，否则使用实例化时的路径
            task_id: 任务ID，用于进度跟踪
            task_service: 任务服务实例，用于进度更新
            
        Returns:
            List[Dict[str, Any]]: 包含文章内容和元数据的列表
        """
        logger.info(f"开始爬取关键词: {keyword}, 最大循环次数: {max_loops}")
        
        # 确定最终存储路径
        final_storage_path = storage_path or self.storage_path
        # 确保目录存在
        if not os.path.exists(final_storage_path):
            os.makedirs(final_storage_path)
            logger.info(f"Created storage directory: {final_storage_path}")
        
        # 创建深度爬虫管理器，传递task_id和task_service用于进度跟踪
        crawler = DeepCrawlManager(
            storage_path=final_storage_path,
            task_id=task_id,
            task_service=task_service
        )
        
        try:
            # 运行爬虫
            crawler.run(root_keyword=keyword, max_loops=max_loops)
            
            # 读取爬取结果文件
            articles = self._read_crawled_articles(final_storage_path)
            logger.info(f"爬取完成，共获取 {len(articles)} 篇文章")
            
            return articles
        except Exception as e:
            logger.error(f"爬取失败: {e}")
            return []
        finally:
            # 显式调用close方法，确保资源被正确释放
            logger.info("Closing DeepCrawlManager resources...")
            crawler.close()
    
    def _read_crawled_articles(self, storage_path: str) -> List[Dict[str, Any]]:
        """
        读取爬取结果文件
        
        Args:
            storage_path: 存储路径
            
        Returns:
            List[Dict[str, Any]]: 包含文章内容和元数据的列表
        """
        articles = []
        
        # 遍历存储路径中的所有文件
        for filename in os.listdir(storage_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(storage_path, filename)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                        
                    # 解析文件内容，提取元数据和文章正文
                    article = self._parse_article_file(content, filename)
                    articles.append(article)
                    logger.debug(f"读取文章: {filename}")
                except Exception as e:
                    logger.error(f"读取文件失败: {filename}, 错误: {e}")
        
        return articles
    
    def _parse_article_file(self, content: str, filename: str) -> Dict[str, Any]:
        """
        解析文章文件内容
        
        Args:
            content: 文件内容
            filename: 文件名
            
        Returns:
            Dict[str, Any]: 包含文章内容和元数据的字典
        """
        # 提取元数据和正文
        lines = content.split("\n")
        meta = {}
        body = []
        
        # 解析前几行的元数据
        for line in lines:
            if line.startswith("Source: "):
                meta["source"] = line[8:]
            elif line.startswith("Processed: "):
                meta["processed_at"] = line[11:]
            elif line.startswith("Total Time: "):
                meta["total_time"] = line[12:]
            elif line == "-" * 50:
                # 分隔线之后是正文
                break
        
        # 提取正文
        in_body = False
        for line in lines:
            if in_body:
                body.append(line)
            elif line == "-" * 50:
                in_body = True
        
        return {
            "filename": filename,
            "meta": meta,
            "content": "\n".join(body)
        }
