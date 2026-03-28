import asyncio
from typing import Dict, Any, Optional
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from crawl4ai.content_filter_strategy import PruningContentFilter
from loguru import logger


from .base_url_reader import BaseUrlReader, ContentFormat

class Crawl4AiReader(BaseUrlReader):
    """
    使用 crawl4ai 实现的 URL 读取器
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        # 提取 browser 相关配置
        self.browser_config = BrowserConfig(
            headless=self.config.get('headless', True),
            headers=self.default_headers,
            # 可以根据需要添加更多 browser 配置
        )

    async def _async_read(self, url: str, format: ContentFormat, **kwargs) -> Dict[str, Any]:
        """
        内部异步读取逻辑
        """
        # 构造运行配置
        run_config = CrawlerRunConfig(
            cache_mode=kwargs.get('cache_mode', CacheMode.ENABLED),
            word_count_threshold=kwargs.get('word_count_threshold', 200),
            page_timeout=self.default_timeout * 1000,  # 毫秒转换
            # 可以在这里注入其他的 crawl4ai 特性，如 CSS 选择器过滤等
            css_selector=kwargs.get('css_selector'),
            process_iframes=kwargs.get('process_iframes', False),
            remove_overlay_elements=True,
            verbose = False
        )

        async with AsyncWebCrawler(config=self.browser_config) as crawler:
            logger.debug(f"开始爬取URL: {url}")
            try:
                # 为爬虫异步调用添加超时保护
                result = await asyncio.wait_for(crawler.arun(url=url, config=run_config), timeout=self.default_timeout)
            except asyncio.TimeoutError:
                logger.error(f"爬取URL超时: {url}, 超时时间: {self.default_timeout}秒")
                return {
                    "content": "",
                    "error": f"爬取超时: {self.default_timeout}秒",
                    "status_code": 504
                }
            
            if not result.success:
                logger.error(f"爬取URL失败: {url}, 错误: {result.error_message}")
                return {
                    "content": "",
                    "error": result.error_message,
                    "status_code": result.status_code
                }
            logger.debug(f"成功爬取URL: {url}")

            # 根据请求的格式返回对应内容
            content = ""
            if format == ContentFormat.HTML:
                # 优先返回清洗过的 HTML，如果没有则返回原始 HTML
                content = result.cleaned_html if result.cleaned_html else result.html
            elif format == ContentFormat.MARKDOWN:
                content = result.markdown
            elif format == ContentFormat.TEXT:
                # crawl4ai 默认提供的 fit_markdown 往往比纯 text 更适合 AI 处理
                # 这里可以根据需求选择 result.markdown 或进一步处理
                content = result.markdown_v2.raw_markdown if result.markdown_v2 else result.markdown
            
            return {
                "content": content,
                "metadata": {
                    "title": result.metadata.get("title"),
                    "links": result.links,
                    "media": result.media,
                    "status_code": result.status_code
                }
            }

    def read(self, url: str, format: ContentFormat = ContentFormat.HTML, **kwargs) -> Dict[str, Any]:
        """
        同步实现的 read 接口
        """
        if not self.validate_url(url):
            logger.error(f"提供了无效的URL: {url}")
            raise ValueError(f"Invalid URL provided: {url}")

        try:
            logger.debug(f"开始读取URL: {url}")
            # 驱动异步爬取任务，并添加额外的超时保护
            # 使用asyncio.wait_for确保整个异步操作不会超过设置的超时时间
            async def _read_with_timeout():
                return await asyncio.wait_for(self._async_read(url, format, **kwargs), timeout=self.default_timeout + 10)
            
            result = asyncio.run(_read_with_timeout())
            logger.debug(f"成功读取URL: {url}")
            return result
        except asyncio.TimeoutError:
            logger.error(f"读取URL超时: {url}, 超时时间: {self.default_timeout + 10}秒")
            return {
                "content": "",
                "error": f"URL读取超时: {self.default_timeout + 10}秒",
                "status_code": 504
            }
        except Exception as e:
            logger.error(f"读取URL失败: {url}, 错误: {str(e)}")
            return {
                "content": "",
                "error": str(e),
                "status_code": 500
            }
    