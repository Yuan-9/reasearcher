from backend.models.deep_crawl.utils.searcher.duckduckgo_searcher import DDGSSearcher
from backend.models.deep_crawl.utils.searcher.base_searcher import BaseSearcher


def test_duckduckgo():
    # 配置信息：如果不需要代理，请将 proxy 设为 None
    config = {
        "proxy": "http://127.0.0.1:7890",
        "timeout": 10
    }

    # 初始化搜索器
    searcher = DDGSSearcher(config)

    print(f"正在搜索: 'Python programming'...\n")

    # 执行搜索
    response = searcher.search("Python programming", max_results=5)

    results = response.get('results', [])

    if not results:
        print("未获取到结果，可能的原因：")
        print("1. 代理服务器未开启或配置错误")
        print("2. 网络连接超时")
        print("3. 被搜索引擎屏蔽")
        return

    print(f"成功获取 {len(results)} 条结果：")
    print("=" * 80)

    # 循环完整打印
    for res in results:
        print(f"【排名】: {res['rank']}")
        print(f"【标题】: {res['title']}")
        print(f"【链接】: {res['url']}")
        # 这里的 res['snippet'] 对应 DDGS 源码返回结果中的 'body' 字段
        print(f"【摘要】: {res['snippet']}")
        print(f"【来源】: {res['source']}")
        print("-" * 80)


if __name__ == "__main__":
    test_duckduckgo()