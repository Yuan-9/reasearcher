import asyncio
from backend.models.Chatbots. zhipu_chatbot import ZhiPuChatBot


async def test_zhipu_bot():
    # 使用你提供的 API Key
    api_key = "f07a8b8c68a84f628266245f62a30f16.5eU5NkbpZJLvDpeJ"

    # 1. 初始化 ChatBot
    # 注意：如果 GLM-4.5-Flash 报错，请尝试改为 "glm-4-flash"
    bot = ZhiPuChatBot(api_key=api_key)
    bot.set_debug_mode(True)

    print("\n--- [测试 1: 同步调用 send_sync] ---")
    try:
        res1 = bot.send_sync("你好，请问 1+1 等于几？")
        print(f"回答: {res1}")
    except Exception as e:
        print(f"同步调用失败: {e}")

    print("\n--- [测试 2: 异步调用 send] ---")
    try:
        res2 = await bot.send("请问中国最高的山是什么？")
        print(f"回答: {res2}")
    except Exception as e:
        print(f"异步调用失败: {e}")

    print("\n--- [测试 3: 上下文记忆测试] ---")
    try:
        res3 = bot.send_sync("我刚才问你的第一个问题是什么？")
        print(f"回答: {res3}")
    except Exception as e:
        print(f"上下文测试失败: {e}")
