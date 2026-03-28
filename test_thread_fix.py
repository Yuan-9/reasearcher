# 测试线程修复效果的脚本
import asyncio
import time

# 导入async_to_sync装饰器和全局线程池管理函数
from backend.models.TPL_NER.utils.async_utils import async_to_sync, shutdown_global_thread_pool

# 定义一个异步函数
async def original_async_function():
    """原始异步函数"""
    print(f"异步函数开始执行，当前时间: {time.time()}")
    await asyncio.sleep(0.5)
    print(f"异步函数执行完成，当前时间: {time.time()}")
    return "success"

# 使用装饰器转换为同步函数
async_function = async_to_sync(original_async_function)

# 主测试函数
def main():
    print("测试开始...")
    
    # 调用异步函数多次，测试全局线程池的复用
    for i in range(3):
        print(f"\n第 {i+1} 次调用:")
        result = async_function()
        print(f"调用结果: {result}")
    
    # 关闭全局线程池
    print("\n关闭全局线程池...")
    shutdown_global_thread_pool()
    print("全局线程池已关闭")
    print("\n测试完成!")

if __name__ == "__main__":
    main()
