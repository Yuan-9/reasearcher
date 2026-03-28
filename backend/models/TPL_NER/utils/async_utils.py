# -*- coding: utf-8 -*-
"""
异步工具函数
"""
import asyncio
import time
from typing import Any, Callable, List, Dict, Optional, Union, Coroutine
import functools


async def run_with_timeout(coro: Coroutine, timeout: float) -> Any:
    """
    带超时的协程执行
    
    Args:
        coro: 协程对象
        timeout: 超时时间（秒）
        
    Returns:
        协程结果
        
    Raises:
        asyncio.TimeoutError: 超时异常
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        raise asyncio.TimeoutError(f"操作超时，限制时间为 {timeout} 秒")


async def retry_async(
    coro_func: Callable[..., Coroutine],
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    *args,
    **kwargs
) -> Any:
    """
    异步重试装饰器
    
    Args:
        coro_func: 协程函数
        max_retries: 最大重试次数
        delay: 初始延迟时间（秒）
        backoff: 退避因子
        exceptions: 需要重试的异常类型
        *args: 函数参数
        **kwargs: 函数关键字参数
        
    Returns:
        函数结果
        
    Raises:
        最后一次重试的异常
    """
    last_exception = None
    current_delay = delay
    
    for attempt in range(max_retries + 1):
        try:
            return await coro_func(*args, **kwargs)
        except exceptions as e:
            last_exception = e
            if attempt < max_retries:
                await asyncio.sleep(current_delay)
                current_delay *= backoff
            else:
                raise last_exception


async def gather_with_concurrency(
    coros: List[Coroutine],
    concurrency: int = 10,
    return_exceptions: bool = False
) -> List[Any]:
    """
    带并发限制的异步任务收集
    
    Args:
        coros: 协程列表
        concurrency: 并发限制
        return_exceptions: 是否返回异常
        
    Returns:
        结果列表
    """
    semaphore = asyncio.Semaphore(concurrency)
    
    async def _run_with_semaphore(coro):
        async with semaphore:
            return await coro
    
    tasks = [_run_with_semaphore(coro) for coro in coros]
    return await asyncio.gather(*tasks, return_exceptions=return_exceptions)


async def batch_process(
    items: List[Any],
    process_func: Callable[[Any], Coroutine],
    batch_size: int = 10,
    concurrency: int = 5,
    *args,
    **kwargs
) -> List[Any]:
    """
    批量异步处理
    
    Args:
        items: 待处理项目列表
        process_func: 处理函数（协程函数）
        batch_size: 批量大小
        concurrency: 并发限制
        *args: 处理函数参数
        **kwargs: 处理函数关键字参数
        
    Returns:
        处理结果列表
    """
    results = []
    
    # 分批处理
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        
        # 并发处理当前批次
        tasks = [process_func(item, *args, **kwargs) for item in batch]
        batch_results = await gather_with_concurrency(tasks, concurrency)
        results.extend(batch_results)
    
    return results


# 创建一个全局的线程池，用于async_to_sync装饰器
global_thread_pool = None

def get_global_thread_pool():
    """
    获取全局线程池实例
    """
    global global_thread_pool
    if global_thread_pool is None:
        import concurrent.futures
        global_thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=5, 
            thread_name_prefix="GlobalAsyncToSyncThread"
        )
    return global_thread_pool

def shutdown_global_thread_pool():
    """
    关闭全局线程池
    """
    global global_thread_pool
    if global_thread_pool is not None:
        global_thread_pool.shutdown(wait=True, cancel_futures=True)
        global_thread_pool = None

def async_to_sync(coro_func: Callable[..., Coroutine]) -> Callable:
    """
    将异步函数转换为同步函数
    
    Args:
        coro_func: 协程函数
        
    Returns:
        同步函数
    """
    @functools.wraps(coro_func)
    def wrapper(*args, **kwargs):
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已经在事件循环中，使用全局线程池
                thread_pool = get_global_thread_pool()
                future = thread_pool.submit(asyncio.run, coro_func(*args, **kwargs))
                return future.result()
            else:
                return loop.run_until_complete(coro_func(*args, **kwargs))
        except RuntimeError:
            # 如果没有事件循环，创建一个新的
            return asyncio.run(coro_func(*args, **kwargs))
    
    return wrapper


class AsyncRateLimiter:
    """异步速率限制器"""
    
    def __init__(self, rate: float, period: float = 1.0):
        """
        初始化速率限制器
        
        Args:
            rate: 速率（每period秒的请求数）
            period: 时间周期（秒）
        """
        self.rate = rate
        self.period = period
        self.tokens = rate
        self.last_update = time.time()
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        """获取一个令牌"""
        async with self._lock:
            now = time.time()
            elapsed = now - self.last_update
            
            # 补充令牌
            self.tokens = min(self.rate, self.tokens + elapsed * (self.rate / self.period))
            self.last_update = now
            
            if self.tokens < 1:
                # 计算需要等待的时间
                wait_time = (1 - self.tokens) * (self.period / self.rate)
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1


def async_rate_limit(rate: float, period: float = 1.0):
    """
    异步速率限制装饰器
    
    Args:
        rate: 速率（每period秒的请求数）
        period: 时间周期（秒）
        
    Returns:
        装饰器函数
    """
    limiter = AsyncRateLimiter(rate, period)
    
    def decorator(coro_func: Callable[..., Coroutine]):
        @functools.wraps(coro_func)
        async def wrapper(*args, **kwargs):
            await limiter.acquire()
            return await coro_func(*args, **kwargs)
        return wrapper
    
    return decorator


async def async_timed_cache(ttl: float = 300, maxsize: int = 128):
    """
    异步带TTL的缓存
    
    Args:
        ttl: 缓存生存时间（秒）
        maxsize: 最大缓存大小
        
    Returns:
        装饰器函数
    """
    cache = {}
    
    def decorator(coro_func: Callable[..., Coroutine]):
        @functools.wraps(coro_func)
        async def wrapper(*args, **kwargs):
            # 创建缓存键
            key = str(args) + str(sorted(kwargs.items()))
            now = time.time()
            
            # 检查缓存
            if key in cache:
                value, timestamp = cache[key]
                if now - timestamp < ttl:
                    return value
                else:
                    del cache[key]
            
            # 检查缓存大小
            if len(cache) >= maxsize:
                # 删除最旧的条目
                oldest_key = min(cache.keys(), key=lambda k: cache[k][1])
                del cache[oldest_key]
            
            # 执行函数并缓存结果
            result = await coro_func(*args, **kwargs)
            cache[key] = (result, now)
            return result
        
        return wrapper
    
    return decorator