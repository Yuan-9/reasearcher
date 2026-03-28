# logger_config.py
import sys
import logging
from loguru import logger
from pathlib import Path

# 定义日志路径
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

def setup_logging():
    # 1. 移除默认的 stderr 输出（因为它没有自定义格式）
    logger.remove()

    # 2. 配置终端输出（高亮、美化）
    logger.add(
        sys.stdout,
        level="DEBUG",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        enqueue=True, # 异步记录，不阻塞主线程
    )

    # 3. 配置本地文件输出（生产环境持久化）
    logger.add(
        LOG_DIR / "app_{time:YYYY-MM-DD}.log",
        rotation="00:00",     # 每天午夜轮转
        retention="30 days",   # 保留30天
        compression="zip",     # 旧日志自动压缩
        level="DEBUG",
        enqueue=True,
        backtrace=True,        # 记录详细堆栈
        diagnose=True,         # 生产环境建议设为 False，避免泄露敏感变量值
    )

    # 4. 关键：拦截所有标准 logging 模块的日志
    # 这一步是为了让那些还在用原生 logging 的第三方库（如 SQLAlchemy, Uvicorn）也能被 Loguru 接管
    class InterceptHandler(logging.Handler):
        def emit(self, record):
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno

            frame, depth = logging.currentframe(), 2
            while frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)