import logging
import sys
import pytest
from loguru import logger

@pytest.fixture(autouse=True)
def setup_loguru_test_infrastructure(caplog):
    """
    统一管理测试环境下的 Loguru 配置
    """
    # 1. 彻底清空所有现有的 Sink（防止业务代码干扰测试，防止重复输出）
    logger.remove()

    # --- 新增：屏蔽三方库的 INFO 日志 ---
    # 主要是 httpx 和它相关的库，把它们设为 WARNING，这样就只有报错才会打印
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING) # 某些 SDK 内部也叫这个
    # 如果你用的是火山引擎，可以加这行：
    logging.getLogger("volcengine").setLevel(logging.WARNING)

    # 2. 定义转发逻辑：将 Loguru 消息发往标准 logging，以便 pytest 的 caplog 捕获
    class PropagateHandler(logging.Handler):
        def emit(self, record):
            # 转发到标准 logging
            logging.getLogger(record.name).handle(record)

    # 3. 添加桥接 Sink (不设置 format，因为 caplog 会处理格式)
    # 记录这个 ID 以便后续安全移除
    caplog_handler_id = logger.add(
        PropagateHandler(),
        format="{message}",
        level=0,
        enqueue=False
    )

    # 4. (可选) 添加一个输出到 stderr 的 Sink，这样你在 PyCharm 终端能看到带颜色的日志
    # 如果你已经在 pyproject.toml 开启了 log_cli，这一行可以不写，否则会打印两遍
    # logger.add(sys.stderr, level="INFO", format="<level>{message}</level>")

    yield caplog

    # 5. 清理：安全移除桥接 Sink
    try:
        logger.remove(caplog_handler_id)
    except ValueError:
        # 即使已经被其他地方意外移除，也不要报错影响测试结果
        pass