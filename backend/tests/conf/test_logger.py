from loguru import logger


def some_business_logic():
    logger.trace("A trace message.")
    logger.debug("A debug message.")
    logger.info("An info message.")
    logger.success("A success message.")
    logger.warning("A warning message.")
    logger.error("An error message.")
    logger.critical("A critical message.")

def test_loguru_integration(caplog):
    # 运行业务逻辑
    some_business_logic()

