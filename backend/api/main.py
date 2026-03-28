from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.controller import task_controller, graph_controller
from backend.conf.logger_config import setup_logging

setup_logging()
app = FastAPI(
    title="科研人员知识图谱构建系统",
    description="用于构建和管理科研人员知识图谱的API",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该配置具体的前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(task_controller.router)
app.include_router(graph_controller.router)

# 根路径
@app.get("/")
def root():
    return {"message": "科研人员知识图谱构建系统API"}

# 应用关闭事件
@app.on_event("shutdown")
def shutdown_event():
    """
    应用关闭时执行的事件处理函数，用于清理资源
    """
    from backend.models.TPL_NER.utils.async_utils import shutdown_global_thread_pool
    shutdown_global_thread_pool()
    print("全局线程池已关闭")
