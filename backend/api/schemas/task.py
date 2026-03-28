from pydantic import BaseModel
from typing import Optional, Dict
from enum import Enum
from datetime import datetime

class TaskType(str, Enum):
    ONE_CLICK = "一键生成"
    DEEP_SEARCH = "深度搜索"
    TEXT_BUILD = "从文本构建"
    PERSISTENT_ARTICLES = "从持久化文章抽取"

class TaskStatus(str, Enum):
    PENDING = "待处理"
    RUNNING = "运行中"
    COMPLETED = "已完成"
    FAILED = "失败"

class TaskCreate(BaseModel):
    type: TaskType
    input: str
    params: Optional[Dict] = None

class TaskResponse(BaseModel):
    id: str
    type: TaskType
    input: str
    status: TaskStatus
    created_at: datetime
    graph_id: Optional[str] = None
    params: Optional[Dict] = None
    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    
    # 进度相关字段
    crawl_stage: Optional[str] = None  # 当前阶段：爬取/抽取
    current_round: Optional[int] = None  # 当前爬取轮次
    urls_processed: Optional[int] = None  # 已处理的URL数量
    urls_pending: Optional[int] = None  # 待处理的URL数量
    articles_processed: Optional[int] = None  # 已处理的文章数量
    articles_pending: Optional[int] = None  # 待处理的文章数量
    average_url_time: Optional[float] = None  # 平均URL处理时间（秒）
    average_article_time: Optional[float] = None  # 平均文章处理时间（秒）
    estimated_time_remaining: Optional[float] = None  # 预计剩余时间（秒）
    
    class Config:
        from_attributes = True
