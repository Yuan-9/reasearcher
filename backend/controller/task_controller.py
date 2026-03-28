from fastapi import APIRouter, BackgroundTasks, HTTPException
from typing import List
from backend.api.schemas.task import TaskCreate, TaskResponse
from backend.service.task_service import TaskService

router = APIRouter(prefix="/api/tasks", tags=["tasks"])
task_service = TaskService()

@router.post("/", response_model=TaskResponse)
def create_task(task: TaskCreate, background_tasks: BackgroundTasks):
    """创建知识图谱构建任务"""
    task_entity = task_service.create_task(
        task_type=task.type,
        input_data=task.input,
        params=task.params
    )
    
    # 异步执行任务
    background_tasks.add_task(task_service.execute_task, task_entity.id)
    
    # 转换为TaskResponse
    return TaskResponse(
        id=task_entity.id,
        type=task_entity.type,
        input=task_entity.input,
        status=task_entity.status,
        created_at=task_entity.created_at,
        graph_id=task_entity.graph_id,
        params=task_entity.params,
        processing_time=task_entity.processing_time,
        error_message=task_entity.error_message,
        crawl_stage=task_entity.crawl_stage,
        current_round=task_entity.current_round,
        urls_processed=task_entity.urls_processed,
        urls_pending=task_entity.urls_pending,
        articles_processed=task_entity.articles_processed,
        articles_pending=task_entity.articles_pending,
        average_url_time=task_entity.average_url_time,
        average_article_time=task_entity.average_article_time,
        estimated_time_remaining=task_entity.estimated_time_remaining
    )

@router.get("/", response_model=List[TaskResponse])
def list_tasks():
    """列出所有任务"""
    tasks = task_service.list_tasks()
    # 转换为TaskResponse列表
    return [
        TaskResponse(
            id=task.id,
            type=task.type,
            input=task.input,
            status=task.status,
            created_at=task.created_at,
            graph_id=task.graph_id,
            params=task.params,
            processing_time=task.processing_time,
            error_message=task.error_message,
            crawl_stage=task.crawl_stage,
            current_round=task.current_round,
            urls_processed=task.urls_processed,
            urls_pending=task.urls_pending,
            articles_processed=task.articles_processed,
            articles_pending=task.articles_pending,
            average_url_time=task.average_url_time,
            average_article_time=task.average_article_time,
            estimated_time_remaining=task.estimated_time_remaining
        ) for task in tasks
    ]

@router.get("/{task_id}", response_model=TaskResponse)
def get_task(task_id: str):
    """获取特定任务"""
    task = task_service.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    # 转换为TaskResponse
    return TaskResponse(
        id=task.id,
        type=task.type,
        input=task.input,
        status=task.status,
        created_at=task.created_at,
        graph_id=task.graph_id,
        params=task.params,
        processing_time=task.processing_time,
        error_message=task.error_message,
        crawl_stage=task.crawl_stage,
        current_round=task.current_round,
        urls_processed=task.urls_processed,
        urls_pending=task.urls_pending,
        articles_processed=task.articles_processed,
        articles_pending=task.articles_pending,
        average_url_time=task.average_url_time,
        average_article_time=task.average_article_time,
        estimated_time_remaining=task.estimated_time_remaining
    )

@router.delete("/{task_id}")
def delete_task(task_id: str):
    """删除特定任务"""
    deleted = task_service.delete_task(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"message": "任务删除成功"}
