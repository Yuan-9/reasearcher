from typing import List, Optional
import json
import os
from datetime import datetime
from backend.entity.task import Task, TaskType, TaskStatus

class TaskDAO:
    """任务数据访问对象"""
    def __init__(self, storage_dir: str = "data/tasks"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        
    def save_task(self, task: Task) -> None:
        """保存任务"""
        file_path = os.path.join(self.storage_dir, f"{task.id}.json")
        data = {
            "id": task.id,
            "type": task.type.value,
            "input": task.input,
            "status": task.status.value,
            "created_at": task.created_at.isoformat(),
            "graph_id": task.graph_id,
            "params": task.params,
            "processing_time": task.processing_time,
            "error_message": task.error_message,
            # 进度相关字段
            "crawl_stage": task.crawl_stage,
            "current_round": task.current_round,
            "urls_processed": task.urls_processed,
            "urls_pending": task.urls_pending,
            "articles_processed": task.articles_processed,
            "articles_pending": task.articles_pending,
            "average_url_time": task.average_url_time,
            "average_article_time": task.average_article_time,
            "estimated_time_remaining": task.estimated_time_remaining
        }
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """获取任务"""
        file_path = os.path.join(self.storage_dir, f"{task_id}.json")
        if not os.path.exists(file_path):
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        task = Task(
            task_type=TaskType(data["type"]),
            input_data=data["input"],
            params=data.get("params", {})
        )
        task.id = data["id"]
        task.status = TaskStatus(data["status"])
        task.created_at = datetime.fromisoformat(data["created_at"])
        task.graph_id = data.get("graph_id")
        task.processing_time = data.get("processing_time")
        task.error_message = data.get("error_message")
        
        # 进度相关字段
        task.crawl_stage = data.get("crawl_stage")
        task.current_round = data.get("current_round")
        task.urls_processed = data.get("urls_processed", 0)
        task.urls_pending = data.get("urls_pending", 0)
        task.articles_processed = data.get("articles_processed", 0)
        task.articles_pending = data.get("articles_pending", 0)
        task.average_url_time = data.get("average_url_time", 0.0)
        task.average_article_time = data.get("average_article_time", 0.0)
        task.estimated_time_remaining = data.get("estimated_time_remaining", 0.0)
        
        return task
    
    def list_tasks(self) -> List[Task]:
        """列出所有任务"""
        tasks = []
        for filename in os.listdir(self.storage_dir):
            if filename.endswith(".json"):
                file_path = os.path.join(self.storage_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    task = Task(
                        task_type=TaskType(data["type"]),
                        input_data=data["input"],
                        params=data.get("params", {})
                    )
                    task.id = data["id"]
                    task.status = TaskStatus(data["status"])
                    task.created_at = datetime.fromisoformat(data["created_at"])
                    task.graph_id = data.get("graph_id")
                    task.processing_time = data.get("processing_time")
                    task.error_message = data.get("error_message")
                    
                    # 进度相关字段
                    task.crawl_stage = data.get("crawl_stage")
                    task.current_round = data.get("current_round")
                    task.urls_processed = data.get("urls_processed", 0)
                    task.urls_pending = data.get("urls_pending", 0)
                    task.articles_processed = data.get("articles_processed", 0)
                    task.articles_pending = data.get("articles_pending", 0)
                    task.average_url_time = data.get("average_url_time", 0.0)
                    task.average_article_time = data.get("average_article_time", 0.0)
                    task.estimated_time_remaining = data.get("estimated_time_remaining", 0.0)
                    
                    tasks.append(task)
                except Exception as e:
                    # 跳过损坏的任务文件
                    continue
        # 按创建时间倒序排序
        tasks.sort(key=lambda t: t.created_at, reverse=True)
        return tasks
    
    def delete_task(self, task_id: str) -> bool:
        """删除任务"""
        file_path = os.path.join(self.storage_dir, f"{task_id}.json")
        if os.path.exists(file_path):
            os.remove(file_path)
            return True
        return False
