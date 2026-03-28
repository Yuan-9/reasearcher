from typing import List, Optional
from backend.entity.task import Task, TaskType, TaskStatus
from backend.entity.graph import KnowledgeGraph
from backend.dao.task_dao import TaskDAO
from backend.service.kg_builder_service import KGBuilderService
from backend.service.graph_service import GraphService
import time

class TaskService:
    """任务服务"""
    def __init__(self):
        self.task_dao = TaskDAO()
        self.kg_builder_service = KGBuilderService()
        self.graph_service = GraphService()
    
    def create_task(self, task_type: TaskType, input_data: str, params: Optional[dict] = None) -> Task:
        """创建任务"""
        task = Task(
            task_type=task_type,
            input_data=input_data,
            params=params
        )
        self.task_dao.save_task(task)
        return task
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """获取任务"""
        return self.task_dao.get_task(task_id)
    
    def list_tasks(self) -> List[Task]:
        """列出所有任务"""
        return self.task_dao.list_tasks()
    
    def delete_task(self, task_id: str) -> bool:
        """删除任务"""
        return self.task_dao.delete_task(task_id)
    
    def update_task_progress(self, task_id: str, **kwargs) -> None:
        """更新任务进度"""
        task = self.task_dao.get_task(task_id)
        if not task:
            return
        
        # 更新进度字段
        if 'crawl_stage' in kwargs:
            task.crawl_stage = kwargs['crawl_stage']
        if 'current_round' in kwargs:
            task.current_round = kwargs['current_round']
        if 'urls_processed' in kwargs:
            task.urls_processed = kwargs['urls_processed']
        if 'urls_pending' in kwargs:
            task.urls_pending = kwargs['urls_pending']
        if 'articles_processed' in kwargs:
            task.articles_processed = kwargs['articles_processed']
        if 'articles_pending' in kwargs:
            task.articles_pending = kwargs['articles_pending']
        if 'average_url_time' in kwargs:
            task.average_url_time = kwargs['average_url_time']
        if 'average_article_time' in kwargs:
            task.average_article_time = kwargs['average_article_time']
        
        # 计算预计剩余时间
        estimated_time = 0.0
        if task.crawl_stage == '爬取' and task.urls_pending > 0:
            # 爬取阶段：剩余时间 = 待处理URL数 × 平均URL处理时间
            estimated_time = task.urls_pending * task.average_url_time
        elif task.crawl_stage == '抽取' and task.articles_pending > 0:
            # 抽取阶段：剩余时间 = 待处理文章数 × 平均文章处理时间
            estimated_time = task.articles_pending * task.average_article_time
        
        task.estimated_time_remaining = estimated_time
        
        # 保存更新后的任务
        self.task_dao.save_task(task)
    
    def execute_task(self, task_id: str) -> None:
        """执行任务"""
        from loguru import logger
        task = self.task_dao.get_task(task_id)
        if not task:
            return
        
        try:
            # 更新任务状态为运行中
            task.status = TaskStatus.RUNNING
            self.task_dao.save_task(task)
            
            # 记录开始时间
            start_time = time.time()
            
            logger.info(f"开始执行任务，ID: {task_id}, 类型: {task.type}, 输入: {task.input}")
            
            # 根据任务类型执行不同的构建逻辑
            if task.type == TaskType.ONE_CLICK:
                graph = self.kg_builder_service.build_from_one_click(task.input, task_id=task.id, task_service=self)
            elif task.type == TaskType.DEEP_SEARCH:
                depth = task.params.get("depth", 3)
                graph = self.kg_builder_service.build_from_deep_search(task.input, depth, task_id=task.id, task_service=self)
            elif task.type == TaskType.TEXT_BUILD:
                graph = self.kg_builder_service.build_from_text(task.input)
            elif task.type == TaskType.PERSISTENT_ARTICLES:
                articles_dir = task.params.get("articles_dir", "")
                graph = self.kg_builder_service.build_from_persistent_articles(articles_dir, task_id=task.id, task_service=self)
            else:
                raise ValueError(f"不支持的任务类型: {task.type}")
            
            # 保存图谱
            self.graph_service.save_graph(graph)
            
            # 更新任务状态为已完成
            task.status = TaskStatus.COMPLETED
            task.graph_id = graph.graph_id
            task.processing_time = time.time() - start_time
            
            logger.info(f"任务执行完成，ID: {task_id}, 图谱ID: {graph.graph_id}, 耗时: {task.processing_time:.2f}秒")
            
        except Exception as e:
            # 更新任务状态为失败
            task.status = TaskStatus.FAILED
            task.error_message = str(e)
            task.processing_time = time.time() - start_time
            
            logger.error(f"任务执行失败，ID: {task_id}, 错误: {e}")
        
        # 保存任务
        self.task_dao.save_task(task)
