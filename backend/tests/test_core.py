import unittest
import os
import tempfile
from backend.entity import KnowledgeGraph, Node, Edge
from backend.dao import GraphDAO, TaskDAO
from backend.service import GraphService, KGBuilderService, TaskService
from backend.entity import Task, TaskType

class TestKnowledgeGraph(unittest.TestCase):
    """测试知识图谱核心功能"""
    
    def test_create_graph(self):
        """测试创建知识图谱"""
        graph = KnowledgeGraph()
        self.assertIsNotNone(graph.graph_id)
        self.assertEqual(len(graph.nodes), 0)
        self.assertEqual(len(graph.edges), 0)
    
    def test_add_node_and_edge(self):
        """测试添加节点和边"""
        graph = KnowledgeGraph()
        node1 = Node(name="测试节点1", category="测试类别")
        node2 = Node(name="测试节点2", category="测试类别")
        
        graph.add_node(node1)
        graph.add_node(node2)
        
        self.assertEqual(len(graph.nodes), 2)
        self.assertIn(node1.id, graph.nodes)
        self.assertIn(node2.id, graph.nodes)
        
        edge = Edge(source=node1.id, target=node2.id, relationship="测试关系")
        graph.add_edge(edge)
        
        self.assertEqual(len(graph.edges), 1)
        self.assertIn(edge.id, graph.edges)

class TestGraphDAO(unittest.TestCase):
    """测试图谱数据访问对象"""
    
    def setUp(self):
        """设置测试环境"""
        self.temp_dir = tempfile.mkdtemp()
        self.graph_dao = GraphDAO(storage_dir=self.temp_dir)
    
    def tearDown(self):
        """清理测试环境"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_save_and_load_graph(self):
        """测试保存和加载知识图谱"""
        # 创建测试图谱
        graph = KnowledgeGraph()
        node1 = Node(name="测试节点1", category="测试类别")
        node2 = Node(name="测试节点2", category="测试类别")
        edge = Edge(source=node1.id, target=node2.id, relationship="测试关系")
        graph.add_node(node1)
        graph.add_node(node2)
        graph.add_edge(edge)
        
        # 保存图谱
        self.graph_dao.save_graph(graph)
        
        # 检查文件是否存在
        file_path = os.path.join(self.temp_dir, f"{graph.graph_id}.json")
        self.assertTrue(os.path.exists(file_path))
        
        # 加载图谱
        loaded_graph = self.graph_dao.get_graph(graph.graph_id)
        self.assertIsNotNone(loaded_graph)
        self.assertEqual(loaded_graph.graph_id, graph.graph_id)
        self.assertEqual(len(loaded_graph.nodes), 2)
        self.assertEqual(len(loaded_graph.edges), 1)

class TestKGBuilderService(unittest.TestCase):
    """测试知识图谱构建服务"""
    
    def setUp(self):
        """设置测试环境"""
        self.kg_builder = KGBuilderService()
    
    def test_build_from_person(self):
        """测试从科研人物构建知识图谱"""
        graph = self.kg_builder.build_from_person("张三")
        self.assertIsNotNone(graph)
        self.assertGreater(len(graph.nodes), 0)
        self.assertGreater(len(graph.edges), 0)
    
    def test_build_from_deep_search(self):
        """测试从深度搜索构建知识图谱"""
        graph = self.kg_builder.build_from_deep_search("机器学习", depth=2)
        self.assertIsNotNone(graph)
        self.assertEqual(len(graph.nodes), 3)  # 1个关键词节点 + 2个相关领域节点
        self.assertEqual(len(graph.edges), 2)  # 2条边
    
    def test_build_from_text(self):
        """测试从文本构建知识图谱"""
        text = "机器学习是人工智能的一个分支，深度学习是机器学习的一个分支。"
        graph = self.kg_builder.build_from_text(text)
        self.assertIsNotNone(graph)
        self.assertGreater(len(graph.nodes), 0)

class TestTaskService(unittest.TestCase):
    """测试任务服务"""
    
    def setUp(self):
        """设置测试环境"""
        self.task_service = TaskService()
    
    def test_create_task(self):
        """测试创建任务"""
        task = self.task_service.create_task(
            task_type=TaskType.ONE_CLICK,
            input_data="张三",
            params={}
        )
        self.assertIsNotNone(task)
        self.assertEqual(task.type, TaskType.ONE_CLICK)
        self.assertEqual(task.input, "张三")
        self.assertEqual(task.status, "待处理")
    
    def test_delete_task(self):
        """测试删除任务"""
        # 创建测试任务
        task = self.task_service.create_task(
            task_type=TaskType.ONE_CLICK,
            input_data="李四",
            params={}
        )
        task_id = task.id
        
        # 验证任务创建成功
        self.assertIsNotNone(task)
        
        # 删除任务
        deleted = self.task_service.delete_task(task_id)
        
        # 验证删除成功
        self.assertTrue(deleted)
        
        # 验证任务已不存在
        deleted_task = self.task_service.get_task(task_id)
        self.assertIsNone(deleted_task)

if __name__ == "__main__":
    unittest.main()
