from typing import Optional, List
from backend.entity.graph import KnowledgeGraph, Node, Edge
from backend.dao.graph_dao import GraphDAO

class GraphService:
    """知识图谱服务"""
    def __init__(self):
        self.graph_dao = GraphDAO()
    
    def create_graph(self) -> KnowledgeGraph:
        """创建新的知识图谱"""
        return KnowledgeGraph()
    
    def get_graph(self, graph_id: str) -> Optional[KnowledgeGraph]:
        """获取知识图谱"""
        return self.graph_dao.get_graph(graph_id)
    
    def save_graph(self, graph: KnowledgeGraph) -> None:
        """保存知识图谱"""
        self.graph_dao.save_graph(graph)
    
    def delete_graph(self, graph_id: str) -> bool:
        """删除知识图谱"""
        return self.graph_dao.delete_graph(graph_id)
    
    def list_graphs(self) -> List[str]:
        """列出所有知识图谱ID"""
        return self.graph_dao.list_graph_ids()
