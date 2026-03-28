from typing import Dict, List, Optional
from dataclasses import dataclass
import uuid

@dataclass
class Node:
    """节点实体"""
    id: str  # 唯一标识符
    name: str  # 节点名称
    category: str  # 节点类别
    properties: Optional[Dict] = None  # 节点属性
    
    def __init__(self, name: str, category: str, properties: Optional[Dict] = None, id: Optional[str] = None):
        self.id = id or str(uuid.uuid4())
        self.name = name
        self.category = category
        self.properties = properties or {}

@dataclass
class Edge:
    """边实体"""
    id: str  # 唯一标识符
    source: str  # 源节点ID
    target: str  # 目标节点ID
    relationship: str  # 关系类型
    properties: Optional[Dict] = None  # 边属性
    
    def __init__(self, source: str, target: str, relationship: str, properties: Optional[Dict] = None, id: Optional[str] = None):
        self.id = id or str(uuid.uuid4())
        self.source = source
        self.target = target
        self.relationship = relationship
        self.properties = properties or {}

class KnowledgeGraph:
    """知识图谱实体"""
    def __init__(self, graph_id: Optional[str] = None):
        self.graph_id = graph_id or str(uuid.uuid4())
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, Edge] = {}
        
    def add_node(self, node: Node):
        """添加节点"""
        self.nodes[node.id] = node
        
    def add_edge(self, edge: Edge):
        """添加边"""
        self.edges[edge.id] = edge
        
    def get_node(self, node_id: str) -> Optional[Node]:
        """获取节点"""
        return self.nodes.get(node_id)
        
    def get_edge(self, edge_id: str) -> Optional[Edge]:
        """获取边"""
        return self.edges.get(edge_id)
        
    def get_related_nodes(self, node_id: str) -> List[Node]:
        """获取相关节点"""
        related_node_ids = set()
        for edge in self.edges.values():
            if edge.source == node_id:
                related_node_ids.add(edge.target)
            elif edge.target == node_id:
                related_node_ids.add(edge.source)
        return [self.nodes[node_id] for node_id in related_node_ids if node_id in self.nodes]
