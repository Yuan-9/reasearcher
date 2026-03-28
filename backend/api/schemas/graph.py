from pydantic import BaseModel
from typing import Dict, List, Optional

class NodeBase(BaseModel):
    name: str
    category: str
    properties: Optional[Dict] = None

class NodeCreate(NodeBase):
    pass

class Node(NodeBase):
    id: str
    
    class Config:
        from_attributes = True

class EdgeBase(BaseModel):
    source: str
    target: str
    relationship: str
    properties: Optional[Dict] = None

class EdgeCreate(EdgeBase):
    pass

class Edge(EdgeBase):
    id: str
    
    class Config:
        from_attributes = True

class GraphBase(BaseModel):
    pass

class GraphCreate(GraphBase):
    pass

class Graph(GraphBase):
    graph_id: str
    nodes: List[Node]
    edges: List[Edge]
    
    class Config:
        from_attributes = True
