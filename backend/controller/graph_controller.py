from fastapi import APIRouter, HTTPException
from typing import List
from backend.api.schemas.graph import Graph
from backend.service.graph_service import GraphService

router = APIRouter(prefix="/api/graphs", tags=["graphs"])
graph_service = GraphService()

@router.get("/", response_model=List[str])
def list_graphs():
    """列出所有知识图谱ID"""
    return graph_service.list_graphs()

@router.get("/{graph_id}", response_model=Graph)
def get_graph(graph_id: str):
    """获取特定知识图谱"""
    graph = graph_service.get_graph(graph_id)
    if not graph:
        raise HTTPException(status_code=404, detail="知识图谱不存在")
    
    # 转换为Graph模型
    return Graph(
        graph_id=graph.graph_id,
        nodes=[
            {
                "id": node.id,
                "name": node.name,
                "category": node.category,
                "properties": node.properties
            } for node in graph.nodes.values()
        ],
        edges=[
            {
                "id": edge.id,
                "source": edge.source,
                "target": edge.target,
                "relationship": edge.relationship,
                "properties": edge.properties
            } for edge in graph.edges.values()
        ]
    )

@router.delete("/{graph_id}")
def delete_graph(graph_id: str):
    """删除知识图谱"""
    success = graph_service.delete_graph(graph_id)
    if not success:
        raise HTTPException(status_code=404, detail="知识图谱不存在")
    return {"message": "知识图谱已删除"}
