from typing import Optional, List
import json
import os
from backend.entity.graph import KnowledgeGraph, Node, Edge

class GraphDAO:
    """知识图谱数据访问对象"""
    def __init__(self, storage_dir: str = "data/graphs"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        
    def save_graph(self, graph: KnowledgeGraph) -> None:
        """保存知识图谱"""
        file_path = os.path.join(self.storage_dir, f"{graph.graph_id}.json")
        data = {
            "graph_id": graph.graph_id,
            "nodes": [
                {
                    "id": node.id,
                    "name": node.name,
                    "category": node.category,
                    "properties": node.properties
                } for node in graph.nodes.values()
            ],
            "edges": [
                {
                    "id": edge.id,
                    "source": edge.source,
                    "target": edge.target,
                    "relationship": edge.relationship,
                    "properties": edge.properties
                } for edge in graph.edges.values()
            ]
        }
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_graph(self, graph_id: str) -> Optional[KnowledgeGraph]:
        """获取知识图谱"""
        file_path = os.path.join(self.storage_dir, f"{graph_id}.json")
        if not os.path.exists(file_path):
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        graph = KnowledgeGraph(data["graph_id"])
        # 加载节点
        for node_data in data["nodes"]:
            node = Node(
                id=node_data["id"],
                name=node_data["name"],
                category=node_data["category"],
                properties=node_data.get("properties", {})
            )
            graph.add_node(node)
        
        # 加载边
        for edge_data in data["edges"]:
            edge = Edge(
                id=edge_data["id"],
                source=edge_data["source"],
                target=edge_data["target"],
                relationship=edge_data["relationship"],
                properties=edge_data.get("properties", {})
            )
            graph.add_edge(edge)
        
        return graph
    
    def delete_graph(self, graph_id: str) -> bool:
        """删除知识图谱"""
        file_path = os.path.join(self.storage_dir, f"{graph_id}.json")
        if os.path.exists(file_path):
            os.remove(file_path)
            return True
        return False
    
    def list_graph_ids(self) -> List[str]:
        """列出所有知识图谱ID"""
        graph_ids = []
        for filename in os.listdir(self.storage_dir):
            if filename.endswith(".json"):
                graph_id = filename[:-5]  # 移除.json后缀
                graph_ids.append(graph_id)
        return graph_ids
