from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import Document, GraphEdgeOut, GraphVertexOut, GraphViewOut
from app.rag.graph_store import GraphStoreError, get_graph_store
from app.services.documents import DOC_NOT_FOUND

MAX_GRAPH_VERTICES = 200
MAX_GRAPH_EDGES = 300
GRAPH_READ_FAILED = "GRAPH_READ_FAILED"


def get_document_graph(
    session: Session,
    doc_id: int,
    max_vertices: int = MAX_GRAPH_VERTICES,
    max_edges: int = MAX_GRAPH_EDGES,
) -> GraphViewOut:
    if session.get(Document, doc_id) is None:
        raise AppError(
            DOC_NOT_FOUND,
            "文档不存在",
            status_code=404,
            details={"doc_id": doc_id},
        )
    try:
        data = get_graph_store().fetch_document_graph(
            doc_id, max_vertices, max_edges
        )
    except GraphStoreError as exc:
        raise AppError(
            GRAPH_READ_FAILED,
            "图谱读取失败",
            status_code=500,
        ) from exc
    return GraphViewOut(
        doc_id=doc_id,
        vertices=[GraphVertexOut(**row) for row in data["vertices"]],
        edges=[GraphEdgeOut(**row) for row in data["edges"]],
        truncated=data["truncated"],
        vertex_total=data["vertex_total"],
        edge_total=data["edge_total"],
    )
