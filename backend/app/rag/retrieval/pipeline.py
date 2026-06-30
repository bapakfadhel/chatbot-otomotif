from typing import List, Dict, Any, Optional, Tuple
from backend.app.rag.retrieval.config import RetrievalConfig
from backend.app.rag.retrieval.embedder import BaseEmbedder, DummyEmbedder
from backend.app.rag.retrieval.retriever import BaseRetriever, InMemoryRetriever
from backend.app.rag.retrieval.chunker import TextChunker
from backend.app.rag.retrieval.reranker import DebertaV3Reranker

class RetrievalPipeline:
    """
    Orchestrator khusus untuk proses retrieval.
    Query -> Embed -> Retrieve -> Filter.
    Also handles Ingestion: Document -> Chunk -> Embed -> Store.
    """
    
    def __init__(self):
        # Dependency Injection (bisa diganti via config)
        self.config = RetrievalConfig()
        self.embedder: BaseEmbedder = DummyEmbedder()
        self.retriever: BaseRetriever = InMemoryRetriever()
        self.chunker = TextChunker()
        self.reranker = DebertaV3Reranker(self.config.reranker_model_id)

    def _build_rerank_trace(
        self,
        before_docs: List[Dict[str, Any]],
        after_docs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        def _summarize(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            summary = []
            for idx, doc in enumerate(documents[:5], start=1):
                metadata = doc.get("metadata") or {}
                content = str(doc.get("content", "") or "")
                summary.append(
                    {
                        "rank": idx,
                        "id": doc.get("id"),
                        "title": metadata.get("title") or metadata.get("filename") or doc.get("title"),
                        "score": float(doc.get("score", 0.0) or 0.0),
                        "vector_score": float(doc.get("vector_score", doc.get("score", 0.0)) or 0.0),
                        "preview": content[:180],
                    }
                )
            return summary

        return {
            "enabled": self.config.enable_reranking,
            "model_id": self.config.reranker_model_id,
            "before": _summarize(before_docs),
            "after": _summarize(after_docs),
        }
        
    async def ingest(self, text: str, metadata: Dict[str, Any]) -> int:
        """
        Ingest raw text into vector store.
        Returns number of chunks added.
        """
        # 1. Chunking
        chunks = self.chunker.chunk_document(text, metadata)
        
        if not chunks:
            return 0
            
        # 2. Embedding
        chunk_texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_batch(chunk_texts)
        
        # 3. Store
        # Prepare docs format for retriever
        docs = []
        for i, chunk in enumerate(chunks):
            doc = {
                "id": f"{metadata.get('filename', 'doc')}_{i}",
                "metadata": chunk["metadata"],
                "payload": {
                    "title": f"{metadata.get('filename', 'Untitled')} - Part {i+1}",
                    "content": chunk["text"]
                }
            }
            docs.append(doc)
            
        self.retriever.add_documents(vectors, docs)
        return len(docs)

    async def run(
        self,
        query: str,
        filters: Optional[Dict] = None,
        include_trace: bool = False,
    ) -> List[Dict[str, Any]] | Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Main entry point for retrieval operations.
        """
        
        # 1. Embed Query
        query_vector = self.embedder.embed_text(query)
        
        # 2. Retrieve Candidates
        raw_results = await self.retriever.retrieve(
            query_vector=query_vector, 
            config=self.config,
            filters=filters
        )
        rerank_trace = self._build_rerank_trace(raw_results, raw_results)

        # 3. Post-Retrieval Processing
        if self.config.enable_reranking and raw_results:
            before_rerank = [doc.copy() for doc in raw_results]
            raw_results = await self.reranker.rerank(query, raw_results)
            rerank_trace = self._build_rerank_trace(before_rerank, raw_results)

        if include_trace:
            return raw_results, rerank_trace

        return raw_results
