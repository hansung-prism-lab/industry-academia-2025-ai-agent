import os
from typing import Any, Dict
from openai import OpenAI
from pinecone import Pinecone


async def rag_search(payload: Dict[str, Any]):
    query: str = payload.get("query")
    topK: int = int(payload.get("topK", 3))
    filter_ = payload.get("filter")

    if not isinstance(query, str) or not query.strip():
        return {"ok": False, "error": "query (string) is required"}

    index_name = os.getenv("PINECONE_INDEX")
    if not index_name:
        return {"ok": False, "error": "PINECONE_INDEX is not set"}
    if not os.getenv("PINECONE_API_KEY"):
        return {"ok": False, "error": "PINECONE_API_KEY is not set"}
    if not os.getenv("OPENAI_API_KEY"):
        return {"ok": False, "error": "OPENAI_API_KEY is not set"}

    embed_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    # 1) Embed query
    oai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
    emb = oai.embeddings.create(model=embed_model, input=[query])
    qvec = emb.data[0].embedding

    # 2) Query Pinecone
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(index_name)
    kwargs = {
        "topK": topK,
        "vector": qvec,
        "includeValues": False,
        "includeMetadata": True,
    }
    namespace = os.getenv("PINECONE_NAMESPACE")
    if namespace:
        kwargs["namespace"] = namespace
    if filter_ is not None:
        kwargs["filter"] = filter_

    res = index.query(**kwargs)
    items = []
    for m in res.get("matches", []) or []:
        items.append({
            "id": m.get("id"),
            "score": m.get("score"),
            "metadata": m.get("metadata", {}),
        })

    return {"ok": True, "result": items}
