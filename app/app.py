from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import json
import os
import uuid
import asyncio
import logging
from typing import Optional, Dict, List

from services import AgentService, RAGService
from src import (
    is_summary_request,
    get_last_assistant_reply,
    update_history,
    default_config
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Agent API",
    description="에이전트 기반 채팅 및 RAG 서비스",
    version="1.0.0"
)

# 서비스 인스턴스
agent_service = AgentService()
rag_service = RAGService()

# 세션 기반 대화 메모리 (서버 메모리, 프로세스 종료 시 사라짐)
memory_store: Dict[str, List[Dict[str, str]]] = {}


class ChatRequest(BaseModel):
    message: str
    history: list | None = None
    # RAG 옵션 (선택): 모델이 use_rag=true로 판단했을 때 사용
    collection: Optional[str] = None
    k: int = 3
    prompt: Optional[str] = None
    # 세션 기반 대화 메모리 (선택): 없으면 서버가 새로 발급
    session_id: Optional[str] = None


class RagAskBody(BaseModel):
    message: str
    collection: Optional[str] = None
    k: int = 3
    prompt: Optional[str] = None


@app.get("/")
def health():
    return {
        "ok": True,
        "service": "agent-api",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /",
            "chat": "POST /chat",
            "websocket": "WS /ws",
            "rag_upload": "POST /rag/upload_pdf",
            "rag_ask": "POST /rag/ask"
        }
    }


@app.post("/chat")
async def api_chat(body: ChatRequest):
    try:
        # 세션 메모리 불러오기
        session_id = body.session_id or uuid.uuid4().hex
        history_for_agent: List[Dict[str, str]] = memory_store.get(session_id, [])

        # 세션 메모리가 비어있고, 클라이언트에서 history를 보냈다면 초기 히스토리로 사용
        if (not history_for_agent) and body.history:
            try:
                if isinstance(body.history, list):
                    history_for_agent = body.history
            except Exception:
                pass

        result = await agent_service.route_message(body.message, history_for_agent)

        # 필요 시 RAG 수행: action이 chat이고 use_rag=true 인 경우
        if result.get("action") == "chat" and result.get("use_rag") is True:
            collection_name = body.collection or rag_service.current_collection
            if not collection_name:
                result["need_clarification"] = True
                result["reply"] = (result.get("reply") or "") + "\n(참고: RAG가 필요하지만 컬렉션이 없습니다. 먼저 PDF를 업로드해 컬렉션을 준비해 주세요.)"
            else:
                try:
                    content = await asyncio.to_thread(
                        rag_service.generate_answer,
                        collection_name,
                        body.message,
                        body.k,
                        body.prompt
                    )
                    result["reply"] = content
                except Exception as e:
                    hint = f"\n(RAG 조회 중 오류: {e})"
                    result["reply"] = (result.get("reply") or "") + hint

        # RAG가 필요 없고 일반 대화(action=chat)인 경우
        if result.get("action") == "chat" and not result.get("use_rag", False):
            try:
                if is_summary_request(body.message):
                    last = get_last_assistant_reply(history_for_agent)
                    if last:
                        content = await asyncio.to_thread(
                            rag_service.summarize_text,
                            last,
                            body.prompt
                        )
                        result["reply"] = content
                    else:
                        content = await asyncio.to_thread(
                            rag_service.generate_free_chat_answer,
                            body.message,
                            body.prompt
                        )
                        result["reply"] = content
                else:
                    content = await asyncio.to_thread(
                        rag_service.generate_free_chat_answer,
                        body.message,
                        body.prompt
                    )
                    result["reply"] = content
            except Exception as e:
                result["reply"] = (result.get("reply") or "") + f"\n(대화 생성 중 오류: {e})"

        # 메모리에 대화 축적
        try:
            assistant_reply = result.get("reply") or ""
            updated = update_history(
                history_for_agent,
                body.message,
                assistant_reply,
                default_config.rag.max_history_turns
            )
            memory_store[session_id] = updated
        except Exception:
            pass

        result["session_id"] = session_id
        result["history_len"] = len(memory_store.get(session_id, []))
        return result

    except Exception as e:
        logger.exception("Chat endpoint error")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        session_id: Optional[str] = None
        while True:
            text = await ws.receive_text()
            try:
                payload = json.loads(text)
                message = payload.get("message", "")

                # 연결 고정 세션 식별자
                incoming_sid = payload.get("session_id")
                if incoming_sid:
                    session_id = incoming_sid
                elif not session_id:
                    session_id = uuid.uuid4().hex

                # 서버 세션 메모리
                history_for_agent: List[Dict[str, str]] = memory_store.get(session_id, [])

                # 세션 메모리가 비어있고, 클라이언트 history가 있으면 초기화로 사용
                if (not history_for_agent) and isinstance(payload.get("history"), list) and payload.get("history"):
                    history_for_agent = payload.get("history")

                result = await agent_service.route_message(message, history_for_agent)

                # 필요 시 RAG 수행
                if result.get("action") == "chat" and result.get("use_rag") is True:
                    collection_name = payload.get("collection") or rag_service.current_collection
                    if not collection_name:
                        result["need_clarification"] = True
                        result["reply"] = (result.get("reply") or "") + "\n(참고: RAG가 필요하지만 컬렉션이 없습니다. 먼저 PDF를 업로드해 컬렉션을 준비해 주세요.)"
                    else:
                        try:
                            content = await asyncio.to_thread(
                                rag_service.generate_answer,
                                collection_name,
                                message,
                                int(payload.get("k", 3)),
                                payload.get("prompt")
                            )
                            result["reply"] = content
                        except Exception as e:
                            result["reply"] = (result.get("reply") or "") + f"\n(RAG 조회 중 오류: {e})"

                # 일반 대화 응답 생성
                if result.get("action") == "chat" and not result.get("use_rag", False):
                    try:
                        if is_summary_request(message):
                            last = get_last_assistant_reply(history_for_agent)
                            if last:
                                content = await asyncio.to_thread(
                                    rag_service.summarize_text,
                                    last,
                                    payload.get("prompt")
                                )
                                result["reply"] = content
                            else:
                                content = await asyncio.to_thread(
                                    rag_service.generate_free_chat_answer,
                                    message,
                                    payload.get("prompt")
                                )
                                result["reply"] = content
                        else:
                            content = await asyncio.to_thread(
                                rag_service.generate_free_chat_answer,
                                message,
                                payload.get("prompt")
                            )
                            result["reply"] = content
                    except Exception as e:
                        result["reply"] = (result.get("reply") or "") + f"\n(대화 생성 중 오류: {e})"

                # 세션 메모리 업데이트
                try:
                    assistant_reply = result.get("reply") or ""
                    updated = update_history(
                        history_for_agent,
                        message,
                        assistant_reply,
                        default_config.rag.max_history_turns
                    )
                    memory_store[session_id] = updated
                except Exception:
                    pass

                result["session_id"] = session_id
                result["history_len"] = len(memory_store.get(session_id, []))
                await ws.send_text(json.dumps(result, ensure_ascii=False))

            except Exception as e:
                await ws.send_text(json.dumps({"ok": False, "error": str(e)}))

    except WebSocketDisconnect:
        pass


@app.post("/rag/upload_pdf")
async def rag_upload_pdf(file: UploadFile = File(...), collection: Optional[str] = Form(None)):
    try:
        collection_name = collection or f"collection_{uuid.uuid4().hex[:8]}"
        upload_path = os.path.join(rag_service.doc_dir, file.filename)

        with open(upload_path, 'wb') as f:
            f.write(await file.read())

        stem = os.path.splitext(os.path.basename(upload_path))[0]
        txt_path = await rag_service.preprocess_pdf_to_text(upload_path, stem)
        documents = await rag_service.split_text_to_documents(txt_path)
        await rag_service.index_documents_into_chroma(documents, collection_name)

        rag_service.current_collection = collection_name

        return JSONResponse({
            "status": "ok",
            "collection": collection_name,
            "chunks": len(documents)
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("PDF upload error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag/ask")
async def rag_ask(body: RagAskBody):
    collection_name = body.collection or rag_service.current_collection
    if not collection_name:
        raise HTTPException(
            status_code=400,
            detail="No collection available. Upload a PDF first or specify collection."
        )
    try:
        content = await asyncio.to_thread(
            rag_service.generate_answer,
            collection_name,
            body.message,
            body.k,
            body.prompt
        )
        return JSONResponse({"answer": content})
    except Exception as e:
        logger.exception("RAG ask error")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8002,
        reload=True
    )
