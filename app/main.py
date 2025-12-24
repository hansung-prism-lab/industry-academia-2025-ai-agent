from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import json
import os
import uuid
import asyncio
from typing import Optional, Dict, List

from .agent import route_message

load_dotenv()

app = FastAPI(title="sw-agent-fastapi", version="0.2.0")


class ChatRequest(BaseModel):
    message: str
    history: list | None = None
    # RAG 옵션 (선택): 모델이 use_rag=true로 판단했을 때 사용
    collection: Optional[str] = None
    k: int = 3
    prompt: Optional[str] = None
    # 세션 기반 대화 메모리 (선택): 없으면 서버가 새로 발급
    session_id: Optional[str] = None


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
                    history_for_agent = body.history  # 타입 유효성은 route_message에서 재보정
            except Exception:
                pass

        result = await route_message(body.message, history_for_agent)

        # 필요 시 RAG 수행: action이 chat이고 use_rag=true 인 경우
        if result.get("action") == "chat" and result.get("use_rag") is True:
            collection_name = body.collection or rag_state.get("current_collection")
            if not collection_name:
                # 컬렉션이 없으면 안내
                result["need_clarification"] = True
                result["reply"] = (result.get("reply") or "") + "\n(참고: RAG가 필요하지만 컬렉션이 없습니다. 먼저 PDF를 업로드해 컬렉션을 준비해 주세요.)"
            else:
                try:
                    content = await asyncio.to_thread(_generate_answer, collection_name, body.message, body.k, body.prompt)
                    result["reply"] = content
                except Exception as e:
                    # RAG 실패 시 기존 답변 유지하고 힌트만 추가
                    hint = f"\n(RAG 조회 중 오류: {e})"
                    result["reply"] = (result.get("reply") or "") + hint

        # RAG가 필요 없고 일반 대화(action=chat)인 경우
        if result.get("action") == "chat" and not result.get("use_rag", False):
            try:
                if _is_summary_request(body.message):
                    last = _get_last_assistant_reply(history_for_agent)
                    if last:
                        content = await asyncio.to_thread(_summarize_text, last, body.prompt)
                        result["reply"] = content
                    else:
                        content = await asyncio.to_thread(_generate_free_chat_answer, body.message, body.prompt)
                        result["reply"] = content
                else:
                    content = await asyncio.to_thread(_generate_free_chat_answer, body.message, body.prompt)
                    result["reply"] = content
            except Exception as e:
                result["reply"] = (result.get("reply") or "") + f"\n(대화 생성 중 오류: {e})"

        # 메모리에 대화 축적 (간단 캐시, 과도 성장 방지 위해 최대 50 turn 유지)
        try:
            assistant_reply = result.get("reply") or ""
            updated = history_for_agent + [
                {"role": "user", "content": body.message},
                {"role": "assistant", "content": str(assistant_reply)},
            ]
            if len(updated) > 100:  # role 쌍 기준 약 50 턴 보관
                updated = updated[-100:]
            memory_store[session_id] = updated
        except Exception:
            pass

        result["session_id"] = session_id
        result["history_len"] = len(memory_store.get(session_id, []))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        session_id: Optional[str] = None  # 연결 수명 동안 유지
        while True:
            text = await ws.receive_text()
            try:
                payload = json.loads(text)
                message = payload.get("message", "")
                # 연결 고정 세션 식별자: 페이로드에 없으면 최초 1회 생성
                incoming_sid = payload.get("session_id")
                if incoming_sid:
                    session_id = incoming_sid
                elif not session_id:
                    session_id = uuid.uuid4().hex

                # 서버 세션 메모리
                history_for_agent: List[Dict[str, str]] = memory_store.get(session_id, [])  # type: ignore[arg-type]
                # 세션 메모리가 비어있고, 클라이언트 history가 있으면 초기화로 사용
                if (not history_for_agent) and isinstance(payload.get("history"), list) and payload.get("history"):
                    history_for_agent = payload.get("history")  # type: ignore[assignment]

                result = await route_message(message, history_for_agent)

                # 필요 시 RAG 수행
                if result.get("action") == "chat" and result.get("use_rag") is True:
                    collection_name = payload.get("collection") or rag_state.get("current_collection")
                    if not collection_name:
                        result["need_clarification"] = True
                        result["reply"] = (result.get("reply") or "") + "\n(참고: RAG가 필요하지만 컬렉션이 없습니다. 먼저 PDF를 업로드해 컬렉션을 준비해 주세요.)"
                    else:
                        try:
                            content = await asyncio.to_thread(_generate_answer, collection_name, message, int(payload.get("k", 3)), payload.get("prompt"))
                            result["reply"] = content
                        except Exception as e:
                            result["reply"] = (result.get("reply") or "") + f"\n(RAG 조회 중 오류: {e})"

                # 일반 대화 응답 생성
                if result.get("action") == "chat" and not result.get("use_rag", False):
                    try:
                        if _is_summary_request(message):
                            last = _get_last_assistant_reply(history_for_agent)
                            if last:
                                content = await asyncio.to_thread(_summarize_text, last, payload.get("prompt"))
                                result["reply"] = content
                            else:
                                content = await asyncio.to_thread(_generate_free_chat_answer, message, payload.get("prompt"))
                                result["reply"] = content
                        else:
                            content = await asyncio.to_thread(_generate_free_chat_answer, message, payload.get("prompt"))
                            result["reply"] = content
                    except Exception as e:
                        result["reply"] = (result.get("reply") or "") + f"\n(대화 생성 중 오류: {e})"

                # 세션 메모리 업데이트
                try:
                    assistant_reply = result.get("reply") or ""
                    updated = history_for_agent + [
                        {"role": "user", "content": message},
                        {"role": "assistant", "content": str(assistant_reply)},
                    ]
                    if len(updated) > 100:
                        updated = updated[-100:]
                    memory_store[session_id] = updated
                except Exception:
                    pass

                result["session_id"] = session_id
                result["history_len"] = len(memory_store.get(session_id, []))  # type: ignore[arg-type]
                await ws.send_text(json.dumps(result, ensure_ascii=False))
            except Exception as e:
                await ws.send_text(json.dumps({"ok": False, "error": str(e)}))
    except WebSocketDisconnect:
        pass


@app.get("/")
def health():
    return {"ok": True, "service": "sw-agent-fastapi"}


# ===================== RAG (PDF -> Chroma -> Ask) minimal endpoints =====================
# Dependencies: langchain, langchain-community, langchain-text-splitters, langchain-openai, langchain-chroma,
# markdown, beautifulsoup4, pypdf

# Lazy imports to avoid affecting existing endpoints if deps are missing
def _lazy_imports():
    from langchain_community.document_loaders import TextLoader  # type: ignore
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # type: ignore
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI  # type: ignore
    from langchain_chroma import Chroma  # type: ignore
    import markdown as md  # type: ignore
    from bs4 import BeautifulSoup  # type: ignore
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception:
        PdfReader = None  # type: ignore
    return {
        'TextLoader': TextLoader,
        'RecursiveCharacterTextSplitter': RecursiveCharacterTextSplitter,
        'OpenAIEmbeddings': OpenAIEmbeddings,
        'ChatOpenAI': ChatOpenAI,
        'Chroma': Chroma,
        'md': md,
        'BeautifulSoup': BeautifulSoup,
        'PdfReader': PdfReader,
    }


# Storage paths for RAG artifacts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(BASE_DIR, "documents")
PERSIST_BASE = os.path.join(BASE_DIR, "chroma_collections")
os.makedirs(DOC_DIR, exist_ok=True)
os.makedirs(PERSIST_BASE, exist_ok=True)

# simple in-memory state
rag_state: Dict[str, Optional[str]] = {"current_collection": None}

# 세션 기반 대화 메모리 (서버 메모리, 프로세스 종료 시 사라짐)
memory_store: Dict[str, List[Dict[str, str]]] = {}


class RagAskBody(BaseModel):
    message: str
    collection: Optional[str] = None
    k: int = 3
    prompt: Optional[str] = None


def _get_collection_paths(collection_name: str) -> Dict[str, str]:
    return {"persist_directory": os.path.join(PERSIST_BASE, collection_name)}


def _load_vector_store(collection_name: str):
    libs = _lazy_imports()
    Chroma = libs['Chroma']
    OpenAIEmbeddings = libs['OpenAIEmbeddings']
    paths = _get_collection_paths(collection_name)
    embeddings = OpenAIEmbeddings(model=os.getenv('OPENAI_EMBED_MODEL', 'text-embedding-3-large'))
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=paths['persist_directory'],
    )


def _build_retriever(collection_name: str, k: int = 3):
    vs = _load_vector_store(collection_name)
    return vs.as_retriever(search_kwargs={"k": k})


async def _preprocess_pdf_to_text(pdf_path: str, output_stem: str) -> str:
    libs = _lazy_imports()
    PdfReader = libs['PdfReader']
    md = libs['md']
    BeautifulSoup = libs['BeautifulSoup']

    txt_path = os.path.join(DOC_DIR, f"{output_stem}.txt")

    # Simple fallback: extract plain text via pypdf
    if PdfReader is None:
        raise HTTPException(status_code=500, detail="pypdf not installed; cannot extract text from PDF.")
    try:
        reader = PdfReader(pdf_path)
        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                texts.append("")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("\n\n".join(texts))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF parse error: {e}")

    # Normalize any markdown to plain text if needed (placeholder in case later we save md)
    try:
        with open(txt_path, 'r', encoding='utf-8') as rf:
            content = rf.read()
        html = md.markdown(content)
        soup = BeautifulSoup(html, 'html.parser')
        plain = soup.get_text()
        with open(txt_path, 'w', encoding='utf-8') as wf:
            wf.write(plain)
    except Exception:
        pass

    return txt_path


def _join_context_docs(docs) -> str:
    try:
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in (docs or []))
    except Exception:
        return ""


async def _split_text_to_documents(txt_path: str):
    libs = _lazy_imports()
    TextLoader = libs['TextLoader']
    RecursiveCharacterTextSplitter = libs['RecursiveCharacterTextSplitter']

    def _run():
        loader = TextLoader(txt_path, encoding='utf-8')
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
        return splitter.split_documents(docs)

    return await asyncio.to_thread(_run)


async def _index_documents_into_chroma(documents, collection_name: str):
    libs = _lazy_imports()
    Chroma = libs['Chroma']
    OpenAIEmbeddings = libs['OpenAIEmbeddings']

    def _run():
        paths = _get_collection_paths(collection_name)
        os.makedirs(paths['persist_directory'], exist_ok=True)
        embeddings = OpenAIEmbeddings(model=os.getenv('OPENAI_EMBED_MODEL', 'text-embedding-3-large'))
        store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=paths['persist_directory'],
        )
        store.add_documents(documents)
        try:
            store.persist()  # type: ignore[attr-defined]
        except Exception:
            pass

    await asyncio.to_thread(_run)


def _generate_answer(collection_name: str, query: str, k: int = 3, user_prompt: Optional[str] = None) -> str:
    libs = _lazy_imports()
    ChatOpenAI = libs['ChatOpenAI']
    retriever = _build_retriever(collection_name, k)
    context_docs = retriever.invoke(query)
    context_text = _join_context_docs(context_docs)
    default_template = (
        "당신은 업로드된 문서들을 기반으로 질문에 답하는 조교입니다."
        "다음 컨텍스트를 참고해 질문에 답하세요.\n\n컨텍스트:\n{context}\n\n질문:\n{question}\n\n답변:"
    )
    if user_prompt:
        if ("{context}" in user_prompt) or ("{question}" in user_prompt):
            final_prompt = user_prompt.format(context=context_text, question=query)
        else:
            final_prompt = f"{user_prompt}\n\n컨텍스트:\n{context_text}\n\n질문:\n{query}\n\n답변:"
    else:
        final_prompt = default_template.format(context=context_text, question=query)
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"))
    ai_msg = llm.invoke(final_prompt)
    return getattr(ai_msg, "content", str(ai_msg))


def _generate_free_chat_answer(message: str, user_prompt: Optional[str] = None) -> str:
    """일반 대화 응답을 생성합니다. RAG가 필요하지 않을 때 사용됩니다."""
    libs = _lazy_imports()
    ChatOpenAI = libs['ChatOpenAI']
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"))
    if user_prompt:
        prompt = f"{user_prompt}\n\n사용자 메시지:\n{message}"
    else:
        prompt = (
            "존댓말로 대답해줘. 불필요한 사족은 빼고 1-3문장으로 응답해.\n\n"
            f"사용자 메시지:\n{message}"
        )
    ai_msg = llm.invoke(prompt)
    return getattr(ai_msg, "content", str(ai_msg))


def _is_summary_request(message: str) -> bool:
    if not isinstance(message, str):
        return False
    m = message.strip()
    keywords = [
        "요약", "다시 요약", "간단", "짧게", "핵심만", "한 줄", "한줄",
        "짧은 요약", "요점", "줄여", "요약해", "요약해줘",
    ]
    return any(kw in m for kw in keywords)


def _get_last_assistant_reply(history: List[Dict[str, str]]) -> Optional[str]:
    if not isinstance(history, list):
        return None
    for item in reversed(history):
        if isinstance(item, dict) and item.get("role") == "assistant":
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return None


def _summarize_text(text: str, instruction: Optional[str] = None) -> str:
    libs = _lazy_imports()
    ChatOpenAI = libs['ChatOpenAI']
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"))
    if instruction:
        prompt = (
            f"다음 내용을 {instruction} 지침을 반영해 간결하게 한국어로 1-3문장으로 요약해줘.\n\n" 
            f"내용:\n{text}"
        )
    else:
        prompt = (
            "다음 내용을 간결하게 한국어로 1-3문장으로 요약해줘. 불필요한 수식어는 빼고 핵심만 정리해.\n\n"
            f"내용:\n{text}"
        )
    ai_msg = llm.invoke(prompt)
    return getattr(ai_msg, "content", str(ai_msg))


@app.post("/rag/upload_pdf")
async def rag_upload_pdf(file: UploadFile = File(...), collection: Optional[str] = Form(None)):
    try:
        collection_name = collection or f"collection_{uuid.uuid4().hex[:8]}"
        upload_path = os.path.join(DOC_DIR, file.filename)
        with open(upload_path, 'wb') as f:
            f.write(await file.read())
        stem = os.path.splitext(os.path.basename(upload_path))[0]
        txt_path = await _preprocess_pdf_to_text(upload_path, stem)
        documents = await _split_text_to_documents(txt_path)
        await _index_documents_into_chroma(documents, collection_name)
        rag_state["current_collection"] = collection_name
        return JSONResponse({"status": "ok", "collection": collection_name, "chunks": len(documents)})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag/ask")
async def rag_ask(body: RagAskBody):
    collection_name = body.collection or rag_state.get("current_collection")
    if not collection_name:
        raise HTTPException(status_code=400, detail="No collection available. Upload a PDF first or specify collection.")
    try:
        content = await asyncio.to_thread(_generate_answer, collection_name, body.message, body.k, body.prompt)
        return JSONResponse({"answer": content})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
