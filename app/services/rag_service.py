import os
import asyncio
import logging
from typing import Optional, Dict, Any, List

from src.config import Config, default_config
from src.exceptions import CollectionNotFoundError, PDFProcessingError

logger = logging.getLogger(__name__)


def _lazy_imports():
    """의존성 지연 로드"""
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_chroma import Chroma
    import markdown as md
    from bs4 import BeautifulSoup
    try:
        from pypdf import PdfReader
    except Exception:
        PdfReader = None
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


class RAGService:
    """RAG 기반 문서 검색 및 응답 생성 서비스"""

    def __init__(self, config: Optional[Config] = None, base_dir: Optional[str] = None):
        self.config = config or default_config
        self._base_dir = base_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._doc_dir = os.path.join(self._base_dir, "documents")
        self._persist_base = os.path.join(self._base_dir, "chroma_collections")

        os.makedirs(self._doc_dir, exist_ok=True)
        os.makedirs(self._persist_base, exist_ok=True)

        # 현재 컬렉션 상태
        self._current_collection: Optional[str] = None

        logger.info("RAGService 초기화 완료")

    @property
    def current_collection(self) -> Optional[str]:
        """현재 활성 컬렉션 이름"""
        return self._current_collection

    @current_collection.setter
    def current_collection(self, value: Optional[str]):
        self._current_collection = value

    @property
    def doc_dir(self) -> str:
        """문서 저장 디렉토리"""
        return self._doc_dir

    def _get_collection_paths(self, collection_name: str) -> Dict[str, str]:
        """컬렉션 경로 반환"""
        return {"persist_directory": os.path.join(self._persist_base, collection_name)}

    def _load_vector_store(self, collection_name: str):
        """벡터 스토어 로드"""
        libs = _lazy_imports()
        Chroma = libs['Chroma']
        OpenAIEmbeddings = libs['OpenAIEmbeddings']
        paths = self._get_collection_paths(collection_name)
        embeddings = OpenAIEmbeddings(model=self.config.openai.embed_model)
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=paths['persist_directory'],
        )

    def _build_retriever(self, collection_name: str, k: int = 3):
        """검색기 생성"""
        vs = self._load_vector_store(collection_name)
        return vs.as_retriever(search_kwargs={"k": k})

    def _join_context_docs(self, docs) -> str:
        """문서 컨텍스트 결합"""
        try:
            return "\n\n".join(getattr(d, "page_content", str(d)) for d in (docs or []))
        except Exception:
            return ""

    async def preprocess_pdf_to_text(self, pdf_path: str, output_stem: str) -> str:
        """PDF를 텍스트로 변환"""
        libs = _lazy_imports()
        PdfReader = libs['PdfReader']
        md = libs['md']
        BeautifulSoup = libs['BeautifulSoup']

        txt_path = os.path.join(self._doc_dir, f"{output_stem}.txt")

        if PdfReader is None:
            raise PDFProcessingError("pypdf not installed; cannot extract text from PDF.")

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
            raise PDFProcessingError(f"PDF parse error: {e}")

        # 마크다운 정규화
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

    async def split_text_to_documents(self, txt_path: str):
        """텍스트 파일을 문서로 분할"""
        libs = _lazy_imports()
        TextLoader = libs['TextLoader']
        RecursiveCharacterTextSplitter = libs['RecursiveCharacterTextSplitter']

        def _run():
            loader = TextLoader(txt_path, encoding='utf-8')
            docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config.rag.chunk_size,
                chunk_overlap=self.config.rag.chunk_overlap
            )
            return splitter.split_documents(docs)

        return await asyncio.to_thread(_run)

    async def index_documents_into_chroma(self, documents, collection_name: str):
        """문서를 Chroma에 인덱싱"""
        libs = _lazy_imports()
        Chroma = libs['Chroma']
        OpenAIEmbeddings = libs['OpenAIEmbeddings']

        def _run():
            paths = self._get_collection_paths(collection_name)
            os.makedirs(paths['persist_directory'], exist_ok=True)
            embeddings = OpenAIEmbeddings(model=self.config.openai.embed_model)
            store = Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                persist_directory=paths['persist_directory'],
            )
            store.add_documents(documents)
            try:
                store.persist()
            except Exception:
                pass

        await asyncio.to_thread(_run)

    def generate_answer(
        self,
        collection_name: str,
        query: str,
        k: int = 3,
        user_prompt: Optional[str] = None
    ) -> str:
        """RAG 기반 답변 생성"""
        libs = _lazy_imports()
        ChatOpenAI = libs['ChatOpenAI']

        retriever = self._build_retriever(collection_name, k)
        context_docs = retriever.invoke(query)
        context_text = self._join_context_docs(context_docs)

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

        llm = ChatOpenAI(model=self.config.openai.chat_model)
        ai_msg = llm.invoke(final_prompt)
        return getattr(ai_msg, "content", str(ai_msg))

    def generate_free_chat_answer(self, message: str, user_prompt: Optional[str] = None) -> str:
        """일반 대화 응답 생성 (RAG 불필요 시)"""
        libs = _lazy_imports()
        ChatOpenAI = libs['ChatOpenAI']

        llm = ChatOpenAI(model=self.config.openai.chat_model)
        if user_prompt:
            prompt = f"{user_prompt}\n\n사용자 메시지:\n{message}"
        else:
            prompt = (
                "존댓말로 대답해줘. 불필요한 사족은 빼고 1-3문장으로 응답해.\n\n"
                f"사용자 메시지:\n{message}"
            )
        ai_msg = llm.invoke(prompt)
        return getattr(ai_msg, "content", str(ai_msg))

    def summarize_text(self, text: str, instruction: Optional[str] = None) -> str:
        """텍스트 요약"""
        libs = _lazy_imports()
        ChatOpenAI = libs['ChatOpenAI']

        llm = ChatOpenAI(model=self.config.openai.chat_model)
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
