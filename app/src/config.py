from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class OpenAIConfig:
    """OpenAI API 관련 설정"""
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-large"
    temperature: float = 0.3

    def __post_init__(self):
        self.api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = self.base_url or os.getenv("OPENAI_BASE_URL")
        self.chat_model = os.getenv("OPENAI_CHAT_MODEL", self.chat_model)
        self.embed_model = os.getenv("OPENAI_EMBED_MODEL", self.embed_model)


@dataclass
class RAGConfig:
    """RAG 관련 설정"""
    chunk_size: int = 1200
    chunk_overlap: int = 200
    default_k: int = 3
    max_history_turns: int = 50  # 대화 히스토리 최대 턴 수 (role 쌍 기준)


@dataclass
class AgentConfig:
    """에이전트 동작 관련 설정"""
    rag_keywords: List[str] = field(default_factory=lambda: [
        "구음장애", "말장애", "dysarthria"
    ])
    actions: List[str] = field(default_factory=lambda: [
        "send_sms", "call_phone", "add_contact", "web_search", "chat"
    ])


@dataclass
class Config:
    """Agent 서비스 전체 설정"""
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @classmethod
    def from_env(cls) -> "Config":
        """환경변수에서 설정 로드"""
        config = cls()

        if os.getenv("RAG_CHUNK_SIZE"):
            config.rag.chunk_size = int(os.getenv("RAG_CHUNK_SIZE"))
        if os.getenv("RAG_CHUNK_OVERLAP"):
            config.rag.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP"))
        if os.getenv("RAG_DEFAULT_K"):
            config.rag.default_k = int(os.getenv("RAG_DEFAULT_K"))
        if os.getenv("MAX_HISTORY_TURNS"):
            config.rag.max_history_turns = int(os.getenv("MAX_HISTORY_TURNS"))

        return config


# 기본 설정 인스턴스
default_config = Config()
