class AgentException(Exception):
    """Agent 서비스 기본 예외 클래스"""
    pass


class APIKeyNotSetError(AgentException):
    """API 키가 설정되지 않음"""

    def __init__(self, key_name: str = "OPENAI_API_KEY"):
        self.key_name = key_name
        message = f"{key_name} is not set"
        super().__init__(message)


class AgentRoutingError(AgentException):
    """에이전트 라우팅 중 오류"""

    def __init__(self, message: str = "메시지 라우팅 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class RAGException(AgentException):
    """RAG 관련 기본 예외"""
    pass


class CollectionNotFoundError(RAGException):
    """컬렉션을 찾을 수 없음"""

    def __init__(self, collection_name: str = None):
        self.collection_name = collection_name
        message = "No collection available. Upload a PDF first or specify collection."
        if collection_name:
            message = f"Collection not found: {collection_name}"
        super().__init__(message)


class PDFProcessingError(RAGException):
    """PDF 처리 중 오류"""

    def __init__(self, message: str = "PDF 처리 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class DocumentIndexingError(RAGException):
    """문서 인덱싱 중 오류"""

    def __init__(self, message: str = "문서 인덱싱 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class ChatGenerationError(AgentException):
    """채팅 응답 생성 중 오류"""

    def __init__(self, message: str = "응답 생성 중 오류가 발생했습니다", cause: Exception = None):
        self.cause = cause
        if cause:
            message = f"{message}: {str(cause)}"
        super().__init__(message)


class ToolExecutionError(AgentException):
    """도구 실행 중 오류"""

    def __init__(self, tool_name: str, message: str = None, cause: Exception = None):
        self.tool_name = tool_name
        self.cause = cause
        base_message = message or f"도구 실행 중 오류: {tool_name}"
        if cause:
            base_message = f"{base_message}: {str(cause)}"
        super().__init__(base_message)
