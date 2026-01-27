# 경청 AI Agent 서비스 (sw-agent)

**경청** AI Agent 서비스는 FastAPI 기반으로 구동되며, 스마트폰 제어 시나리오와 일상 대화를 하나의 LLM 에이전트로 제공합니다. 대화 맥락 분석, RAG 지식 조회, PDF 업로드 임베딩, WebSocket 스트리밍, Pinecone/Chroma 하이브리드 RAG를 모두 지원하는 경량 백엔드입니다.

## Preview
<img width="1200" alt="api-preview" src="https://github.com/user-attachments/assets/38d82a6f-c280-4f17-a67e-775384586fa2" />

### Members

<table width="50%" align="center">
    <tr>
        <td align="center"><b>Platform</b></td>
        <td align="center"><b>AI Agent</b></td>
        <td align="center"><b>RAG Pipeline</b></td>
        <td align="center"><b>DevOps</b></td>
    </tr>
    <tr>
        <td align="center"><img src="https://github.com/user-attachments/assets/b72c8c11-6cd0-4569-aa9c-9caced8f6892" style="width:220px; object-fit:cover;" /></td>
        <td align="center"><img src="https://github.com/user-attachments/assets/b95eea07-c69a-4bbf-9a8f-eccda41c410e" style="width:220px; object-fit:cover;" /></td>
        <td align="center"><img src="https://github.com/user-attachments/assets/b02c39a0-532e-4f40-8943-9f3f197a8ce5" style="width:220px; object-fit:cover;" /></td>
        <td align="center"><img src="https://github.com/user-attachments/assets/74c2f1a2-0cd1-4ed1-8dd1-1a5b44a7e43b" style="width:220px; object-fit:cover;" /></td>
    </tr>
    <tr>
        <td align="center"><b><a href="https://github.com/Lee-Han-Jun">이한준</a></b></td>
        <td align="center"><b><a href="https://github.com/nyun-nye">윤예진</a></b></td>
        <td align="center"><b><a href="https://github.com/hoya04">신정호</a></b></td>
        <td align="center"><b><a href="https://github.com/fhhdjsjs">최준희</a></b></td>
    </tr>
</table>

## Tech Stack

- **FastAPI 0.115.4**, **Python 3.10**, **Uvicorn**
- **OpenAI API** (Chat/Embeddings), **LangChain + Chroma**
- **Pinecone** RAG 검색(Fallback), **python-dotenv**
- **WebSocket**, **asyncio**, **Pydantic v2**

## Getting Started

### Prerequisites

- Python 3.10+
- OpenAI API Key (필수), OpenAI Base URL (선택)
- Pinecone API Key/Index (Pinecone RAG 사용 시)

### Installation

```bash
git clone https://github.com/hansung-prism-lab/sw-agent.git
cd sw-agent

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment

`.env` 파일을 생성해 필요한 환경 변수를 정의합니다.

```bash
cat > .env <<'ENV'
OPENAI_API_KEY=your-openai-api-key
OPENAI_BASE_URL=https://api.openai.com/v1 # 필요 시 변경
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-large

# 서버 간 통신 보호용 비밀 키 (내부 서비스에서 X-Backend-Secret 헤더로 전달)
API_SECRET_KEY=your-shared-backend-secret

# Pinecone 연동 (선택)
PINECONE_API_KEY=optional-pinecone-api-key
PINECONE_INDEX=optional-index-name
PINECONE_NAMESPACE=optional-namespace
ENV
```

### Run

```bash
uvicorn app.main:app --reload --port 8000
```

또는 Docker 환경을 사용할 수 있습니다.

```bash
docker compose up --build -d
```

## Project Structure

```text
sw-agent/
├── app/
│   ├── main.py              # FastAPI 엔트리, RAG/Chat/WebSocket 엔드포인트
│   ├── agent.py             # OpenAI 기반 액션 플래너 및 대화 엔진
│   ├── tools/
│   │   ├── rag.py           # Pinecone RAG 질의 유틸
│   │   └── smartphone.py    # 스마트폰 도구 시뮬레이터 (전화/문자/연락처)
│   ├── documents/           # 업로드된 원본 텍스트/변환본 저장
│   └── chroma_collections/  # LangChain-Chroma 벡터 스토어 영속화
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
└── LICENSE
```

## Key Features

1. **LLM Action Planner**: [app/agent.py](app/agent.py)에서 send_sms, call_phone, add_contact, web_search, chat 액션을 JSON 스펙으로 산출하며, 파라미터 누락 시 보정과 구음장애 관련 질의만 RAG 사용으로 분기합니다.
2. **Session-aware Chat API**: [app/main.py](app/main.py)에서 HTTP/WebSocket 모두 세션 단위 대화 메모리를 관리하고, 요약 요청을 감지해 LLM 요약을 제공합니다.
3. **RAG Upload & Ask**: `/rag/upload_pdf`로 PDF를 업로드해 텍스트로 전처리한 뒤 LangChain Text Splitter와 Chroma에 임베딩을 적재하고, `/rag/ask`에서 k-NN 검색 후 ChatOpenAI로 응답을 생성합니다.
4. **Internal Secret Gate**: `/chat`, `/rag/ask`, `/rag/upload_pdf` 요청에 `X-Backend-Secret` 헤더를 검사하여 외부 노출을 차단합니다.
5. **Hybrid Retrieval**: 기본은 로컬 Chroma를 사용하지만 [app/tools/rag.py](app/tools/rag.py)로 Pinecone 인덱스를 직접 조회할 수 있어 기존 인프라와 연동 가능합니다.
6. **Smartphone Tooling**: [app/tools/smartphone.py](app/tools/smartphone.py)가 로컬 JSON을 활용해 연락처 추가, 전화, 문자 전송 동작을 시뮬레이션합니다.

## Endpoints

| Method | Path | 설명 |
| ------ | ---- | ---- |
| GET | `/` | Health check (ok, service 이름 반환) |
| POST | `/chat` | 대화 메시지를 전달하고 행동 계획/응답+세션 ID를 반환 |
| WS | `/ws` | 실시간 WebSocket 대화, 세션 메모리 공유 |
| POST | `/rag/upload_pdf` | PDF 업로드 → 텍스트 전처리 → Chroma 임베딩 적재 |
| POST | `/rag/ask` | Upsert된 컬렉션을 대상으로 RAG 답변 생성 |

모든 보호 경로는 `X-Backend-Secret: ${API_SECRET_KEY}` 헤더를 요구합니다.

## Build

```bash
# 코드 정적 검사 (선택)
pip install ruff mypy
ruff check app
mypy app

# 배포용 이미지 빌드
docker build -t sw-agent:latest .
```

## Technical Highlights

- **LLM JSON 모드 후처리**: OpenAI `response_format`을 사용하되, 파싱 실패 대비 후처리를 수행하고 날씨 질의는 정규식 기반 보정.
- **비동기 RAG 파이프라인**: PDF 전처리, 텍스트 분할, 임베딩 적재를 `asyncio.to_thread`로 오프로드해 이벤트 루프 차단을 최소화.
- **요약 감지**: 사용자 메시지의 한국어 요약 키워드 감지 후 마지막 assistant 응답을 요약하거나 신규 답변 생성.
- **영속 스토리지**: [app/documents](app/documents), [app/chroma_collections](app/chroma_collections) 디렉터리를 Docker 볼륨으로 마운트해 컨테이너 재시작 후에도 유지.

## Performance

- 전체 응답 시간은 OpenAI 및 Pinecone API 지연에 좌우되며, PDF 전처리는 문서 길이에 따라 수초가 소요될 수 있습니다.
- 서버는 메모리 기반 세션 히스토리를 최대 50턴까지 유지하므로, 장기 세션은 외부 스토리지 연동이 필요할 수 있습니다.

## License

이 프로젝트는 한성대학교 산학공동연구 프로젝트로 진행되었습니다.
