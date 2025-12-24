import os
import json
import logging
from typing import List, Dict, Any, Optional

from openai import OpenAI

from src.config import Config, default_config
from src.exceptions import APIKeyNotSetError
from src.utils import (
    infer_weather_query,
    sanitize_sms_message
)

logger = logging.getLogger(__name__)


class AgentService:
    """에이전트 라우팅 및 대화 처리 서비스"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or default_config
        self._client: Optional[OpenAI] = None
        logger.info("AgentService 초기화 완료")

    def _get_client(self) -> OpenAI:
        """OpenAI 클라이언트 반환 (지연 초기화)"""
        if self._client is None:
            api_key = self.config.openai.api_key
            if not api_key:
                raise APIKeyNotSetError("OPENAI_API_KEY")
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.openai.base_url
            )
        return self._client

    def _load_system_prompt(self) -> str:
        """시스템 프롬프트 로드"""
        return (
            "당신은 스마트폰 제어와 일상 대화를 담당하는 한국어 에이전트입니다.\n"
            "규칙: 스마트폰 제어(call_phone, add_contact, send_sms) 시 필요한 파라미터가 부족하면 질문으로 보완.\n"
            "문자(send_sms)는 target과 message가 필수. 전화/연락처는 target만.\n"
            "일상 대화는 필요시 RAG를 사용 가능(서버 엔드포인트로 처리됨).\n"
            "응답은 간결하고 자연스러운 한국어로.\n"
        )

    def _load_routing_system_prompt(self) -> str:
        """라우팅용 시스템 프롬프트 로드"""
        return (
            "다음 사용자 메시지에 대해 '행동 계획'을 JSON으로 만드세요.\n"
            "행동은 다음 중 하나입니다: send_sms, call_phone, add_contact, web_search, chat.\n"
            "규칙:\n"
            "- send_sms는 params에 target(수신자)과 message(보낼 실제 텍스트) 둘 다 필요.\n"
            "- call_phone와 add_contact는 params에 target만 필요.\n"
            "- web_search는 사용자가 '검색해줘/인터넷 검색/구글에서 찾아줘/검색어: ...' 등 검색 의도를 가질 때 선택하고, params.query에 실제 검색어를 넣으세요.\n"
            "  또한 '오늘 날씨 알려줘', '서울 날씨', '내일 비와?' 등 '날씨' 관련 질문은 검색 의도로 간주하여 web_search를 선택하고,\n"
            "  장소/날짜가 명시되면 해당 내용을 포함한 간결한 검색어(예: '서울 오늘 날씨', '내일 날씨')를 params.query로 설정하세요.\n"
            "  * 검색어가 불명확하면 need_clarification=true, missing=['query']로 표시.\n"
            "- message에는 지시어(예: '문자 보내줘', '메시지 보내', '전해줘')를 포함하지 말고, 실제 전송할 문장만 넣으세요.\n"
            "- 표현이 '…라고/…냐고 문자 보내줘'인 경우, 따옴표 안(또는 그에 해당하는 부분)만 message로 추출하세요.\n"
            "- 누락 파라미터가 있으면 need_clarification=true, missing에 누락 키를 기입.\n"
            "- use_rag 규칙: '구음장애(말장애, dysarthria 등) 관련 지식 질문'일 때만 true, 그 외에는 항상 false.\n"
            "- 일상 대화이며 도구 필요 없으면 action='chat'.\n"
            "- reply에는 사용자에게 보여줄 간결한 한국어 메시지를 작성.\n"
            "출력은 반드시 JSON 하나의 블록만. 설명 금지. 키: ok, action, params, reply, need_clarification, missing, use_rag.\n"
            "\n"
            "예시 1) (문자)\n"
            "입력: '한준이한테 뭐하냐고 문자 보내줘'\n"
            "출력: {\"ok\":true,\"action\":\"send_sms\",\"params\":{\"target\":\"한준이\",\"message\":\"뭐해?\"},\"reply\":\"한준이에게 문자를 보낼게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
            "\n"
            "예시 2) (문자 따옴표 추출)\n"
            "입력: '석우한테 \"내일 7시에 보자\" 라고 문자 보내줘'\n"
            "출력: {\"ok\":true,\"action\":\"send_sms\",\"params\":{\"target\":\"석우\",\"message\":\"내일 7시에 보자\"},\"reply\":\"석우에게 문자를 보낼게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
            "\n"
            "예시 3) (전화)\n"
            "입력: '아빠한테 전화해'\n"
            "출력: {\"ok\":true,\"action\":\"call_phone\",\"params\":{\"target\":\"아빠\"},\"reply\":\"아빠에게 전화를 걸게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
            "\n"
            "예시 4) (웹 검색)\n"
            "입력: '아이폰 16 출시일 인터넷에서 검색해줘'\n"
            "출력: {\"ok\":true,\"action\":\"web_search\",\"params\":{\"query\":\"아이폰 16 출시일\"},\"reply\":\"해당 검색어로 찾아볼게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
            "\n"
            "예시 4-1) (날씨 → 웹 검색)\n"
            "입력: '오늘 날씨 알려줘'\n"
            "출력: {\"ok\":true,\"action\":\"web_search\",\"params\":{\"query\":\"오늘 날씨\"},\"reply\":\"오늘 날씨를 찾아볼게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
            "\n"
            "예시 5) (RAG true 조건 - 구음장애)\n"
            "입력: '구음장애 치료 최신 가이드 알려줘'\n"
            "출력: {\"ok\":true,\"action\":\"chat\",\"params\":{},\"reply\":\"관련 정보를 찾아 요약해 드릴게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":true}\n"
            "\n"
            "예시 6) (RAG는 false - 구음장애 아님)\n"
            "입력: '요즘 날씨 어때?'\n"
            "출력: {\"ok\":true,\"action\":\"web_search\",\"params\":{\"query\":\"오늘 날씨\"},\"reply\":\"오늘 날씨를 찾아볼게요.\",\"need_clarification\":false,\"missing\":null,\"use_rag\":false}\n"
        )

    async def run_agent(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """에이전트 실행"""
        client = self._get_client()
        model = self.config.openai.chat_model

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": self._load_system_prompt()}] + messages,
            temperature=self.config.openai.temperature,
        )
        msg = resp.choices[0].message
        return {"type": "text", "content": msg.content or ""}

    async def route_message(self, message: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """메시지 라우팅 - 도구 실행 없이 행동 계획만 반환

        Output schema:
          {
            ok: true,
            action: 'send_sms' | 'call_phone' | 'add_contact' | 'web_search' | 'chat',
            params: {
              target?: str,   # for call_phone/add_contact/send_sms
              message?: str,  # for send_sms
              query?: str     # for web_search (인터넷 검색어)
            },
            reply: str,
            need_clarification: bool,
            missing: string[] | null,
            use_rag: bool
          }
        """
        client = self._get_client()
        model = self.config.openai.chat_model

        system = self._load_routing_system_prompt()
        msgs = [{"role": "system", "content": system}] + history + [{"role": "user", "content": message}]

        resp = client.chat.completions.create(
            model=model,
            messages=msgs,
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        content = resp.choices[0].message.content or "{}"

        # JSON 파싱
        try:
            data = json.loads(content)
        except Exception:
            data = {
                "ok": False,
                "action": "chat",
                "params": {},
                "reply": content,
                "need_clarification": False,
                "missing": None,
                "use_rag": False
            }

        # 기본값 보정
        data.setdefault("ok", True)
        data.setdefault("action", "chat")
        data.setdefault("params", {})
        data.setdefault("reply", "")
        data.setdefault("need_clarification", False)
        data.setdefault("missing", None)
        data.setdefault("use_rag", False)

        # 날씨 질의 감지 → 웹 검색으로 보정
        weather_query = infer_weather_query(message)
        if weather_query:
            data["action"] = "web_search"
            params = data.get("params") if isinstance(data.get("params"), dict) else {}
            params["query"] = weather_query
            data["params"] = params
            data["need_clarification"] = False
            data["missing"] = None

        # 문자 내용 정제 (지시어 제거)
        if data.get("action") == "send_sms":
            params = data.get("params", {})
            if isinstance(params, dict) and "message" in params:
                params["message"] = sanitize_sms_message(params["message"]) or params["message"]
                data["params"] = params

        # web_search에 query 누락 시 보정
        if data.get("action") == "web_search":
            params = data.get("params", {})
            if not isinstance(params, dict) or not params.get("query"):
                data["need_clarification"] = True
                data["missing"] = ["query"]

        # RAG 사용 플래그: 구음장애 관련 메시지일 때만 true
        msg_lower = str(message).lower()
        rag_keywords = self.config.agent.rag_keywords
        is_dysarthria = any(kw.lower() in msg_lower for kw in rag_keywords)
        data["use_rag"] = bool(is_dysarthria)

        return data
