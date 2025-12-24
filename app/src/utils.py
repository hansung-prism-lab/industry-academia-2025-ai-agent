import asyncio
import json
import logging
import re
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def _safe_serialize(value: Any, max_len: int = 2000) -> str:
    """값을 안전하게 JSON 문자열로 직렬화"""
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        try:
            text = str(value)
        except Exception:
            text = f"<unserializable type={type(value).__name__}>"
    if len(text) > max_len:
        return text[:max_len] + "... (truncated)"
    return text


def log_return(name: str | None = None, truncate: int = 2000) -> Callable:
    """함수 반환값을 로깅하는 데코레이터"""

    def decorator(func: Callable):
        tag = name or getattr(func, "__qualname__", "<callable>")
        func_logger = logging.getLogger(getattr(func, "__module__", __name__))

        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                result = await func(*args, **kwargs)
                try:
                    func_logger.info("return [%s]: %s", tag, _safe_serialize(result, truncate))
                except Exception:
                    func_logger.exception("failed to log return for %s", tag)
                return result

            return async_wrapper
        else:
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                result = func(*args, **kwargs)
                try:
                    func_logger.info("return [%s]: %s", tag, _safe_serialize(result, truncate))
                except Exception:
                    func_logger.exception("failed to log return for %s", tag)
                return result

            return sync_wrapper

    return decorator


def is_summary_request(message: str) -> bool:
    """메시지가 요약 요청인지 확인"""
    if not isinstance(message, str):
        return False
    m = message.strip()
    keywords = [
        "요약", "다시 요약", "간단", "짧게", "핵심만", "한 줄", "한줄",
        "짧은 요약", "요점", "줄여", "요약해", "요약해줘",
    ]
    return any(kw in m for kw in keywords)


def get_last_assistant_reply(history: List[Dict[str, str]]) -> Optional[str]:
    """히스토리에서 마지막 어시스턴트 응답 추출"""
    if not isinstance(history, list):
        return None
    for item in reversed(history):
        if isinstance(item, dict) and item.get("role") == "assistant":
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return None


def infer_weather_query(text: str) -> Optional[str]:
    """날씨 관련 질의에서 검색어 추출"""
    if not isinstance(text, str):
        return None
    if "날씨" not in text:
        return None
    t = text.strip()
    has_today = "오늘" in t
    has_tomorrow = "내일" in t
    date_word = "오늘" if has_today else ("내일" if has_tomorrow else "")
    # 위치 추정: '<위치> 날씨' 형태의 단일 토큰 캡처
    m = re.search(r"([가-힣A-Za-z0-9]+)\s*날씨", t)
    location = None
    if m:
        cand = m.group(1)
        if cand not in ("오늘", "내일", "이번주", "주말"):
            location = cand
    parts = [p for p in [location, date_word, "날씨"] if p]
    q = " ".join(parts).strip()
    if not q:
        q = "오늘 날씨"
    return q


def sanitize_sms_message(text: str) -> str:
    """SMS 메시지에서 지시어 제거"""
    if not isinstance(text, str):
        return text
    t = text.strip()
    directives = [
        "문자 보내줘", "문자보내줘", "문자 보내", "문자보내",
        "메시지 보내줘", "메시지 보내",
        "전해줘", "보내줘", "보내",
    ]
    for d in directives:
        if t.endswith(d):
            t = t[: -len(d)].strip()
    for tail in ["문자", "메시지"]:
        if t.endswith(tail):
            t = t[: -len(tail)].strip()
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        t = t[1:-1].strip()
    return t


def update_history(
    history: List[Dict[str, str]],
    user_message: str,
    assistant_reply: str,
    max_turns: int = 50
) -> List[Dict[str, str]]:
    """대화 히스토리 업데이트 (최대 턴 수 제한)"""
    updated = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": str(assistant_reply)},
    ]
    max_items = max_turns * 2  # role 쌍 기준
    if len(updated) > max_items:
        updated = updated[-max_items:]
    return updated
