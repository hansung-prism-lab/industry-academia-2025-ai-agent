"""
Agent - Legacy Compatibility Module
기존 코드와의 호환성을 위한 래퍼 모듈

Note: 새로운 코드에서는 services.AgentService를 직접 사용하세요.
"""

from typing import List, Dict, Any
from services import AgentService

# 싱글톤 서비스 인스턴스
_agent_service = AgentService()


async def run_agent(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """에이전트 실행 (레거시 호환)"""
    return await _agent_service.run_agent(messages)


async def route_message(message: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """메시지 라우팅 (레거시 호환)

    Output schema:
      {
        ok: true,
        action: 'send_sms' | 'call_phone' | 'add_contact' | 'web_search' | 'chat',
        params: {
          target?: str,
          message?: str,
          query?: str
        },
        reply: str,
        need_clarification: bool,
        missing: string[] | null,
        use_rag: bool
      }
    """
    return await _agent_service.route_message(message, history)
