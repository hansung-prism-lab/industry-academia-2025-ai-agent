import json
from pathlib import Path

DATA_DIR = Path.cwd() / "data"
CONTACTS_PATH = DATA_DIR / "contacts.json"


def _ensure_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CONTACTS_PATH.exists():
        CONTACTS_PATH.write_text(json.dumps([], ensure_ascii=False, indent=2))


def _read_contacts():
    _ensure_data()
    try:
        return json.loads(CONTACTS_PATH.read_text())
    except Exception:
        return []


def _write_contacts(lst):
    _ensure_data()
    CONTACTS_PATH.write_text(json.dumps(lst, ensure_ascii=False, indent=2))


def add_contact(payload: dict):
    target = payload.get("target")
    if not isinstance(target, str) or not target.strip():
        return {"ok": False, "error": "target (string) is required"}
    contacts = _read_contacts()
    if target not in contacts:
        contacts.append(target)
    _write_contacts(contacts)
    print(f"[smartphone] add_contact → {target}")
    return {"ok": True, "result": f"Added contact: {target}"}


def call_phone(payload: dict):
    target = payload.get("target")
    if not isinstance(target, str) or not target.strip():
        return {"ok": False, "error": "target (string) is required"}
    print(f"[smartphone] call_phone → {target}")
    return {"ok": True, "result": f"Calling {target}..."}


def send_sms(payload: dict):
    target = payload.get("target")
    message = payload.get("message")
    if not isinstance(target, str) or not target.strip():
        return {"ok": False, "error": "target (string) is required"}
    if not isinstance(message, str) or not message.strip():
        return {"ok": False, "error": "message (string) is required"}
    print(f"[smartphone] send_sms → {target}: {message}")
    return {"ok": True, "result": f"Sent SMS to {target}: {message}"}
