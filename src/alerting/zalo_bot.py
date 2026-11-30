"""
src/alerting/zalo_bot.py
========================
Zalo Bot Platform Alert Dispatcher.
Token: configured via ZALO_BOT_TOKEN in .env
API Base: https://bot-api.zaloplatforms.com/bot<TOKEN>/
Features:
- Formatted Vietnamese safety alert notifications.
- Official Zalo Bot Platform long-polling getUpdates (handles single-dict & list payloads + webhook conflict recovery).
- Snapshot dispatch with automatic fallback to sendMessage text alert if sendPhoto fails on local snapshots.
- Webhook JSON payload dispatch for industrial integrations.
- Explicit failure reporting for Test Ping when ZALO_CHAT_ID is empty.
"""

from __future__ import annotations
import threading
import requests
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from src.config import config, update_env_file

_IGNORED_ID_KEYS = {
    "message_id",
    "msg_id",
    "bot_id",
    "app_id",
    "event_id",
    "oa_id",
    "update_id",
}


def _summarize_result_keys(result: Any, prefix: str = "", depth: int = 0) -> List[str]:
    """Returns a compact, secret-free list of key paths present in Zalo getUpdates result."""
    if depth > 3 or result is None:
        return []
    keys: List[str] = []
    if isinstance(result, dict):
        for k, v in list(result.items())[:16]:
            path = f"{prefix}.{k}" if prefix else str(k)
            keys.append(path)
            if isinstance(v, (dict, list)) and depth < 3:
                keys.extend(_summarize_result_keys(v, path, depth + 1))
    elif isinstance(result, list) and result:
        keys.extend(_summarize_result_keys(result[-1], f"{prefix}[]", depth + 1))
    return keys[:32]


def _extract_id_recursive(obj: Any, depth: int = 0) -> Optional[str]:
    """Bounded recursive fallback extractor for non-standard Zalo update schemas."""
    if depth > 5 or obj is None:
        return None
    if isinstance(obj, list):
        for item in reversed(obj):
            found = _extract_id_recursive(item, depth + 1)
            if found:
                return found
        return None
    if not isinstance(obj, dict):
        return None

    for container_key in ("chat", "from", "sender", "recipient", "user"):
        sub = obj.get(container_key)
        if isinstance(sub, dict):
            val = sub.get("id") or sub.get("chat_id") or sub.get("user_id")
            if val is not None and str(val).strip():
                return str(val).strip()

    for direct_key in ("chat_id", "user_id", "sender_id", "group_id"):
        val = obj.get(direct_key)
        if val is not None and str(val).strip():
            return str(val).strip()

    for k, v in obj.items():
        if str(k).lower() in _IGNORED_ID_KEYS:
            continue
        if isinstance(v, (dict, list)):
            found = _extract_id_recursive(v, depth + 1)
            if found:
                return found
    return None


def _extract_chat_id_from_result(result: Any) -> Optional[str]:
    """
    Extracts chat_id from Zalo Bot Platform getUpdates response.
    Zalo returns `result` as a single dict (`{"event_name": ..., "message": {"chat": {"id": ...}}}`),
    while Telegram-compatible mocks/bridges may return a list of update dicts or nested sender/user fields.
    """
    candidates = []
    if isinstance(result, dict):
        candidates = [result]
    elif isinstance(result, list):
        candidates = [item for item in reversed(result) if isinstance(item, dict)]

    for update in candidates:
        msg = (
            update.get("message")
            or update.get("channel_post")
            or update.get("my_chat_member")
            or update.get("data")
            or update
        )
        if not isinstance(msg, dict):
            continue
        chat = msg.get("chat") if isinstance(msg.get("chat"), dict) else {}
        sender = (
            msg.get("from")
            if isinstance(msg.get("from"), dict)
            else (msg.get("sender") if isinstance(msg.get("sender"), dict) else {})
        )
        raw_id = (
            chat.get("id")
            or sender.get("id")
            or msg.get("chat_id")
            or msg.get("user_id")
            or msg.get("group_id")
        )
        if raw_id is not None and str(raw_id).strip():
            return str(raw_id).strip()
    return _extract_id_recursive(result)


class ZaloAlertBot:
    """Dispatches alerts via Zalo Bot Platform Open APIs."""

    def __init__(
        self,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        webhook_url: Optional[str] = None,
    ):
        self.token = token if token is not None else config.zalo_bot_token
        self.chat_id = chat_id if chat_id is not None else config.zalo_chat_id
        self.webhook_url = webhook_url if webhook_url is not None else config.zalo_webhook_url
        self.api_base = f"https://bot-api.zaloplatforms.com/bot{self.token}"
        self.last_discover_message: str = ""
        self.last_discover_diagnostics: Dict[str, Any] = {}
        self._poll_lock = threading.Lock()
        self._interactive_discover_event = threading.Event()
        self._cached_bot_name: Optional[str] = None

    def _effective_api_base(self) -> Tuple[str, str]:
        tok = (self.token or config.zalo_bot_token or "").strip()
        if tok != self.token and not self.token:
            self.token = tok
        base = f"https://bot-api.zaloplatforms.com/bot{tok}"
        self.api_base = base
        return tok, base

    def test_connection(self) -> Tuple[bool, Dict[str, Any]]:
        """Verify Zalo bot token validity using getMe."""
        tok, base = self._effective_api_base()
        if not tok:
            return False, {"error": "ZALO_BOT_TOKEN is not configured in .env", "code": 400}
        url = f"{base}/getMe"
        try:
            r = requests.post(url, timeout=5.0)
            data = r.json()
            if r.status_code == 200 and data.get("ok"):
                return True, data.get("result", {})
            return False, {
                "error": data.get("description", "Not found"),
                "code": data.get("error_code", r.status_code),
            }
        except Exception as e:
            return False, {"error": str(e)}

    def delete_webhook(self) -> Tuple[bool, str]:
        """Clears any active webhook so long-polling getUpdates can work on localhost."""
        tok, base = self._effective_api_base()
        if not tok:
            return False, "ZALO_BOT_TOKEN is not configured"
        try:
            r = requests.post(f"{base}/deleteWebhook", timeout=5.0)
            data = r.json() if r.content else {}
            if r.status_code == 200 and data.get("ok"):
                return True, "Webhook deleted"
            return False, str(data.get("description") or f"HTTP {r.status_code}")
        except Exception as e:
            return False, str(e)

    def _resolve_bot_name(self) -> str:
        """Caches the bot display name from getMe without ever exposing tokens."""
        if self._cached_bot_name:
            return self._cached_bot_name
        ok, info = self.test_connection()
        if ok and isinstance(info, dict):
            name = str(info.get("display_name") or info.get("account_name") or "").strip()
            if name:
                self._cached_bot_name = name
                return name
        return ""

    def discover_latest_chat_id_detailed(
        self,
        poll_timeout: int = 2,
        interactive: bool = False,
    ) -> Tuple[Optional[str], str]:
        """
        Auto-discovers the latest chat_id via POST /getUpdates with an explicit
        long-poll timeout (1..25s). Uses a mutex lock so interactive UI live-listen
        never collides with the background AlertManager discovery thread, and
        automatically clears conflicting webhooks.
        """
        tok, base = self._effective_api_base()
        if not tok:
            msg = "ZALO_BOT_TOKEN is not configured in .env."
            self.last_discover_message = msg
            self.last_discover_diagnostics = {
                "bot_name": "",
                "poll_timeout_sec": 0,
                "http_status": 0,
                "ok": False,
                "error_code": 400,
                "description": msg,
                "result_keys": [],
            }
            return None, msg

        url = f"{base}/getUpdates"
        poll_sec = max(1, min(25, int(poll_timeout)))
        http_timeout = float(poll_sec) + 5.0
        had_chat_id_before = bool((self.chat_id or config.zalo_chat_id or "").strip())

        if interactive:
            self._interactive_discover_event.set()
            acquired = self._poll_lock.acquire(timeout=4.0)
        else:
            if self._interactive_discover_event.is_set():
                existing = (self.chat_id or config.zalo_chat_id or "").strip()
                return (existing or None), (
                    f"Discovered & saved Zalo Chat ID: {existing}"
                    if existing
                    else "Interactive Zalo discovery in progress."
                )
            acquired = self._poll_lock.acquire(blocking=False)

        if not acquired:
            if interactive:
                self._interactive_discover_event.clear()
            msg = "Another Zalo discovery poll is currently in progress. Please wait a second and retry."
            self.last_discover_message = msg
            return None, msg

        def _query_updates() -> Tuple[int, Dict[str, Any]]:
            r = requests.post(url, json={"timeout": str(poll_sec)}, timeout=http_timeout)
            try:
                body = r.json()
            except Exception:
                body = {"ok": False, "description": r.text[:200]}
            return r.status_code, body if isinstance(body, dict) else {}

        try:
            # If the background poller just bound chat_id right before we acquired the lock, return it immediately.
            if interactive and not had_chat_id_before:
                just_bound = (self.chat_id or config.zalo_chat_id or "").strip()
                if just_bound:
                    msg = f"Discovered & saved Zalo Chat ID: {just_bound}"
                    self.last_discover_message = msg
                    self.last_discover_diagnostics = {
                        "bot_name": self._cached_bot_name or "",
                        "poll_timeout_sec": poll_sec,
                        "http_status": 200,
                        "ok": True,
                        "error_code": 0,
                        "description": "Captured by background discovery handoff",
                        "result_keys": [],
                    }
                    return just_bound, msg

            status_code, data = _query_updates()
            desc = str(data.get("description") or "")
            err_code = data.get("error_code", status_code)

            # Retry once after clearing webhook if Zalo reports a webhook conflict
            if (not data.get("ok")) and (
                "webhook" in desc.lower() or err_code == 409
            ):
                self.delete_webhook()
                status_code, data = _query_updates()
                desc = str(data.get("description") or "")
                err_code = data.get("error_code", status_code)

            result_obj = data.get("result")
            result_keys = _summarize_result_keys(result_obj)

            if status_code == 200 and data.get("ok") and result_obj:
                c_id = _extract_chat_id_from_result(result_obj)
                if c_id:
                    self.chat_id = c_id
                    config.zalo_chat_id = c_id
                    update_env_file({"ZALO_CHAT_ID": c_id})
                    msg = f"Discovered & saved Zalo Chat ID: {c_id}"
                    self.last_discover_message = msg
                    self.last_discover_diagnostics = {
                        "bot_name": self._cached_bot_name or "",
                        "poll_timeout_sec": poll_sec,
                        "http_status": status_code,
                        "ok": True,
                        "error_code": 0,
                        "description": "OK",
                        "result_keys": result_keys,
                    }
                    print(f"[ZALO] {msg}")
                    return c_id, msg

                bot_name = self._resolve_bot_name() if interactive else (self._cached_bot_name or "")
                self.last_discover_diagnostics = {
                    "bot_name": bot_name,
                    "poll_timeout_sec": poll_sec,
                    "http_status": status_code,
                    "ok": True,
                    "error_code": 0,
                    "description": "Event received without recognizable chat/sender ID",
                    "result_keys": result_keys,
                }
                msg = (
                    f"Zalo returned an event without a chat_id (keys: {', '.join(result_keys[:8])}). "
                    "Send 'hi' to Bot safety helmet CCTV in a direct chat and click Discover again."
                )
                self.last_discover_message = msg
                return None, msg

            bot_name = self._resolve_bot_name() if interactive else (self._cached_bot_name or "")
            self.last_discover_diagnostics = {
                "bot_name": bot_name,
                "poll_timeout_sec": poll_sec,
                "http_status": status_code,
                "ok": bool(data.get("ok")),
                "error_code": err_code,
                "description": desc,
                "result_keys": result_keys,
            }

            if err_code == 408 or "timeout" in desc.lower() or (data.get("ok") and not result_obj):
                msg = (
                    f"No message arrived during the {poll_sec}s listen window. "
                    "Click Discover FIRST, then Send 'hi' to Bot safety helmet CCTV on Zalo while listening."
                )
                self.last_discover_message = msg
                return None, msg

            msg = f"Zalo getUpdates error ({err_code}): {desc or 'Unknown error'}"
            self.last_discover_message = msg
            return None, msg
        except requests.Timeout:
            bot_name = self._resolve_bot_name() if interactive else (self._cached_bot_name or "")
            self.last_discover_diagnostics = {
                "bot_name": bot_name,
                "poll_timeout_sec": poll_sec,
                "http_status": 408,
                "ok": False,
                "error_code": 408,
                "description": "HTTP client read timeout",
                "result_keys": [],
            }
            msg = (
                f"No message arrived during the {poll_sec}s listen window. "
                "Click Discover FIRST, then Send 'hi' to Bot safety helmet CCTV on Zalo while listening."
            )
            self.last_discover_message = msg
            return None, msg
        except Exception as e:
            self.last_discover_diagnostics = {
                "bot_name": self._cached_bot_name or "",
                "poll_timeout_sec": poll_sec,
                "http_status": 0,
                "ok": False,
                "error_code": -1,
                "description": str(e),
                "result_keys": [],
            }
            msg = f"Zalo discovery network error: {str(e)}"
            self.last_discover_message = msg
            return None, msg
        finally:
            self._poll_lock.release()
            if interactive:
                self._interactive_discover_event.clear()

    def discover_latest_chat_id(self, poll_timeout: int = 1) -> Optional[str]:
        """Backward-compatible wrapper returning the discovered chat_id or None."""
        if self._interactive_discover_event.is_set():
            existing = (self.chat_id or config.zalo_chat_id or "").strip()
            return existing or None
        c_id, _ = self.discover_latest_chat_id_detailed(poll_timeout=poll_timeout, interactive=False)
        return c_id

    def send_message(
        self,
        text: str,
        chat_id: Optional[str] = None,
        allow_local_fallback: bool = True,
    ) -> Tuple[bool, str]:
        """Sends a text alert via Zalo Bot Platform API or Webhook."""
        target_chat = (chat_id or self.chat_id or config.zalo_chat_id or "").strip()
        webhook = (self.webhook_url or config.zalo_webhook_url or "").strip()
        if not target_chat and not webhook:
            target_chat = self.discover_latest_chat_id(poll_timeout=1) or ""

        # 1. If webhook URL is set, dispatch directly to webhook
        if webhook:
            try:
                payload = {"text": text, "chat_id": target_chat, "sender": "Rep-YOLO11s CCTV Safety"}
                resp = requests.post(webhook, json=payload, timeout=5.0)
                if resp.status_code in (200, 201, 204):
                    return True, "Zalo Webhook dispatched successfully"
                if not target_chat:
                    return False, f"Zalo Webhook HTTP {resp.status_code}: {resp.text[:160]}"
            except Exception as e:
                print(f"[ZALO] Webhook dispatch error: {e}")
                if not target_chat:
                    return False, f"Zalo Webhook error: {str(e)}"

        # 2. Use official Zalo Bot Platform sendMessage API
        if not target_chat:
            if not allow_local_fallback:
                return (
                    False,
                    "Zalo Chat ID is empty. Send 'hi' to Bot safety helmet CCTV on Zalo, "
                    "click Discover, then Apply & Persist.",
                )
            return True, "Zalo Chat ID not configured. Message stored in local audit trail & UI stream."

        tok, base = self._effective_api_base()
        if not tok:
            return False, "ZALO_BOT_TOKEN is not configured in .env."

        url = f"{base}/sendMessage"
        payload = {"chat_id": target_chat, "text": text}
        try:
            r = requests.post(url, json=payload, timeout=8.0)
            data = r.json() if r.content else {}
            if r.status_code == 200 and data.get("ok"):
                return True, "Zalo message sent successfully"
            err_code = data.get("error_code", r.status_code)
            desc = data.get("description", r.text[:160])
            return False, f"Zalo error {err_code}: {desc}"
        except Exception as e:
            return False, f"Zalo network exception: {str(e)}"

    def send_photo(
        self,
        photo_path: str | Path,
        caption: str,
        chat_id: Optional[str] = None,
        allow_local_fallback: bool = True,
    ) -> Tuple[bool, str]:
        """Uploads a photo snapshot along with caption to Zalo (public URL JSON or multipart)."""
        target_chat = (chat_id or self.chat_id or config.zalo_chat_id or "").strip()
        webhook = (self.webhook_url or config.zalo_webhook_url or "").strip()
        if not target_chat and not webhook:
            target_chat = self.discover_latest_chat_id(poll_timeout=1) or ""

        photo_str = str(photo_path)
        is_public_url = photo_str.startswith(("https://", "http://")) and not any(
            h in photo_str.lower() for h in ("localhost", "127.0.0.1", "0.0.0.0")
        )
        file_path = Path(photo_str) if not is_public_url else None
        if file_path is not None and not file_path.exists():
            return False, f"Snapshot file not found: {photo_path}"

        # 1. If webhook URL is set, dispatch snapshot info
        if webhook:
            try:
                payload = {
                    "text": caption,
                    "photo_name": file_path.name if file_path else photo_str,
                    "chat_id": target_chat,
                }
                resp = requests.post(webhook, json=payload, timeout=5.0)
                if resp.status_code in (200, 201, 204):
                    return True, "Zalo Webhook snapshot dispatched successfully"
            except Exception as e:
                print(f"[ZALO] Webhook snapshot error: {e}")

        if not target_chat:
            if not allow_local_fallback:
                return False, "Zalo Chat ID is empty. Discover or enter ZALO_CHAT_ID first."
            return True, "Zalo Chat ID not configured. Snapshot stored in local storage & UI stream."

        tok, base = self._effective_api_base()
        if not tok:
            return False, "ZALO_BOT_TOKEN is not configured in .env."

        url = f"{base}/sendPhoto"
        try:
            if is_public_url:
                r = requests.post(
                    url,
                    json={"chat_id": target_chat, "photo": photo_str, "caption": caption},
                    timeout=12.0,
                )
            else:
                assert file_path is not None
                with open(file_path, "rb") as f:
                    files = {"photo": (file_path.name, f, "image/jpeg")}
                    data = {"chat_id": target_chat, "caption": caption}
                    r = requests.post(url, data=data, files=files, timeout=12.0)
            res = r.json() if r.content else {}
            if r.status_code == 200 and res.get("ok"):
                return True, "Zalo photo sent successfully"
            err_code = res.get("error_code", r.status_code)
            desc = res.get("description", r.text[:160])
            return False, f"Zalo sendPhoto error {err_code}: {desc}"
        except Exception as e:
            return False, f"Zalo network exception: {str(e)}"

    def dispatch_alert(self, alert_event: Dict[str, Any]) -> Tuple[bool, str]:
        """Formats and dispatches Vietnamese safety violation alert with text fallback."""
        v_list = [v.replace("_", " ") for v in alert_event.get("violations", [])]
        v_str = ", ".join(v_list)

        helmet_desc = (
            f"CO ({alert_event.get('helmet_color', 'khong ro')})"
            if alert_event.get("has_helmet")
            else "KHONG DOI MU (VI PHAM)"
        )
        role_info = alert_event.get("historical_role_title") or alert_event.get("role_title") or "Chua xep loai"
        hist_col = alert_event.get("historical_helmet_color")
        role_line = f"{role_info} (Mau mu truoc do: {hist_col})" if hist_col else role_info
        label_suffix = f" [{alert_event['custom_label']}]" if alert_event.get("custom_label") else ""

        message = (
            f"[AEGIS-VMS ALERT - CANH BAO AN TOAN MU BAO HO]\n"
            f"Camera: {alert_event.get('camera_id')}\n"
            f"Thoi gian: {alert_event.get('timestamp')}\n"
            f"Doi tuong: ID #{alert_event.get('worker_id')}{label_suffix} | Chuc danh: {role_line} (Tin cay: {alert_event.get('confidence', 0)*100:.1f}%)\n"
            f"Trang thai: VI PHAM AN TOAN LAO DONG\n"
            f"Loi vi pham: {v_str}\n"
            f"Kiem tra: Mu bao ho: {helmet_desc}\n"
            f"Thoi luong vi pham: {alert_event.get('violation_duration_frames', 0)} frames"
        )

        target_chat = (self.chat_id or config.zalo_chat_id or "").strip()
        snapshot_path = alert_event.get("snapshot_path")
        if snapshot_path and Path(snapshot_path).exists() and target_chat:
            ok, msg = self.send_photo(snapshot_path, message, chat_id=target_chat)
            if ok:
                return True, msg
            print(f"[ZALO] sendPhoto failed ({msg}); falling back to sendMessage text alert.")
            return self.send_message(message, chat_id=target_chat)
        return self.send_message(message, chat_id=target_chat or None)
