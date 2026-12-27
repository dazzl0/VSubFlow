"""Unified translation engine for local GalTransl, OpenAI-compat, and Anthropic APIs."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import httpx

from .. import __version__
from .glossary import Glossary, format_glossary_prompt, match_glossary_for_texts
from .srt import Cue
from .task_store import classify_task_error, sanitize_text_for_display
from .translation_state import STATUS_FAILED, STATUS_OK, STATUS_REVIEW

BATCH_SIZE = 20
_USER_AGENT = f"VSubFlow/{__version__}"
_THINK_CLOSED_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_TRANSIENT_ERRORS = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError)
_ID_LINE_RE = re.compile(r"^(?:\[\s*#?(\d+)\s*\]|#(\d+)\s*[:：])\s*(.*)$")
_CONTEXT_HEADER = "【只读参考上文（请勿翻译、勿重复输出、勿占用编号）】"
_BATCH_HEADER = "【待翻译字幕（请仅翻译以下条目）】"
_MAX_CONTEXT_CHARS = 800
_LEGACY_MAX_CONTEXT_ITEMS = 3
_LEGACY_MAX_CONTEXT_CHARS = 320


class _FatalAPIError(RuntimeError):
    """Non-retryable API error (e.g. 401/402/403/404) that should fail fast."""


PRESETS: dict[str, dict[str, Any]] = {
    "DeepSeek": {
        "kind": "openai_compat",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "hint": "性价比高，日译中/英译中质量稳定",
    },
    "通义千问 (DashScope)": {
        "kind": "openai_compat",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "hint": "阿里云百炼 OpenAI 兼容接口",
    },
    "智谱 GLM": {
        "kind": "openai_compat",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
        "hint": "glm-4-flash 提供免费额度",
    },
    "Moonshot (Kimi)": {
        "kind": "openai_compat",
        "base_url": "https://api.moonshot.cn/v1",
        "model": "moonshot-v1-8k",
        "hint": "月之暗面开放平台",
    },
    "硅基流动 (SiliconFlow)": {
        "kind": "openai_compat",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "hint": "聚合多种开源模型",
    },
    "Gemini (OpenAI 兼容)": {
        "kind": "openai_compat",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "hint": "Google AI Studio 接口",
    },
    "OpenAI": {
        "kind": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "hint": "OpenAI 官方接口",
    },
    "OpenRouter": {
        "kind": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash",
        "hint": "一站式多模型聚合接口",
    },
    "Claude (Anthropic)": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-3-5-haiku-latest",
        "hint": "Anthropic 官方 Messages 接口",
    },
    "本地 Ollama": {
        "kind": "openai_compat",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
        "hint": "本机 Ollama 服务（无需 Key）",
    },
    "本地 LM Studio": {
        "kind": "openai_compat",
        "base_url": "http://127.0.0.1:1234/v1",
        "model": "local-model",
        "hint": "本机 LM Studio 服务（无需 Key）",
    },
}


def normalize_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/messages", "/models"):
        if u.lower().endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u


def _candidate_base_urls(base_url: str) -> list[str]:
    norm = normalize_base_url(base_url)
    if not norm:
        return []
    parsed = urlparse(norm)
    if parsed.scheme in ("http", "https") and parsed.netloc and parsed.path.strip("/") == "":
        return [norm, f"{norm}/v1"]
    return [norm]


def _is_local_url(url: str) -> bool:
    low = (url or "").lower()
    return any(h in low for h in ("127.0.0.1", "localhost", "0.0.0.0"))


def _try_parse_json(resp: httpx.Response) -> tuple[bool, Any]:
    ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    if "html" in ct:
        return False, None
    try:
        data = resp.json()
    except Exception:
        return False, None
    if isinstance(data, (dict, list)):
        return True, data
    return False, None


def _request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    cancel_event: threading.Event | None = None,
    **kwargs: Any,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("翻译已取消")
        try:
            resp = client.request(method, url, **kwargs)
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("翻译已取消")
            return resp
        except InterruptedError:
            raise
        except _TRANSIENT_ERRORS as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("翻译已取消") from exc
            last_exc = exc
            if attempt == 0:
                if cancel_event is not None:
                    if cancel_event.wait(0.5):
                        raise InterruptedError("翻译已取消")
                else:
                    time.sleep(0.5)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("翻译已取消") from exc
            raise
    assert last_exc is not None
    raise last_exc


def _strip_think_tags(text: str) -> str:
    out = _THINK_CLOSED_RE.sub("", text or "")
    out = _THINK_UNCLOSED_RE.sub("", out)
    return out.strip()


def select_translation_protocol(provider: dict[str, Any] | None, preference: str = "auto") -> str:
    """Select 'id_tagged' or 'line_legacy' based on user preference and model capability."""
    pref = (preference or "auto").strip().lower()
    if pref in ("id_tagged", "line_legacy"):
        return pref
    p = provider or {}
    kind = str(p.get("kind") or "").strip().lower()
    ident = " ".join([
        str(p.get("id") or ""),
        str(p.get("name") or ""),
        str(p.get("model") or ""),
    ]).lower()
    if kind == "local" or "galtransl" in ident or "sakura" in ident:
        return "line_legacy"
    return "id_tagged"


@dataclass
class IdBatchParseResult:
    translations: dict[int, str] = field(default_factory=dict)
    missing_ids: list[int] = field(default_factory=list)
    duplicate_ids: list[int] = field(default_factory=list)
    unknown_ids: list[int] = field(default_factory=list)
    empty_ids: list[int] = field(default_factory=list)


@dataclass
class TranslationRunResult:
    cues: list[Cue]
    failed_count: int
    failed_ids: list[int]
    cue_statuses: dict[int, str]
    protocol: str
    matched_terms_count: int = 0
    review_ids: list[int] = field(default_factory=list)


def _strip_fences(raw: str) -> str:
    out = _strip_think_tags(raw)
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", out)
        out = re.sub(r"\n?```$", "", out)
    return out.strip()


def parse_id_tagged_output(raw: str, expected_ids: Sequence[int]) -> IdBatchParseResult:
    """Parse `[#id] translation` lines and strictly detect missing/duplicate/unknown/empty IDs."""
    expected_list = [int(i) for i in expected_ids]
    expected_set = set(expected_list)
    cleaned = _strip_fences(raw)

    seen_values: dict[int, list[str]] = {}
    unknown_ids: list[int] = []
    for ln in cleaned.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = _ID_LINE_RE.match(s)
        if not m:
            continue
        cid = int(m.group(1) or m.group(2))
        body = (m.group(3) or "").strip()
        if cid not in expected_set:
            if cid not in unknown_ids:
                unknown_ids.append(cid)
            continue
        seen_values.setdefault(cid, []).append(body)

    res = IdBatchParseResult(unknown_ids=unknown_ids)
    for cid in expected_list:
        vals = seen_values.get(cid)
        if not vals:
            res.missing_ids.append(cid)
            continue
        if len(vals) > 1:
            res.duplicate_ids.append(cid)
            continue
        val = vals[0].strip()
        if not val:
            res.empty_ids.append(cid)
            continue
        res.translations[cid] = val
    return res


def build_system_prompt(
    extra_info: str = "",
    target_lang: str = "简体中文",
    glossary_block: str = "",
) -> str:
    base = (
        f"你是一位专业的视频字幕翻译译者。请将用户提供的每一行待翻译字幕准确、自然、口语化地翻译成{target_lang}。"
        "严格要求：只输出译文，每行对应一句待翻译字幕，总行数必须与待翻译行数完全一致；"
        "不要输出原文、不要输出参考上文、不要编号、不要注释、不要 markdown 代码块、不要空行。"
    )
    info = (extra_info or "").strip()
    if info:
        base += f"\n背景参考信息（人名/主播/游戏/术语）：{info}"
    if glossary_block:
        base += f"\n{glossary_block}"
    return base


def build_id_tagged_system_prompt(
    extra_info: str = "",
    target_lang: str = "简体中文",
    glossary_block: str = "",
) -> str:
    base = (
        f"你是一位专业的视频字幕翻译译者。请将【待翻译字幕】中每一条带编号 `[#ID]` 的字幕准确、自然、口语化地翻译成{target_lang}。\n"
        "严格要求：\n"
        "1. 每行输出格式必须为 `[#ID] 译文`，ID 必须与待翻译字幕完全一致（不漏、不重、不合并、不新增）；\n"
        "2. 仅翻译【待翻译字幕】，绝对不要翻译、重复或输出【只读参考上文】中的任何句子；\n"
        "3. 不要输出原文、解释、注释、空行或 markdown 代码块。"
    )
    info = (extra_info or "").strip()
    if info:
        base += f"\n背景参考信息（人名/主播/游戏/术语）：{info}"
    if glossary_block:
        base += f"\n{glossary_block}"
    return base


def _format_context_block(
    context_items: Sequence[tuple[str, str]],
    *,
    include_zh: bool,
    max_items: int,
    max_chars: int,
) -> str:
    if not context_items or max_items <= 0 or max_chars <= 0:
        return ""
    sliced = list(context_items)[-max_items:]
    lines: list[str] = []
    used = 0
    for orig, zh in sliced:
        o = (orig or "").replace("\n", " ").strip()
        z = (zh or "").replace("\n", " ").strip()
        if not o:
            continue
        line = f"原文：{o} | 译文：{z}" if (include_zh and z and z != o) else f"原文：{o}"
        if used + len(line) > max_chars:
            if not lines:
                lines.append(line[:max_chars])
            break
        lines.append(line)
        used += len(line) + 1
    if not lines:
        return ""
    return f"{_CONTEXT_HEADER}\n" + "\n".join(lines)


def build_batch_user_prompt(
    items: Sequence[tuple[int, str]],
    *,
    protocol: str,
    context_items: Sequence[tuple[str, str]] = (),
    include_context_zh: bool = True,
) -> str:
    """Build user prompt separating read-only context (unnumbered) from current batch items."""
    is_legacy = protocol == "line_legacy"
    ctx_block = _format_context_block(
        context_items,
        include_zh=include_context_zh,
        max_items=_LEGACY_MAX_CONTEXT_ITEMS if is_legacy else len(context_items),
        max_chars=_LEGACY_MAX_CONTEXT_CHARS if is_legacy else _MAX_CONTEXT_CHARS,
    )
    if is_legacy:
        body_lines = [t.replace("\n", " ").strip() for _cid, t in items]
    else:
        body_lines = [f"[#{cid}] {t.replace(chr(10), ' ').strip()}" for cid, t in items]
    body = "\n".join(body_lines)
    if ctx_block:
        return f"{ctx_block}\n\n{_BATCH_HEADER}\n{body}"
    return body


_LIST_ITEM_RE = re.compile(r"^(?P<num>\d{1,3})(?:(?:\.\s+)|(?:[、\)\]]\s*))(?P<body>.+)$")


def clean_translation_output(raw: str) -> list[str]:
    """Strip <think> blocks, markdown fences, empty lines, and sequential 1-based list numbering."""
    out = _strip_think_tags(raw)
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", out)
        out = re.sub(r"\n?```$", "", out)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return lines

    parsed: list[tuple[int, str] | None] = []
    for s in lines:
        m = _LIST_ITEM_RE.match(s)
        if m:
            parsed.append((int(m.group("num")), m.group("body").strip()))
        else:
            parsed.append(None)

    sequential_matches = 0
    for idx, entry in enumerate(parsed):
        if entry is not None and entry[0] == idx + 1:
            sequential_matches += 1

    # Strip prefixes only when the batch genuinely looks like a 1-based sequential list
    if parsed[0] is not None and parsed[0][0] == 1 and sequential_matches >= 2 and (sequential_matches / len(lines)) >= 0.8:
        return [
            entry[1] if (entry is not None and entry[0] == idx + 1) else lines[idx]
            for idx, entry in enumerate(parsed)
        ]
    return lines


def _extract_error_message(data: Any) -> str:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or err)
        if isinstance(err, str) and err.strip():
            return err.strip()
    return ""


def _raise_for_http_status(resp: httpx.Response) -> None:
    if resp.status_code == 401:
        raise _FatalAPIError("API Key 认证失败（HTTP 401）")
    if resp.status_code == 402:
        raise _FatalAPIError("API 余额不足（HTTP 402）")
    if resp.status_code == 403:
        raise _FatalAPIError("访问被拒绝或无权限（HTTP 403）")
    if resp.status_code == 404:
        raise _FatalAPIError("接口或模型不存在（HTTP 404）")
    raise RuntimeError(f"翻译接口错误 HTTP {resp.status_code}")


def _call_llm(
    provider: dict[str, Any],
    messages: list[dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.25,
    timeout: float = 120.0,
    cancel_event: threading.Event | None = None,
) -> str:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("翻译已取消")
    candidates = _candidate_base_urls(str(provider.get("base_url") or ""))
    if not candidates:
        raise _FatalAPIError("翻译供应商 Base URL 为空")

    kind = str(provider.get("kind") or "openai_compat")
    model = str(provider.get("model") or "galtransl").strip()
    api_key = str(provider.get("api_key") or "").strip()
    trust_env = not _is_local_url(candidates[0])

    if kind == "anthropic":
        sys_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user_msgs = [m for m in messages if m["role"] != "system"]
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
            "anthropic-version": "2023-06-01",
        }
        if api_key:
            headers["x-api-key"] = api_key
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": user_msgs,
        }
        if sys_text:
            body["system"] = sys_text
        endpoint_suffix = "/messages"
    else:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.85,
            "stream": False,
        }
        endpoint_suffix = "/chat/completions"

    data: Any = None
    with httpx.Client(timeout=timeout, trust_env=trust_env, follow_redirects=True) as client:
        stop_watch = threading.Event()
        watcher: threading.Thread | None = None
        if cancel_event is not None:
            def _abort_on_cancel() -> None:
                while not stop_watch.wait(0.05):
                    if cancel_event.is_set():
                        try:
                            client.close()
                        except Exception:
                            pass
                        return

            watcher = threading.Thread(target=_abort_on_cancel, daemon=True)
            watcher.start()
        try:
            for idx, base in enumerate(candidates):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("翻译已取消")
                has_next = idx + 1 < len(candidates)
                url = f"{base}{endpoint_suffix}"
                resp = _request_with_retry(
                    client,
                    "POST",
                    url,
                    cancel_event=cancel_event,
                    json=body,
                    headers=headers,
                )

                if resp.status_code == 404 and has_next:
                    continue
                if resp.status_code >= 400:
                    _raise_for_http_status(resp)

                ok_json, parsed = _try_parse_json(resp)
                if not ok_json:
                    if has_next:
                        continue
                    raise RuntimeError("接口返回了非 JSON 内容（请检查 Base URL 是否缺少 /v1 路径）")
                data = parsed
                break
        finally:
            stop_watch.set()
            if watcher is not None:
                watcher.join(timeout=0.3)

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("翻译已取消")

    if not isinstance(data, dict):
        raise RuntimeError("翻译接口返回格式异常（非 JSON 对象）")

    if kind == "anthropic":
        blocks = data.get("content")
        if isinstance(blocks, str):
            return blocks
        if isinstance(blocks, list):
            text_parts = [
                str(b.get("text") or "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            if text_parts:
                return "\n".join(text_parts)
            fallback_parts = [
                str(b.get("text") or "")
                for b in blocks
                if isinstance(b, dict) and b.get("text")
            ]
            if fallback_parts:
                return "\n".join(fallback_parts)
        err_msg = _extract_error_message(data)
        if err_msg:
            raise RuntimeError(f"翻译接口错误：{err_msg}")
        return ""

    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(b.get("text") or "")
                for b in content
                if isinstance(b, dict) and b.get("text")
            ]
            if parts:
                return "\n".join(parts)
        return ""

    err_msg = _extract_error_message(data)
    if err_msg:
        raise RuntimeError(f"翻译接口错误：{err_msg}")
    return ""


def _redact_api_error(text: str, api_key: str = "") -> str:
    s = str(text or "")
    key = (api_key or "").strip()
    if key and key in s:
        s = s.replace(key, "[REDACTED]")
    return sanitize_text_for_display(s)


def test_provider(provider: dict[str, Any], timeout: float = 20.0) -> tuple[bool, str]:
    """Send a small probe request to verify endpoint/key/model."""
    try:
        reply = _call_llm(
            provider,
            [{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=256,
            temperature=0.0,
            timeout=timeout,
        )
        cleaned = _strip_think_tags(reply)
        if not cleaned:
            return False, "接口返回空内容（请检查模型名称或推理额度配置）"
        short = cleaned.replace("\n", " ")[:60]
        return True, f"连通成功：{short}"
    except httpx.ConnectError:
        return False, "连接失败：服务未启动或地址不可达"
    except httpx.TimeoutException:
        return False, "请求超时：请检查网络或代理"
    except (httpx.RemoteProtocolError, httpx.ReadError):
        return False, "连接中断：远端服务器提前断开连接，请稍后重试或更换模型"
    except Exception as exc:
        cleaned = _redact_api_error(str(exc), str(provider.get("api_key") or ""))
        return False, cleaned or "探测失败，请检查地址与密钥"


def fetch_models(
    base_url: str,
    api_key: str = "",
    kind: str = "openai_compat",
    timeout: float = 15.0,
) -> tuple[bool, list[str], str]:
    candidates = _candidate_base_urls(base_url)
    if not candidates:
        return False, [], "接口地址为空"
    headers = {
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    if kind == "anthropic":
        if api_key.strip():
            headers["x-api-key"] = api_key.strip()
        headers["anthropic-version"] = "2023-06-01"
    elif api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    data: Any = None
    try:
        with httpx.Client(
            timeout=timeout,
            trust_env=not _is_local_url(candidates[0]),
            follow_redirects=True,
        ) as client:
            for idx, base in enumerate(candidates):
                has_next = idx + 1 < len(candidates)
                r = _request_with_retry(client, "GET", f"{base}/models", headers=headers)
                if r.status_code == 404 and has_next:
                    continue
                if r.status_code >= 400:
                    return False, [], f"拉取失败（HTTP {r.status_code}）"
                ok_json, parsed = _try_parse_json(r)
                if not ok_json:
                    if has_next:
                        continue
                    return False, [], "拉取失败：接口返回了非 JSON 内容（请检查地址是否需要 /v1）"
                data = parsed
                break
    except httpx.ConnectError:
        return False, [], "拉取失败：无法连接到服务器"
    except httpx.TimeoutException:
        return False, [], "拉取失败：请求超时"
    except (httpx.RemoteProtocolError, httpx.ReadError):
        return False, [], "拉取失败：远端服务器断开连接，请重试"
    except Exception as exc:
        cleaned = _redact_api_error(str(exc), api_key)
        return False, [], f"拉取失败：{cleaned or '请检查地址与密钥'}"

    items: list[Any] = []
    if isinstance(data, dict):
        if isinstance(data.get("data"), list):
            items = data["data"]
        elif isinstance(data.get("models"), list):
            items = data["models"]
    elif isinstance(data, list):
        items = data

    seen: set[str] = set()
    models: list[str] = []
    for it in items:
        if isinstance(it, str):
            mid = it.strip()
        elif isinstance(it, dict):
            mid = str(it.get("id") or it.get("name") or "").strip()
        else:
            continue
        if mid.startswith("models/"):
            mid = mid[len("models/"):]
        if mid and mid not in seen:
            seen.add(mid)
            models.append(mid)
    models.sort()
    if not models:
        return False, [], "接口未返回可用模型列表"
    return True, models, f"获取到 {len(models)} 个模型"


def translate_batch(
    provider: dict[str, Any],
    texts: list[str],
    extra_info: str = "",
    *,
    glossary_block: str = "",
    context_items: Sequence[tuple[str, str]] = (),
    include_context_zh: bool = True,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    sys_prompt = build_system_prompt(extra_info=extra_info, glossary_block=glossary_block)
    items = [(i + 1, t) for i, t in enumerate(texts)]
    user_text = build_batch_user_prompt(
        items,
        protocol="line_legacy",
        context_items=context_items,
        include_context_zh=include_context_zh,
    )
    raw = _call_llm(
        provider,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ],
        max_tokens=min(8192, max(1024, len(texts) * 160)),
        temperature=0.25,
        timeout=180.0,
        cancel_event=cancel_event,
    )
    return clean_translation_output(raw)


def translate_batch_id_tagged(
    provider: dict[str, Any],
    items: Sequence[tuple[int, str]],
    extra_info: str = "",
    *,
    glossary_block: str = "",
    context_items: Sequence[tuple[str, str]] = (),
    include_context_zh: bool = True,
    cancel_event: threading.Event | None = None,
) -> IdBatchParseResult:
    sys_prompt = build_id_tagged_system_prompt(extra_info=extra_info, glossary_block=glossary_block)
    user_text = build_batch_user_prompt(
        items,
        protocol="id_tagged",
        context_items=context_items,
        include_context_zh=include_context_zh,
    )
    raw = _call_llm(
        provider,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ],
        max_tokens=min(8192, max(1024, len(items) * 180)),
        temperature=0.25,
        timeout=180.0,
        cancel_event=cancel_event,
    )
    parsed = parse_id_tagged_output(raw, [cid for cid, _ in items])
    # Single-cue tolerance: accept one clean untagged line only when there is no ambiguity.
    if (
        len(items) == 1
        and not parsed.translations
        and not parsed.duplicate_ids
        and not parsed.unknown_ids
        and not parsed.empty_ids
    ):
        lines = clean_translation_output(raw)
        if (
            len(lines) == 1
            and lines[0].strip()
            and not _ID_LINE_RE.match(lines[0].strip())
            and not _matches_context_echo(
                lines[0].strip(),
                items[0][1],
                context_items,
                include_context_zh=include_context_zh,
            )
        ):
            return IdBatchParseResult(translations={int(items[0][0]): lines[0].strip()})
    return parsed


def _log_batch_error(on_log: Callable[[str], None] | None, label: str, exc: Exception) -> None:
    if on_log:
        err = classify_task_error("translate", exc)
        on_log(f"  {label} 出错 [{err['code']}]：{err['message']}")


def _normalize_cmp_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def _matches_context_echo(
    candidate: str,
    orig_text: str,
    context_items: Sequence[tuple[str, str]],
    *,
    include_context_zh: bool = True,
) -> bool:
    cand_norm = _normalize_cmp_text(candidate)
    if not cand_norm or not context_items:
        return False
    orig_norm = _normalize_cmp_text(orig_text)
    # First pass: if the exact same source cue already appears in context with this translation, allow it
    for ctx_orig, ctx_zh in context_items:
        ctx_orig_norm = _normalize_cmp_text(ctx_orig)
        ctx_zh_norm = _normalize_cmp_text(ctx_zh)
        if ctx_orig_norm and ctx_orig_norm == orig_norm:
            if (include_context_zh and ctx_zh_norm and cand_norm == ctx_zh_norm) or cand_norm == ctx_orig_norm:
                return False
    for ctx_orig, ctx_zh in context_items:
        ctx_orig_norm = _normalize_cmp_text(ctx_orig)
        ctx_zh_norm = _normalize_cmp_text(ctx_zh)
        if ctx_orig_norm and ctx_orig_norm == orig_norm:
            continue
        if ctx_orig_norm and cand_norm == ctx_orig_norm:
            return True
        if include_context_zh and ctx_zh_norm and cand_norm == ctx_zh_norm:
            return True
    return False


def _translate_single_cue_legacy(
    provider: dict[str, Any],
    orig_text: str,
    *,
    extra_info: str = "",
    glossary_block: str = "",
    context_items: Sequence[tuple[str, str]] = (),
    include_context_zh: bool = True,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    label: str = "",
) -> tuple[str, str]:
    """Translate one cue with line_legacy safely, preventing context echoes from passing as OK."""
    def _check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("翻译已取消")

    def _call_once(ctx: Sequence[tuple[str, str]]) -> list[str]:
        _check_cancel()
        lines = translate_batch(
            provider,
            [orig_text],
            extra_info=extra_info,
            glossary_block=glossary_block,
            context_items=ctx,
            include_context_zh=include_context_zh,
            cancel_event=cancel_event,
        )
        _check_cancel()
        return [ln.strip() for ln in (lines or []) if ln and ln.strip()]

    one = _call_once(context_items)
    if len(one) == 1 and not _matches_context_echo(
        one[0], orig_text, context_items, include_context_zh=include_context_zh
    ):
        return one[0], STATUS_OK

    if not context_items:
        if len(one) > 1:
            if on_log and label:
                on_log(f"  {label} 返回多行且存在歧义，已标记待复核")
            return "", STATUS_REVIEW
        return "", STATUS_FAILED

    # Ambiguous multi-line output or context echo: retry ONCE without read-only context
    if on_log and label:
        on_log(f"  {label} 检测到多行输出或疑似回显上文，去掉上文重试一次…")
    retry = _call_once(())
    if len(retry) == 1:
        if _matches_context_echo(
            retry[0], orig_text, context_items, include_context_zh=include_context_zh
        ):
            if on_log and label:
                on_log(f"  {label} 重试仍回显参考上文，已标记待复核")
            return "", STATUS_REVIEW
        return retry[0], STATUS_OK
    if len(retry) > 1:
        if on_log and label:
            on_log(f"  {label} 重试仍返回多行，已标记待复核")
        return "", STATUS_REVIEW
    return "", STATUS_FAILED


def translate_cues_detailed(
    cues: list[Cue],
    provider: dict[str, Any],
    extra_info: str = "",
    batch_size: int = BATCH_SIZE,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    *,
    protocol: str = "auto",
    glossary: Glossary | None = None,
    context_window: int = 4,
    context_include_zh: bool = True,
) -> TranslationRunResult:
    """Translate cues with protocol selection, ID validation, glossary matching, and read-only context."""
    eff_proto = select_translation_protocol(provider, protocol)
    if not cues:
        return TranslationRunResult(cues=[], failed_count=0, failed_ids=[], cue_statuses={}, protocol=eff_proto)

    ctx_win = max(0, int(context_window))
    total = len(cues)
    out: list[Cue] = []
    statuses: dict[int, str] = {}
    failed_ids: list[int] = []
    review_ids: list[int] = []
    done = 0
    matched_terms_total = 0

    if on_log:
        proto_label = "ID 对齐" if eff_proto == "id_tagged" else "逐行兼容"
        on_log(
            f"使用「{provider.get('name', '翻译模型')}」翻译 {total} 句字幕（{proto_label}，每批 {batch_size} 句，上文 {ctx_win} 句）…"
        )

    for i in range(0, total, batch_size):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("翻译已取消")

        chunk = cues[i : i + batch_size]
        batch_no = i // batch_size + 1
        items = [(i + k + 1, c.text.replace("\n", " ").strip()) for k, c in enumerate(chunk)]

        # Read-only sliding context from completed previous cues (never rewritten on retry)
        ctx_items: list[tuple[str, str]] = []
        if ctx_win > 0 and i > 0:
            start_ctx = max(0, i - ctx_win)
            for j in range(start_ctx, i):
                prev_zh = out[j].text if statuses.get(j + 1) == STATUS_OK else ""
                ctx_items.append((cues[j].text, prev_zh))

        # Match ONLY relevant glossary terms for this batch
        matched = match_glossary_for_texts(glossary, [t for _cid, t in items]) if glossary else []
        matched_terms_total += len(matched)
        glossary_block = format_glossary_prompt(matched)
        if on_log and matched:
            on_log(f"  批次 {batch_no} 命中术语 {len(matched)} 条")

        if eff_proto == "id_tagged":
            accepted: dict[int, str] = {}
            pending = list(items)
            for attempt in range(2):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("翻译已取消")
                try:
                    parsed = translate_batch_id_tagged(
                        provider,
                        pending,
                        extra_info=extra_info,
                        glossary_block=glossary_block,
                        context_items=ctx_items,
                        include_context_zh=context_include_zh,
                        cancel_event=cancel_event,
                    )
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    accepted.update(parsed.translations)
                    bad_ids = set(parsed.missing_ids) | set(parsed.duplicate_ids) | set(parsed.empty_ids)
                    if not bad_ids:
                        break
                    if on_log and attempt == 0:
                        on_log(
                            f"  批次 {batch_no} ID 校验存在异常"
                            f"（缺 {len(parsed.missing_ids)} / 重 {len(parsed.duplicate_ids)} / 空 {len(parsed.empty_ids)} / 未知 {len(parsed.unknown_ids)}），仅重试异常句…"
                        )
                    pending = [(cid, txt) for cid, txt in pending if cid in bad_ids]
                except _FatalAPIError:
                    raise
                except InterruptedError:
                    raise
                except Exception as exc:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    _log_batch_error(on_log, f"批次 {batch_no}", exc)
                    time.sleep(0.8)

            # Per-cue fallback only for IDs still unresolved
            for cid, text in items:
                if cid in accepted:
                    continue
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("翻译已取消")
                try:
                    single_res = translate_batch_id_tagged(
                        provider,
                        [(cid, text)],
                        extra_info=extra_info,
                        glossary_block=glossary_block,
                        context_items=(() if len(items) == 1 and ctx_items else ctx_items),
                        include_context_zh=context_include_zh,
                        cancel_event=cancel_event,
                    )
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    val = single_res.translations.get(cid, "").strip()
                    if val and ctx_items and _matches_context_echo(
                        val, text, ctx_items, include_context_zh=context_include_zh
                    ):
                        val = ""
                    if not val and ctx_items and len(items) != 1:
                        single_res = translate_batch_id_tagged(
                            provider,
                            [(cid, text)],
                            extra_info=extra_info,
                            glossary_block=glossary_block,
                            context_items=(),
                            include_context_zh=context_include_zh,
                            cancel_event=cancel_event,
                        )
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("翻译已取消")
                        cand_retry = single_res.translations.get(cid, "").strip()
                        if cand_retry and not _matches_context_echo(
                            cand_retry, text, ctx_items, include_context_zh=context_include_zh
                        ):
                            val = cand_retry
                    if val:
                        accepted[cid] = val
                except _FatalAPIError:
                    raise
                except InterruptedError:
                    raise
                except Exception as exc:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    _log_batch_error(on_log, f"单句 #{cid}", exc)

            for c, (cid, _txt) in zip(chunk, items):
                if cid in accepted and accepted[cid].strip():
                    out.append(Cue(start=c.start, end=c.end, text=accepted[cid].strip()))
                    statuses[cid] = STATUS_OK
                else:
                    out.append(Cue(start=c.start, end=c.end, text=c.text))
                    statuses[cid] = STATUS_FAILED
                    failed_ids.append(cid)
        else:
            texts = [txt for _cid, txt in items]
            if len(texts) == 1:
                c, (cid, _txt) = chunk[0], items[0]
                try:
                    val, st = _translate_single_cue_legacy(
                        provider,
                        c.text,
                        extra_info=extra_info,
                        glossary_block=glossary_block,
                        context_items=ctx_items,
                        include_context_zh=context_include_zh,
                        cancel_event=cancel_event,
                        on_log=on_log,
                        label=f"单句 #{cid}",
                    )
                    if st == STATUS_OK and val:
                        out.append(Cue(start=c.start, end=c.end, text=val))
                        statuses[cid] = STATUS_OK
                    elif st == STATUS_REVIEW:
                        out.append(Cue(start=c.start, end=c.end, text=c.text))
                        statuses[cid] = STATUS_REVIEW
                        review_ids.append(cid)
                    else:
                        out.append(Cue(start=c.start, end=c.end, text=c.text))
                        statuses[cid] = STATUS_FAILED
                        failed_ids.append(cid)
                except _FatalAPIError:
                    raise
                except InterruptedError:
                    raise
                except Exception as exc:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    _log_batch_error(on_log, f"单句 #{cid}", exc)
                    out.append(Cue(start=c.start, end=c.end, text=c.text))
                    statuses[cid] = STATUS_FAILED
                    failed_ids.append(cid)
                done += len(chunk)
                if on_progress:
                    frac = done / total
                    on_progress(frac, f"翻译字幕 {done}/{total}")
                continue
            got: list[str] | None = None
            for attempt in range(2):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("翻译已取消")
                try:
                    cand = translate_batch(
                        provider,
                        texts,
                        extra_info=extra_info,
                        glossary_block=glossary_block,
                        context_items=ctx_items,
                        include_context_zh=context_include_zh,
                        cancel_event=cancel_event,
                    )
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    if len(cand) == len(texts):
                        got = cand
                        break
                    if on_log and attempt == 0:
                        on_log(f"  批次 {batch_no} 行数不一致（期望 {len(texts)}，得到 {len(cand)}），重试一次…")
                except _FatalAPIError:
                    raise
                except InterruptedError:
                    raise
                except Exception as exc:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    _log_batch_error(on_log, f"批次 {batch_no}", exc)
                    time.sleep(0.8)

            if got and len(got) == len(texts):
                for c, (cid, _txt), zh in zip(chunk, items, got):
                    val = zh.strip()
                    if val:
                        out.append(Cue(start=c.start, end=c.end, text=val))
                        statuses[cid] = STATUS_OK
                    else:
                        out.append(Cue(start=c.start, end=c.end, text=c.text))
                        statuses[cid] = STATUS_FAILED
                        failed_ids.append(cid)
            else:
                if on_log:
                    on_log(f"  批次 {batch_no} 切换为逐句翻译兜底…")
                for c, (cid, _txt) in zip(chunk, items):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("翻译已取消")
                    try:
                        val, st = _translate_single_cue_legacy(
                            provider,
                            c.text,
                            extra_info=extra_info,
                            glossary_block=glossary_block,
                            context_items=ctx_items,
                            include_context_zh=context_include_zh,
                            cancel_event=cancel_event,
                            on_log=on_log,
                            label=f"单句 #{cid}",
                        )
                        if st == STATUS_OK and val:
                            out.append(Cue(start=c.start, end=c.end, text=val))
                            statuses[cid] = STATUS_OK
                        elif st == STATUS_REVIEW:
                            out.append(Cue(start=c.start, end=c.end, text=c.text))
                            statuses[cid] = STATUS_REVIEW
                            review_ids.append(cid)
                        else:
                            out.append(Cue(start=c.start, end=c.end, text=c.text))
                            statuses[cid] = STATUS_FAILED
                            failed_ids.append(cid)
                    except _FatalAPIError:
                        raise
                    except InterruptedError:
                        raise
                    except Exception:
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("翻译已取消")
                        out.append(Cue(start=c.start, end=c.end, text=c.text))
                        statuses[cid] = STATUS_FAILED
                        failed_ids.append(cid)

        done += len(chunk)
        if on_progress:
            frac = done / total
            on_progress(frac, f"翻译字幕 {done}/{total}")

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("翻译已取消")

    return TranslationRunResult(
        cues=out,
        failed_count=len(failed_ids),
        failed_ids=failed_ids,
        cue_statuses=statuses,
        protocol=eff_proto,
        matched_terms_count=matched_terms_total,
        review_ids=review_ids,
    )


def translate_cues(
    cues: list[Cue],
    provider: dict[str, Any],
    extra_info: str = "",
    batch_size: int = BATCH_SIZE,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[list[Cue], int]:
    """Backward-compatible wrapper returning (translated_cues, failed_count)."""
    res = translate_cues_detailed(
        cues,
        provider=provider,
        extra_info=extra_info,
        batch_size=batch_size,
        cancel_event=cancel_event,
        on_log=on_log,
        on_progress=on_progress,
    )
    return res.cues, res.failed_count


def retranslate_selected_cues(
    orig_cues: list[Cue],
    current_zh: list[str],
    target_ids: Sequence[int],
    provider: dict[str, Any],
    *,
    extra_info: str = "",
    glossary: Glossary | None = None,
    context_window: int = 4,
    context_include_zh: bool = True,
    protocol: str = "auto",
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> TranslationRunResult:
    """Retranslate ONLY the specified 1-based cue IDs using neighboring cues as read-only context."""
    eff_proto = select_translation_protocol(provider, protocol)
    valid_ids = sorted({int(x) for x in target_ids if 1 <= int(x) <= len(orig_cues)})
    out_cues = [
        Cue(
            start=c.start,
            end=c.end,
            text=(current_zh[idx] if idx < len(current_zh) else c.text),
        )
        for idx, c in enumerate(orig_cues)
    ]
    statuses: dict[int, str] = {}
    failed_ids: list[int] = []
    review_ids: list[int] = []
    if not valid_ids:
        return TranslationRunResult(cues=out_cues, failed_count=0, failed_ids=[], cue_statuses={}, protocol=eff_proto)

    ctx_win = max(0, int(context_window))
    matched_total = 0
    for step, cid in enumerate(valid_ids):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("重译已取消")
        idx = cid - 1
        orig_cue = orig_cues[idx]
        ctx_items: list[tuple[str, str]] = []
        if ctx_win > 0 and idx > 0:
            for j in range(max(0, idx - ctx_win), idx):
                zh = current_zh[j] if j < len(current_zh) else ""
                ctx_items.append((orig_cues[j].text, zh))
        matched = match_glossary_for_texts(glossary, [orig_cue.text]) if glossary else []
        matched_total += len(matched)
        glossary_block = format_glossary_prompt(matched)

        val = ""
        cue_status = STATUS_FAILED
        try:
            if eff_proto == "id_tagged":
                parsed = translate_batch_id_tagged(
                    provider,
                    [(cid, orig_cue.text)],
                    extra_info=extra_info,
                    glossary_block=glossary_block,
                    context_items=ctx_items,
                    include_context_zh=context_include_zh,
                    cancel_event=cancel_event,
                )
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("重译已取消")
                val = parsed.translations.get(cid, "").strip()
                if not val and ctx_items:
                    parsed = translate_batch_id_tagged(
                        provider,
                        [(cid, orig_cue.text)],
                        extra_info=extra_info,
                        glossary_block=glossary_block,
                        context_items=(),
                        include_context_zh=context_include_zh,
                        cancel_event=cancel_event,
                    )
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("重译已取消")
                    cand_retry = parsed.translations.get(cid, "").strip()
                    if cand_retry and not _matches_context_echo(
                        cand_retry, orig_cue.text, ctx_items, include_context_zh=context_include_zh
                    ):
                        val = cand_retry
                cue_status = STATUS_OK if val else STATUS_FAILED
            else:
                val, cue_status = _translate_single_cue_legacy(
                    provider,
                    orig_cue.text,
                    extra_info=extra_info,
                    glossary_block=glossary_block,
                    context_items=ctx_items,
                    include_context_zh=context_include_zh,
                    cancel_event=cancel_event,
                    on_log=on_log,
                    label=f"重译 #{cid}",
                )
        except _FatalAPIError:
            raise
        except InterruptedError:
            raise
        except Exception as exc:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("重译已取消")
            _log_batch_error(on_log, f"重译 #{cid}", exc)
            val = ""
            cue_status = STATUS_FAILED

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("重译已取消")

        # Partial retranslation NEVER overwrites existing/manual translation on failure or review
        if cue_status == STATUS_OK and val:
            out_cues[idx] = Cue(start=orig_cue.start, end=orig_cue.end, text=val)
            statuses[cid] = STATUS_OK
        elif cue_status == STATUS_REVIEW:
            statuses[cid] = STATUS_REVIEW
            review_ids.append(cid)
        else:
            statuses[cid] = STATUS_FAILED
            failed_ids.append(cid)

        if on_progress:
            on_progress((step + 1) / len(valid_ids), f"局部重译 {step + 1}/{len(valid_ids)}")

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("重译已取消")

    return TranslationRunResult(
        cues=out_cues,
        failed_count=len(failed_ids),
        failed_ids=failed_ids,
        cue_statuses=statuses,
        protocol=eff_proto,
        matched_terms_count=matched_total,
        review_ids=review_ids,
    )
