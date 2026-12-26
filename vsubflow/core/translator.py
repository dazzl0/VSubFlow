"""Unified translation engine for local GalTransl, OpenAI-compat, and Anthropic APIs."""
from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from .. import __version__
from .srt import Cue
from .task_store import classify_task_error

BATCH_SIZE = 20
_USER_AGENT = f"VSubFlow/{__version__}"
_THINK_CLOSED_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_TRANSIENT_ERRORS = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError)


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
    **kwargs: Any,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return client.request(method, url, **kwargs)
        except _TRANSIENT_ERRORS as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
    assert last_exc is not None
    raise last_exc


def _strip_think_tags(text: str) -> str:
    out = _THINK_CLOSED_RE.sub("", text or "")
    out = _THINK_UNCLOSED_RE.sub("", out)
    return out.strip()


def build_system_prompt(extra_info: str = "", target_lang: str = "简体中文") -> str:
    base = (
        f"你是一位专业的视频字幕翻译译者。请将用户提供的每一行字幕准确、自然、口语化地翻译成{target_lang}。"
        "严格要求：只输出译文，每行对应一句原文，总行数必须与输入行数完全一致；"
        "不要输出原文、不要编号、不要注释、不要 markdown 代码块、不要空行。"
    )
    info = (extra_info or "").strip()
    if info:
        base += f"\n背景参考信息（人名/主播/游戏/术语）：{info}"
    return base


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
) -> str:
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
        for idx, base in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            url = f"{base}{endpoint_suffix}"
            resp = _request_with_retry(client, "POST", url, json=body, headers=headers)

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
        return False, str(exc)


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
        return False, [], f"拉取失败：{exc}"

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
) -> list[str]:
    sys_prompt = build_system_prompt(extra_info=extra_info)
    user_text = "\n".join(t.replace("\n", " ").strip() for t in texts)
    raw = _call_llm(
        provider,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ],
        max_tokens=min(8192, max(1024, len(texts) * 160)),
        temperature=0.25,
        timeout=180.0,
    )
    return clean_translation_output(raw)


def translate_cues(
    cues: list[Cue],
    provider: dict[str, Any],
    extra_info: str = "",
    batch_size: int = BATCH_SIZE,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[list[Cue], int]:
    """Translate Cue list batch-by-batch with retry + per-line fallback.

    Returns (translated_cues, failed_count).
    """
    if not cues:
        return [], 0

    total = len(cues)
    out: list[Cue] = []
    failed = 0
    done = 0

    if on_log:
        on_log(f"使用「{provider.get('name', '翻译模型')}」翻译 {total} 句字幕（每批 {batch_size} 句）…")

    for i in range(0, total, batch_size):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("翻译已取消")

        chunk = cues[i : i + batch_size]
        texts = [c.text.replace("\n", " ").strip() for c in chunk]
        got: list[str] | None = None

        for attempt in range(2):
            try:
                cand = translate_batch(provider, texts, extra_info=extra_info)
                if len(cand) == len(texts):
                    got = cand
                    break
                if on_log and attempt == 0:
                    on_log(f"  批次 {i // batch_size + 1} 行数不一致（期望 {len(texts)}，得到 {len(cand)}），重试一次…")
            except _FatalAPIError:
                raise
            except Exception as exc:
                if on_log:
                    err = classify_task_error("translate", exc)
                    on_log(f"  批次 {i // batch_size + 1} 出错 [{err['code']}]：{err['message']}")
                time.sleep(0.8)

        if got and len(got) == len(texts):
            for c, zh in zip(chunk, got):
                out.append(Cue(start=c.start, end=c.end, text=zh))
        else:
            # Per-line fallback so no cue is ever silently dropped
            if on_log:
                on_log(f"  批次 {i // batch_size + 1} 切换为逐句翻译兜底…")
            for c in chunk:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("翻译已取消")
                try:
                    one = translate_batch(provider, [c.text], extra_info=extra_info)
                    if one:
                        out.append(Cue(start=c.start, end=c.end, text=one[0]))
                    else:
                        failed += 1
                        out.append(Cue(start=c.start, end=c.end, text=c.text))
                except _FatalAPIError:
                    raise
                except Exception:
                    failed += 1
                    out.append(Cue(start=c.start, end=c.end, text=c.text))

        done += len(chunk)
        if on_progress:
            frac = done / total
            on_progress(frac, f"翻译字幕 {done}/{total}")

    return out, failed
