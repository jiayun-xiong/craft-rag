"""Per-session overrides and live /v1/models discovery. Never return keys to form fields."""
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit
import httpx

_overrides = ContextVar("model_settings", default={})

_NON_CHAT_HINTS = (
    "rerank",
    "embed",
    "bge-",
    "bce-",
    "whisper",
    "sensevoice",
    "cosyvoice",
    "fish-speech",
    "flux",
    "kolors",
    "stable-diffusion",
    "sdxl",
    "image",
    "video",
    "wan2",
    "ocr",
    "tts",
    "asr",
)


@contextmanager
def use_settings(values):
    token = _overrides.set(values or {})
    try:
        yield
    finally:
        _overrides.reset(token)


def effective_config(defaults):
    return {**defaults, **_overrides.get()}


def _validate_base_url(raw_base: str) -> str:
    base = (raw_base or "").strip().rstrip("/")
    url = urlsplit(base)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or any(c.isspace() for c in base)
    ):
        raise ValueError("请输入完整的 HTTPS API 基础地址，如 https://api.example.com/v1。")
    return base


def _resolve_secret(defaults, prior, base: str, raw_key: str, role: str) -> str:
    secret = (raw_key or "").strip()
    if secret:
        return secret
    merged_prior = {**defaults, **(prior or {})}
    for source, provider in [(merged_prior, role), (defaults, role), (defaults, "SILICONFLOW"), (defaults, "USTC")]:
        if base == (source.get(provider + "_API_BASE") or "").rstrip("/"):
            candidate = source.get(provider + "_API_KEY") or ""
            if candidate:
                return candidate
    raise ValueError("新接口地址需要填写对应的 API Key。")


def select_settings(defaults, prior, chat_base, model, chat_key, search_base, ranker, search_key):
    values = {}
    for role, base, key, model_name, model_field in (
        ("USTC", chat_base, chat_key, model, "USTC_MODEL"),
        ("SILICONFLOW", search_base, search_key, ranker, "RERANK_MODEL"),
    ):
        clean_base = _validate_base_url(base)
        clean_model = (model_name or "").strip()
        if not clean_model:
            raise ValueError("模型名称不能为空。")
        secret = _resolve_secret(defaults, prior, clean_base, key, role)
        values.update({role + "_API_BASE": clean_base, role + "_API_KEY": secret, model_field: clean_model})
    return values


def fetch_available_models(defaults, prior, base_url, api_key="", role="USTC", kind="chat", timeout=10.0):
    """Query OpenAI-compatible GET {base_url}/models and return sorted model IDs."""
    clean_base = _validate_base_url(base_url)
    secret = _resolve_secret(defaults, prior, clean_base, api_key, role)
    resp = httpx.get(
        f"{clean_base}/models",
        headers={"Authorization": f"Bearer {secret}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_items = payload.get("data", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("接口返回的模型列表格式无法识别。")
    all_ids = []
    seen = set()
    for item in raw_items:
        mid = item.get("id") if isinstance(item, dict) else (item if isinstance(item, str) else None)
        if mid and mid not in seen:
            seen.add(mid)
            all_ids.append(mid)
    if not all_ids:
        raise ValueError("该接口未返回任何可用模型。")

    if kind == "rerank":
        reranks = [m for m in all_ids if "rerank" in m.lower()]
        return sorted(reranks or all_ids, key=lambda s: s.lower())
    if kind == "chat":
        chats = [m for m in all_ids if not any(h in m.lower() for h in _NON_CHAT_HINTS)]
        return sorted(chats or all_ids, key=lambda s: s.lower())
    return sorted(all_ids, key=lambda s: s.lower())


def explain(exc):
    if isinstance(exc, httpx.RequestError) or isinstance(exc, httpx.HTTPStatusError):
        path = exc.request.url.path
        label = {"embeddings": "向量检索", "rerank": "重排序", "completions": "生成", "models": "模型列表"}.get(
            path.rsplit("/", 1)[-1], "模型"
        )
        if isinstance(exc, httpx.HTTPStatusError):
            return f"{label}接口返回 HTTP {exc.response.status_code}，请核对地址与密钥。"
        return f"{label}接口连接失败（{type(exc).__name__}），请检查网络或接口地址。"
    return f"操作失败（{type(exc).__name__}）"
