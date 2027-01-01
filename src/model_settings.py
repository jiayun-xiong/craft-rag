"""Per-session overrides for the local workbench. Never return keys to form fields."""
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit
import httpx

_overrides = ContextVar("model_settings", default={})


@contextmanager
def use_settings(values):
    token = _overrides.set(values or {})
    try:
        yield
    finally:
        _overrides.reset(token)


def effective_config(defaults):
    return {**defaults, **_overrides.get()}


def select_settings(defaults, prior, chat_base, model, chat_key, search_base, ranker, search_key):
    prior = {**defaults, **(prior or {})}
    values = {}
    for role, base, key, model_name, model_field in (
        ("USTC", chat_base, chat_key, model, "USTC_MODEL"),
        ("SILICONFLOW", search_base, search_key, ranker, "RERANK_MODEL"),
    ):
        base = base.strip().rstrip("/")
        url = urlsplit(base)
        if (url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None
                or url.query or url.fragment or any(c.isspace() for c in base)):
            raise ValueError("请输入完整的 HTTPS API 基础地址，如 https://api.example.com/v1。")
        if not model_name.strip():
            raise ValueError("模型名称不能为空。")
        base_field, key_field = role + "_API_BASE", role + "_API_KEY"
        secret = key.strip()
        if not secret:
            for source, provider in [(prior, role), (defaults, role), (defaults, "SILICONFLOW")]:
                if base == (source.get(provider + "_API_BASE") or "").rstrip("/"):
                    secret = source.get(provider + "_API_KEY") or ""
                    if secret:
                        break
        if not secret:
            raise ValueError("新接口地址需要填写对应的 API Key。")
        values.update({base_field:base, key_field:secret, model_field:model_name.strip()})
    return values


def explain(exc):
    if isinstance(exc, httpx.RequestError) or isinstance(exc, httpx.HTTPStatusError):
        path = exc.request.url.path
        label = {"embeddings":"向量检索", "rerank":"重排序", "completions":"生成"}.get(path.rsplit("/",1)[-1], "模型")
        if isinstance(exc, httpx.HTTPStatusError):
            return f"{label}接口返回 HTTP {exc.response.status_code}，请在设置中核对模型、地址和密钥。"
        return f"{label}接口连接失败（{type(exc).__name__}），请在设置中检测接口或切换服务。"
    return f"操作失败（{type(exc).__name__}）"
