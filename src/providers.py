"""Three-tier provider configuration:
Tier 1 (exclusive choice): Local Antigravity CLI (agy) OR OpenAI Codex CLI (codex) ->
Tier 2: DeepSeek ->
Tier 3: Local Qwen3 (llama-server).
No startup network probe."""
import http.client
import json
import os
import re
import ssl
import threading
import time
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

import antigravity_client
import codex_client
import token_store

CLI_PROVIDERS = ("antigravity", "codex", "none")
AGY_DEFAULT_MODEL = "gemini-4-neon-high"
CODEX_DEFAULT_MODEL = "6.2sol"
BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

_CLI_MODEL_RE = re.compile(r"[a-zA-Z0-9_.:/-]{1,128}")
_DS_MODEL_RE = re.compile(r"[a-zA-Z0-9_.-]{1,96}")
_KEY_RE = re.compile(r"[!-~]{6,1024}")


def pref_file():
    # Keep the existing filename to preserve saved model choices across upgrades.
    return token_store.file.with_name("复习选项.json")


def read_pref():
    try:
        data = json.loads(pref_file().read_text(encoding="utf8"))
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, ValueError):
        return {}


def write_pref(**updates):
    p = pref_file()
    data = read_pref()
    data.update(updates)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        temp = p.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(temp, p)
    except OSError:
        raise ValueError("无法保存模型设置，请检查目录写入权限。") from None


@dataclass(frozen=True)
class Settings:
    # Tier 1 (二选一): "antigravity" | "codex" | "none"
    cli_provider: str = "antigravity"
    agy_enabled: bool = True
    agy_model: str = AGY_DEFAULT_MODEL
    agy_effort: str = ""
    codex_enabled: bool = False
    codex_model: str = CODEX_DEFAULT_MODEL
    codex_effort: str = ""
    # Tier 2: DeepSeek (kept field names compatible with legacy callers)
    provider: str = "builtin"
    port: int = 1234
    model: str = ""
    base: str = ""
    key: str = field(default="", repr=False)

    @property
    def has_antigravity(self):
        return bool(self.cli_provider == "antigravity" and self.agy_enabled and antigravity_client.available())

    @property
    def has_codex(self):
        return bool(self.cli_provider == "codex" and self.codex_enabled and codex_client.available())

    @property
    def has_cli(self):
        return self.has_antigravity or self.has_codex

    @property
    def has_deepseek(self):
        return bool(self.provider == "deepseek" and self.base == BASE and self.key)

    @property
    def online_ready(self):
        return bool(self.has_antigravity or self.has_codex or self.has_deepseek)

    @property
    def priority_order(self):
        order = []
        if self.has_antigravity:
            order.append("antigravity")
        elif self.has_codex:
            order.append("codex")
        if self.has_deepseek:
            order.append("deepseek")
        order.append("local")
        return order

    def public(self, check_auth=False):
        saved_keys = token_store.saved()

        agy_cli_path = antigravity_client.find_cli()
        agy_cli_ok = bool(agy_cli_path)
        agy_logged_in = None
        agy_auth_msg = ""
        if check_auth and agy_cli_ok:
            agy_logged_in, agy_auth_msg = antigravity_client.auth_status(timeout=6)

        codex_cli_path = codex_client.find_cli()
        codex_cli_ok = bool(codex_cli_path)
        codex_logged_in = None
        codex_auth_msg = ""
        if check_auth and codex_cli_ok:
            codex_logged_in, codex_auth_msg = codex_client.auth_status(timeout=6)

        active_provider = (
            "antigravity" if self.has_antigravity
            else ("codex" if self.has_codex else ("deepseek" if self.has_deepseek else "builtin"))
        )
        return dict(
            provider=active_provider,
            cliProvider=self.cli_provider,
            port=self.port,
            model=self.model,
            base=self.base,
            configured=self.has_deepseek,
            online=self.online_ready,
            saved=[k for k in saved_keys if k == BASE],
            priority=self.priority_order,
            antigravity=dict(
                enabled=self.cli_provider == "antigravity" and self.agy_enabled,
                ready=self.has_antigravity,
                cliAvailable=agy_cli_ok,
                cliPath=agy_cli_path,
                loggedIn=agy_logged_in,
                authMessage=agy_auth_msg,
                model=self.agy_model,
                effort=self.agy_effort,
            ),
            codex=dict(
                enabled=self.cli_provider == "codex" and self.codex_enabled,
                ready=self.has_codex,
                cliAvailable=codex_cli_ok,
                cliPath=codex_cli_path,
                loggedIn=codex_logged_in,
                authMessage=codex_auth_msg,
                model=self.codex_model,
                effort=self.codex_effort,
            ),
            deepseek=dict(
                enabled=self.has_deepseek,
                configured=self.has_deepseek,
                saved=BASE in saved_keys,
                model=self.model or DEFAULT_MODEL,
                base=BASE,
            ),
        )


def offline_settings():
    return Settings(cli_provider="none", agy_enabled=False, codex_enabled=False)


_guard = threading.Lock()
_current = Settings()


def load_settings():
    global _current
    with _guard:
        pref = read_pref()
        saved_keys = token_store.saved()

        # Tier 1 (二选一): cli_provider ("antigravity" | "codex" | "none")
        cli_provider = pref.get("cli_provider")
        if cli_provider not in CLI_PROVIDERS:
            if pref.get("codex_auto") is True and pref.get("agy_auto") is False:
                cli_provider = "codex"
            elif pref.get("agy_auto", True) is True:
                cli_provider = "antigravity"
            else:
                cli_provider = "none"

        agy_enabled = cli_provider == "antigravity"
        agy_model = pref.get("agy_model", AGY_DEFAULT_MODEL)
        if not isinstance(agy_model, str) or (agy_model and not _CLI_MODEL_RE.fullmatch(agy_model)):
            agy_model = AGY_DEFAULT_MODEL
        agy_effort = pref.get("agy_effort", "")
        if agy_effort not in antigravity_client.EFFORT_LEVELS:
            agy_effort = ""

        codex_enabled = cli_provider == "codex"
        codex_model = pref.get("codex_model", CODEX_DEFAULT_MODEL)
        if not isinstance(codex_model, str) or (codex_model and not _CLI_MODEL_RE.fullmatch(codex_model)):
            codex_model = CODEX_DEFAULT_MODEL
        codex_effort = pref.get("codex_effort", "")
        if codex_effort not in codex_client.EFFORT_LEVELS:
            codex_effort = ""

        # Tier 2: DeepSeek
        ds_provider = "builtin"
        ds_model = ""
        ds_base = ""
        ds_key = ""
        if pref.get("auto", True) is True and BASE in saved_keys:
            try:
                key = token_store.lookup(BASE)
                model = pref.get("model", DEFAULT_MODEL)
                if not isinstance(model, str) or not _DS_MODEL_RE.fullmatch(model):
                    model = DEFAULT_MODEL
                if _KEY_RE.fullmatch(key):
                    ds_provider = "deepseek"
                    ds_model = model
                    ds_base = BASE
                    ds_key = key
            except (ValueError, OSError):
                pass

        _current = Settings(
            cli_provider=cli_provider,
            agy_enabled=agy_enabled,
            agy_model=agy_model,
            agy_effort=agy_effort,
            codex_enabled=codex_enabled,
            codex_model=codex_model,
            codex_effort=codex_effort,
            provider=ds_provider,
            model=ds_model,
            base=ds_base,
            key=ds_key,
        )


def current():
    with _guard:
        return _current


def _parse_antigravity(d, base_settings):
    enabled = d.get("enabled", True) is not False
    model = str(d.get("model", base_settings.agy_model)).strip()
    if model and not _CLI_MODEL_RE.fullmatch(model):
        raise ValueError("请填写有效的 Antigravity 模型名称，或留空使用默认模型。")
    effort = str(d.get("effort", base_settings.agy_effort)).strip().lower()
    if effort not in antigravity_client.EFFORT_LEVELS:
        raise ValueError("请选择有效的推理强度。")
    next_cli = "antigravity" if enabled else ("none" if base_settings.cli_provider == "antigravity" else base_settings.cli_provider)
    return replace(
        base_settings,
        cli_provider=next_cli,
        agy_enabled=(next_cli == "antigravity"),
        codex_enabled=(next_cli == "codex"),
        agy_model=model,
        agy_effort=effort,
    )


def _parse_codex(d, base_settings):
    enabled = d.get("enabled", True) is not False
    model = str(d.get("model", base_settings.codex_model)).strip()
    if model and not _CLI_MODEL_RE.fullmatch(model):
        raise ValueError("请填写有效的 Codex 模型名称，或留空使用默认模型。")
    effort = str(d.get("effort", base_settings.codex_effort)).strip().lower()
    if effort not in codex_client.EFFORT_LEVELS:
        raise ValueError("请选择有效的推理强度。")
    next_cli = "codex" if enabled else ("none" if base_settings.cli_provider == "codex" else base_settings.cli_provider)
    return replace(
        base_settings,
        cli_provider=next_cli,
        agy_enabled=(next_cli == "antigravity"),
        codex_enabled=(next_cli == "codex"),
        codex_model=model,
        codex_effort=effort,
    )


def _parse_deepseek(d, base_settings):
    if d.get("enabled") is False:
        return replace(base_settings, provider="builtin", model="", base="", key="")
    if d.get("consent") is not True:
        raise ValueError("请确认将提交给 DeepSeek 的内容和可能产生的费用。")
    name = str(d.get("model", "")).strip()
    if not _DS_MODEL_RE.fullmatch(name):
        raise ValueError("请填写官方模型名称。")
    base = BASE
    key = str(d.get("key", "")).strip() or base_settings.key or token_store.lookup(base)
    if not _KEY_RE.fullmatch(key):
        raise ValueError("请填写有效的 API Key。")
    return replace(base_settings, provider="deepseek", model=name, base=base, key=key)


def parse(d, listing=False):
    cur = current()
    provider = d.get("provider")
    if provider == "builtin":
        return offline_settings()
    if provider == "antigravity":
        return _parse_antigravity(d, cur)
    if provider == "codex":
        return _parse_codex(d, cur)
    if provider == "deepseek":
        return _parse_deepseek(d, cur)
    raise ValueError("未知的服务提供方。")


def configure(d):
    global _current
    provider = d.get("provider")
    with _guard:
        if provider == "builtin":
            _current = offline_settings()
            write_pref(auto=False, cli_provider="none", agy_auto=False, codex_auto=False)
            return _current.public()

        if provider == "cli":
            choice = str(d.get("choice", "none")).strip().lower()
            if choice == "antigravity":
                return configure({**d, "provider": "antigravity", "enabled": True})
            if choice == "codex":
                return configure({**d, "provider": "codex", "enabled": True})
            if choice == "none":
                _current = replace(_current, cli_provider="none", agy_enabled=False, codex_enabled=False)
                write_pref(cli_provider="none", agy_auto=False, codex_auto=False)
                return _current.public()
            raise ValueError("CLI 仅支持 antigravity、codex 或 none。")

        if provider == "antigravity":
            conf = _parse_antigravity(d, _current)
            write_pref(
                cli_provider=conf.cli_provider,
                agy_auto=conf.agy_enabled,
                codex_auto=conf.codex_enabled,
                agy_model=conf.agy_model,
                agy_effort=conf.agy_effort,
            )
            _current = conf
            return conf.public()

        if provider == "codex":
            conf = _parse_codex(d, _current)
            write_pref(
                cli_provider=conf.cli_provider,
                agy_auto=conf.agy_enabled,
                codex_auto=conf.codex_enabled,
                codex_model=conf.codex_model,
                codex_effort=conf.codex_effort,
            )
            _current = conf
            return conf.public()

        if provider == "deepseek":
            conf = _parse_deepseek(d, _current)
            if conf.has_deepseek:
                if d.get("saveKey") is True:
                    token_store.save(conf.base, conf.key)
                    write_pref(auto=True, model=conf.model)
                elif BASE in token_store.saved():
                    write_pref(auto=not str(d.get("key", "")).strip(), model=conf.model)
            elif BASE in token_store.saved():
                write_pref(auto=False, model=_current.model or DEFAULT_MODEL)
            _current = conf
            return conf.public()

        raise ValueError("未知的服务提供方。")


def clear(target=None):
    global _current
    with _guard:
        if target == "antigravity":
            next_cli = "none" if _current.cli_provider == "antigravity" else _current.cli_provider
            _current = replace(_current, cli_provider=next_cli, agy_enabled=False, agy_model="", agy_effort="")
            write_pref(cli_provider=next_cli, agy_auto=False, agy_model="", agy_effort="")
            return _current.public()

        if target == "codex":
            next_cli = "none" if _current.cli_provider == "codex" else _current.cli_provider
            _current = replace(_current, cli_provider=next_cli, codex_enabled=False, codex_model="", codex_effort="")
            write_pref(cli_provider=next_cli, codex_auto=False, codex_model="", codex_effort="")
            return _current.public()

        if target == "deepseek":
            token_store.remove(BASE)
            _current = replace(_current, provider="builtin", model="", base="", key="")
            write_pref(auto=False)
            return _current.public()

        token_store.clear()
        _current = offline_settings()
        write_pref(auto=False, cli_provider="none", agy_auto=False, codex_auto=False, agy_model="", agy_effort="", codex_model="", codex_effort="")
        return _current.public()


def _request(conf, payload=None, emit=None):
    if conf.base != BASE or not conf.key:
        raise ValueError("请先配置 DeepSeek。")
    u = urlsplit(conf.base)
    connection = None
    try:
        connection = http.client.HTTPSConnection(
            u.hostname, u.port or 443, timeout=4, context=ssl.create_default_context()
        )
        action = "/chat/completions" if payload else "/models"
        headers = {
            "Authorization": "Bearer " + conf.key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if emit else "application/json",
        }
        connection.connect()
        if connection.sock is not None:
            connection.sock.settimeout(30 if payload else 8)
        connection.request(
            "POST" if payload else "GET",
            u.path + action,
            json.dumps(payload, ensure_ascii=False).encode() if payload else None,
            headers,
        )
        r = connection.getresponse()
        if r.status != 200:
            msg = {
                400: "请检查填写的模型名称和接口协议。",
                401: "API Key 无效或已失效。",
                402: "账户余额不足。",
                403: "当前账号没有访问权限。",
                404: "请检查接口根地址或模型名称。",
                422: "请求参数不兼容。",
                429: "请求过于频繁，请稍后再试。",
            }.get(r.status, "请稍后重试或改用本机服务。")
            raise RuntimeError(f"在线服务返回 HTTP {r.status}。{msg}")
        if emit and "text/event-stream" in r.getheader("Content-Type", "").lower():
            text = ""
            finished = False
            progress = time.monotonic()
            for line in r:
                if time.monotonic() - progress > 30:
                    raise RuntimeError("等待在线回答超时。")
                if not line.startswith(b"data:"):
                    continue
                s = line[5:].strip()
                if s == b"[DONE]":
                    finished = True
                    break
                if not s:
                    continue
                event = json.loads(s)
                if event.get("error"):
                    raise RuntimeError("在线服务中断，请稍后重试。")
                if not event.get("choices"):
                    continue
                part = event["choices"][0]
                if part.get("finish_reason"):
                    if part["finish_reason"] != "stop":
                        raise RuntimeError("在线回答未正常完成。")
                    finished = True
                value = part.get("delta", {}).get("content")
                if not value:
                    continue
                progress = time.monotonic()
                text += value
                visible = text.split("</think>")[-1].split("<think>")[0]
                if visible.strip() and "<" not in visible[-8:]:
                    emit(dict(partial=visible.strip()))
            if not finished:
                raise RuntimeError("在线连接已断开，回答未完成。")
            return text
        result = json.loads(r.read(16000000))
        if not payload:
            return [m["id"] for m in result["data"] if isinstance(m.get("id"), str)][:500]
        choice = result["choices"][0]
        if choice.get("finish_reason") not in ("stop", None):
            raise RuntimeError("在线回答未正常完成。")
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise RuntimeError("未收到文字解答。")
        return content
    except (ssl.SSLError, OSError, http.client.HTTPException):
        raise RuntimeError("在线服务连接失败，请检查网络、证书或地址。") from None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError("在线服务的响应格式不兼容。") from None
    finally:
        if connection is not None:
            connection.close()


def models(d):
    conf = _parse_deepseek(d, current())
    if not conf.has_deepseek:
        raise ValueError("请选择在线服务。")
    return _request(conf)


def antigravity_models():
    return antigravity_client.list_models()


def test_antigravity(d):
    conf = _parse_antigravity(d, current())
    return antigravity_client.test_connection(
        model=conf.agy_model,
        effort=conf.agy_effort,
    )


def codex_models():
    return codex_client.list_models()


def test_codex(d):
    conf = _parse_codex(d, current())
    return codex_client.test_connection(
        model=conf.codex_model,
        effort=conf.codex_effort,
    )


def chat_antigravity(conf, prompt, user, emit):
    if not conf.has_antigravity:
        raise RuntimeError("本机 Antigravity CLI 不可用或已停用。")
    return antigravity_client.chat(
        prompt=prompt,
        user=user,
        emit=emit,
        model=conf.agy_model,
        effort=conf.agy_effort,
    )


def chat_codex(conf, prompt, user, emit):
    if not conf.has_codex:
        raise RuntimeError("本机 Codex CLI 不可用或已停用。")
    return codex_client.chat(
        prompt=prompt,
        user=user,
        emit=emit,
        model=conf.codex_model,
        effort=conf.codex_effort,
    )


def chat_deepseek(conf, prompt, user, emit):
    payload = dict(
        model=conf.model,
        messages=[dict(role="system", content=prompt), dict(role="user", content=user)],
        stream=bool(emit),
    )
    payload["thinking"] = {"type": "disabled"}
    return _request(conf, payload, emit)


def chat(conf, prompt, user, emit):
    if conf.has_antigravity:
        return chat_antigravity(conf, prompt, user, emit)
    if conf.has_codex:
        return chat_codex(conf, prompt, user, emit)
    return chat_deepseek(conf, prompt, user, emit)
