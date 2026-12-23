"""OpenAI Codex CLI (codex) adapter for Tier-1 Q&A and programming inference.

Runs `codex exec --json --skip-git-repo-check --sandbox read-only` non-interactively,
sharing the user's local Codex login session (`codex login`) or `OPENAI_API_KEY`.
Works across Windows (Intel/AMD x64), macOS (Apple Silicon & Intel), and Linux.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

EFFORT_LEVELS = ("", "low", "medium", "high", "xhigh")
DEFAULT_MODELS = [
    "6.2sol",
    "gpt-5.3-codex",
    "gpt-5.2-codex",
    "gpt-5.1-codex-mini",
    "o4-mini",
    "o3",
]
root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]

_active_lock = threading.Lock()
_active_proc = None


def _popen_kwargs():
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    return kwargs


def _wrap_cmd(exe, args):
    """Wrap .cmd/.bat shims via cmd.exe on Windows so subprocess works reliably."""
    if sys.platform == "win32" and Path(exe).suffix.lower() in (".cmd", ".bat"):
        return ["cmd.exe", "/c", exe, *args]
    return [exe, *args]


def find_cli():
    """Locate the installed OpenAI Codex CLI executable across Windows, macOS, and Linux."""
    env_path = os.environ.get("CODEX_CLI_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    candidates = []
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if appdata:
            candidates.extend([
                Path(appdata) / "npm" / "codex.cmd",
                Path(appdata) / "npm" / "codex.exe",
            ])
        if local_app:
            candidates.extend([
                Path(local_app) / "codex" / "bin" / "codex.exe",
                Path(local_app) / "Programs" / "codex" / "codex.exe",
                Path(local_app) / "pnpm" / "codex.cmd",
            ])
        candidates.extend([
            Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd",
            Path.home() / ".cargo" / "bin" / "codex.exe",
            root / "models" / "runtime" / "codex.exe",
        ])
    else:
        candidates.extend([
            Path("/opt/homebrew/bin/codex"),          # macOS Apple Silicon (Homebrew)
            Path("/usr/local/bin/codex"),             # macOS Intel (Homebrew) / Linux
            Path.home() / ".local" / "bin" / "codex",
            Path.home() / ".npm-global" / "bin" / "codex",
            Path.home() / ".volta" / "bin" / "codex",
            Path.home() / ".cargo" / "bin" / "codex",
            root / "models" / "runtime" / "codex",
        ])

    for p in candidates:
        if p.is_file():
            return str(p)

    names = ("codex.exe", "codex.cmd", "codex") if sys.platform == "win32" else ("codex",)
    for name in names:
        found = shutil.which(name)
        if found and Path(found).is_file():
            return found

    return ""


def available():
    return bool(find_cli())


def _kill_proc(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    except OSError:
        pass


def cancel_active():
    """Terminate any currently running codex subprocess immediately."""
    with _active_lock:
        proc = _active_proc
    _kill_proc(proc)


def _has_local_auth_file():
    codex_home = Path(os.environ.get("CODEX_HOME", "") or (Path.home() / ".codex"))
    auth_file = codex_home / "auth.json"
    try:
        return auth_file.is_file() and auth_file.stat().st_size > 10
    except OSError:
        return False


def auth_status(timeout=10):
    """Check whether local Codex CLI has valid login credentials or OPENAI_API_KEY."""
    exe = find_cli()
    if not exe:
        return False, "本机未安装 Codex CLI（codex）。"

    # Try `codex login status` first (supported by current @openai/codex CLI).
    for sub in (["login", "status"], ["status"]):
        try:
            r = subprocess.run(
                _wrap_cmd(exe, sub),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                **_popen_kwargs(),
            )
            msg = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
            clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", msg).strip()
            low = clean.lower()
            if r.returncode == 0:
                if any(bad in low for bad in ("not logged in", "logged out", "no credentials")):
                    return False, clean.splitlines()[0][:120] or "本机 Codex 尚未登录"
                return True, (clean.splitlines()[0][:120] if clean else "已登录本机 Codex 账号")
            if "not logged in" in low or "login" in low and "unrecognized" not in low and "unknown" not in low:
                return False, clean.splitlines()[0][:120] or "本机 Codex 尚未登录"
        except subprocess.TimeoutExpired:
            return False, "检查本机 Codex 登录状态超时。"
        except OSError as exc:
            return False, f"无法启动 codex：{exc}"

    if os.environ.get("OPENAI_API_KEY", "").strip():
        return True, "已检测到环境变量 OPENAI_API_KEY"
    if _has_local_auth_file():
        return True, "已检测到本机 ~/.codex/auth.json 凭据"
    return False, "本机 Codex 尚未登录（请运行 codex login 或设置 OPENAI_API_KEY）"


def list_models():
    """Return recommended Codex CLI model identifiers (including local config default if present)."""
    models = list(DEFAULT_MODELS)
    codex_home = Path(os.environ.get("CODEX_HOME", "") or (Path.home() / ".codex"))
    cfg_file = codex_home / "config.toml"
    try:
        if cfg_file.is_file():
            txt = cfg_file.read_text(encoding="utf-8", errors="replace")
            m = re.search(r'^\s*model\s*=\s*"([^"]+)"', txt, re.M)
            if m:
                val = m.group(1).strip()
                if val and val not in models:
                    models.insert(0, val)
    except OSError:
        pass
    return models


def _extract_item_text(item):
    """Extract assistant text from a Codex JSONL item object."""
    if not isinstance(item, dict):
        return ""
    itype = str(item.get("type") or "").lower()
    if itype in ("agent_message", "assistant_message", "message"):
        txt = item.get("text")
        if isinstance(txt, str) and txt:
            return txt
        content = item.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    t = part.get("text") or part.get("output_text")
                    if isinstance(t, str):
                        parts.append(t)
                elif isinstance(part, str):
                    parts.append(part)
            return "".join(parts)
    return ""


def chat(prompt, user, emit=None, model="", effort="", timeout=180):
    """Run a single non-interactive turn via `codex exec --json --skip-git-repo-check`."""
    global _active_proc
    exe = find_cli()
    if not exe:
        raise RuntimeError("本机未安装 Codex CLI（codex）。")

    combined = (
        f"[系统要求]\n{prompt}\n"
        "重要：请直接根据下方题目与参考资料作答，不要调用任何文件读写、搜索、终端或外部工具，直接输出最终解答。\n\n"
        f"[题目与资料]\n{user}"
    )

    with tempfile.TemporaryDirectory(prefix="gpu-codex-") as tmpdir:
        out_file = Path(tmpdir) / "last_message.txt"
        args = [
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "--output-last-message", str(out_file),
        ]
        if model:
            args.extend(["--model", model])
        if effort:
            args.extend(["-c", f'model_reasoning_effort="{effort}"'])
        args.append("-")

        cmd = _wrap_cmd(exe, args)
        proc = None
        timed_out = False
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                **_popen_kwargs(),
            )
            with _active_lock:
                _active_proc = proc

            if proc.stdin is not None:
                try:
                    proc.stdin.write((combined + "\n").encode("utf-8"))
                    proc.stdin.close()
                except OSError:
                    pass

            def _on_timeout():
                nonlocal timed_out
                timed_out = True
                _kill_proc(proc)

            watchdog = threading.Timer(timeout + 8, _on_timeout)
            watchdog.daemon = True
            watchdog.start()

            streamed_text = ""
            final_text = ""
            err_msg = ""
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue

                    ev = str(obj.get("type") or obj.get("event") or "").lower()
                    if ev in ("error", "turn.failed"):
                        err = obj.get("error") or obj.get("message")
                        if isinstance(err, dict):
                            err_msg = str(err.get("message") or err)
                        elif err:
                            err_msg = str(err)
                    elif ev in ("item.completed", "item.updated"):
                        extracted = _extract_item_text(obj.get("item"))
                        if extracted:
                            final_text = extracted
                            if emit:
                                visible = extracted.split("</think>")[-1].split("<think>")[0].strip()
                                if visible and "<" not in visible[-8:]:
                                    emit(dict(partial=visible))
                    elif ev in ("item.delta", "response.output_text.delta", "agent_message_delta"):
                        delta = obj.get("delta") or obj.get("text")
                        if isinstance(delta, str) and delta:
                            streamed_text += delta
                            if emit:
                                visible = streamed_text.split("</think>")[-1].split("<think>")[0].strip()
                                if visible and "<" not in visible[-8:]:
                                    emit(dict(partial=visible))
            finally:
                watchdog.cancel()

            stderr_bytes = b""
            if proc.stderr is not None:
                try:
                    stderr_bytes = proc.stderr.read(8192)
                except OSError:
                    pass
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_proc(proc)
                rc = -1

            if timed_out:
                raise RuntimeError("等待 Codex 响应超时。")
            if err_msg:
                raise RuntimeError(f"Codex 执行失败：{err_msg[:140]}")

            file_text = ""
            try:
                if out_file.is_file():
                    file_text = out_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass

            reply = file_text or final_text or streamed_text
            if rc != 0 and not reply.strip():
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                first_line = err_txt.splitlines()[-1] if err_txt else f"退出码 {rc}"
                raise RuntimeError(f"Codex 请求失败：{first_line[:140]}")
            if not reply.strip():
                raise RuntimeError("Codex 未返回有效正文，请检查登录状态或网络连接。")
            return reply
        except BaseException:
            _kill_proc(proc)
            raise
        finally:
            with _active_lock:
                if _active_proc is proc:
                    _active_proc = None


def test_connection(model="", effort=""):
    ok, msg = auth_status(timeout=10)
    if not ok:
        raise RuntimeError(f"{msg}（请先在终端运行 codex login 或配置 OPENAI_API_KEY）")
    reply = chat(
        prompt="你正在进行连通性测试，只需回复 OK。",
        user="请回复 OK",
        emit=None,
        model=model,
        effort=effort,
        timeout=45,
    )
    cleaned = (reply or "").split("</think>")[-1].split("<think>")[0].strip()
    if not cleaned:
        raise RuntimeError("Codex 已连接，但未返回文本。")
    return cleaned[:80]
