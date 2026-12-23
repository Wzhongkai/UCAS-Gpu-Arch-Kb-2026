"""Antigravity CLI (agy) adapter for Tier-1 Q&A and programming inference.

Shares the local Antigravity desktop app authentication layer without requiring
an external Gemini API key.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

EFFORT_LEVELS = ("", "low", "medium", "high", "xhigh", "max")
root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]

_active_lock = threading.Lock()
_active_proc = None


def _popen_kwargs():
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    return kwargs


def find_cli():
    """Locate the installed Antigravity CLI executable (agy / agy.exe)."""
    env_path = os.environ.get("ANTIGRAVITY_CLI_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    candidates = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidates.append(Path(local_app) / "agy" / "bin" / "agy.exe")
        candidates.append(Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe")
        candidates.append(root / "models" / "runtime" / "agy.exe")
    else:
        candidates.extend([
            Path("/opt/homebrew/bin/agy"),   # macOS Apple Silicon (Homebrew)
            Path("/usr/local/bin/agy"),      # macOS Intel / Linux
            Path.home() / ".local" / "bin" / "agy",
            root / "models" / "runtime" / "agy",
        ])

    for p in candidates:
        if p.is_file():
            return str(p)

    for name in (("agy.exe", "agy") if sys.platform == "win32" else ("agy",)):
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
    """Terminate any currently running agy subprocess immediately."""
    with _active_lock:
        proc = _active_proc
    _kill_proc(proc)


def auth_status(timeout=10):
    """Check whether local Antigravity CLI has valid cached login credentials."""
    exe = find_cli()
    if not exe:
        return False, "本机未安装 Antigravity CLI（agy）。"
    try:
        r = subprocess.run(
            [exe, "login", "--status"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **_popen_kwargs(),
        )
        msg = (r.stdout or r.stderr or "").strip()
        if r.returncode == 0:
            return True, msg or "已登录本机 Antigravity 账号"
        return False, msg or "本机 Antigravity 尚未登录"
    except subprocess.TimeoutExpired:
        return False, "检查本机 Antigravity 登录状态超时。"
    except OSError as exc:
        return False, f"无法启动 agy：{exc}"


def list_models_detailed(timeout=15):
    """Return available (slug, label) pairs reported by `agy models`."""
    exe = find_cli()
    if not exe:
        raise RuntimeError("本机未安装 Antigravity CLI（agy）。")
    try:
        r = subprocess.run(
            [exe, "models"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **_popen_kwargs(),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("获取 Antigravity 模型列表超时。") from None
    except OSError:
        raise RuntimeError("无法启动本机 Antigravity CLI（agy）。") from None

    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    if r.returncode != 0:
        raise RuntimeError(err[:160] or out[:160] or "获取 Antigravity 模型列表失败。")

    items = []
    seen = set()
    for line in out.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).strip()
        if not clean or clean.startswith(("─", "━", "=", "-", "MODEL", "Model", "Available", "ID", "Fetching")):
            continue
        parts = re.split(r"\t+|\s{2,}", clean, maxsplit=1)
        tok = parts[0].lstrip("*•> ").split()[0].strip()
        label = parts[1].strip() if len(parts) > 1 else ""
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{1,95}", tok) and tok not in seen:
            seen.add(tok)
            items.append({"id": tok, "label": label or tok})
    return items[:100]


def list_models(timeout=15):
    """Return available model identifiers reported by `agy models`."""
    return [item["id"] for item in list_models_detailed(timeout=timeout)]


def chat(prompt, user, emit=None, model="", effort="", timeout=180):
    """Run a single non-interactive turn via `agy --input-format stream-json --output-format stream-json`."""
    global _active_proc
    exe = find_cli()
    if not exe:
        raise RuntimeError("本机未安装 Antigravity CLI（agy）。")

    combined = (
        f"[系统要求]\n{prompt}\n"
        "重要：请直接根据下方题目与参考资料作答，不要调用任何文件读写、搜索、终端或外部工具，直接输出最终解答。\n\n"
        f"[题目与资料]\n{user}"
    )

    # Resolve --model / --effort conflict: agy model slugs already embed effort suffix (-low/-medium/-high/-xhigh/-max).
    eff_model = (model or "").strip()
    eff_level = (effort or "").strip().lower()
    if eff_model:
        m_suf = re.match(r"^(.*)-(low|medium|high|xhigh|max)$", eff_model, re.I)
        if m_suf:
            if eff_level:
                eff_model = f"{m_suf.group(1)}-{eff_level}"
                eff_level = ""
            else:
                eff_level = ""

    # Use official headless streaming stdin protocol: no CLI length limit or quoting issues.
    cmd = [
        exe,
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--disable-slash-commands",
        "--print-timeout", f"{int(timeout)}s",
    ]
    if eff_model:
        cmd.extend(["--model", eff_model])
    if eff_level:
        cmd.extend(["--effort", eff_level])

    with tempfile.TemporaryDirectory(prefix="gpu-agy-") as tmpdir:
        proc = None
        timed_out = False
        stderr_chunks = []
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

            def _drain_stderr():
                if proc.stderr is None:
                    return
                total = 0
                try:
                    for chunk in iter(lambda: proc.stderr.read(4096), b""):
                        if total < 16384:
                            stderr_chunks.append(chunk)
                            total += len(chunk)
                except OSError:
                    pass

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()

            if proc.stdin is not None:
                try:
                    msg_obj = {"event": "user", "message": {"content": combined}}
                    proc.stdin.write((json.dumps(msg_obj, ensure_ascii=False) + "\n").encode("utf-8"))
                    proc.stdin.flush()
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

            text = ""
            final_text = ""
            err_msg = ""
            got_result = False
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

                    ev = obj.get("event", "")
                    if ev == "step_update":
                        su = obj.get("step_update") or {}
                        if su.get("step_type") == "agent_response":
                            delta = su.get("text_delta")
                            if isinstance(delta, str) and delta:
                                text += delta
                                if emit:
                                    visible = text.split("</think>")[-1].split("<think>")[0]
                                    if visible.strip() and "<" not in visible[-8:]:
                                        emit(dict(partial=visible.strip()))
                    elif ev == "result":
                        got_result = True
                        res = obj.get("result") or {}
                        status = str(res.get("status") or "").upper()
                        if status and status != "SUCCESS":
                            err_msg = str(res.get("error") or f"Antigravity 返回状态 {status}")
                        resp = res.get("response")
                        if isinstance(resp, str) and resp.strip():
                            final_text = resp
                        break
                    elif obj.get("status") and "response" in obj:
                        got_result = True
                        status = str(obj.get("status") or "").upper()
                        if status != "SUCCESS":
                            err_msg = str(obj.get("error") or f"Antigravity 返回状态 {status}")
                        resp = obj.get("response")
                        if isinstance(resp, str) and resp.strip():
                            final_text = resp
                        break
            finally:
                watchdog.cancel()

            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_proc(proc)
                rc = -1
            err_thread.join(timeout=1)
            stderr_bytes = b"".join(stderr_chunks)

            if timed_out:
                raise RuntimeError("等待 Antigravity 响应超时。")
            if err_msg:
                raise RuntimeError(f"Antigravity 执行失败：{err_msg[:200]}")

            reply = final_text or text
            if rc != 0 and not reply.strip():
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                first_line = err_txt.splitlines()[-1] if err_txt else f"退出码 {rc}"
                raise RuntimeError(f"Antigravity 请求失败：{first_line[:200]}")
            if not reply.strip():
                raise RuntimeError("Antigravity 未返回有效正文。" if got_result else "Antigravity 连接中断，未收到回答。")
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
        raise RuntimeError(f"{msg}（请先在反重力客户端登录，或在终端运行 agy login）")
    reply = chat(
        prompt="你正在进行连通性测试，只需回复 OK。",
        user="请回复 OK",
        emit=None,
        model=model,
        effort=effort,
        timeout=35,
    )
    cleaned = (reply or "").split("</think>")[-1].split("<think>")[0].strip()
    if not cleaned:
        raise RuntimeError("Antigravity 已连接，但未返回文本。")
    return cleaned[:80]
