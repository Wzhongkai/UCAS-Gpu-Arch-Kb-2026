"""Keep endpoint-bound keys in a user-protected file (Windows DPAPI or 0600 JSON on macOS/Linux)."""
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
IS_WIN = sys.platform == "win32"
file = root / "配置" / ("API Token.dat" if IS_WIN else "API Token.json")
guard = threading.RLock()

if IS_WIN:
    import ctypes as ct
    from ctypes import wintypes as wt

    class Blob(ct.Structure):
        _fields_ = [("length", wt.DWORD), ("data", ct.c_void_p)]

    crypt = ct.WinDLL("crypt32", use_last_error=True)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ct.c_void_p]
    kernel.LocalFree.restype = ct.c_void_p
    for func in (crypt.CryptProtectData, crypt.CryptUnprotectData):
        func.argtypes = [ct.POINTER(Blob), ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, wt.DWORD, ct.POINTER(Blob)]
        func.restype = wt.BOOL

    def protect(value, encrypt):
        buf = ct.create_string_buffer(value)
        source = Blob(len(value), ct.addressof(buf))
        out = Blob()
        fn = crypt.CryptProtectData if encrypt else crypt.CryptUnprotectData
        if not fn(ct.byref(source), None, None, None, None, 1, ct.byref(out)):
            raise ValueError("无法读取或保存本机加密文件，请重新填写密钥。")
        try:
            return ct.string_at(out.data, out.length)
        finally:
            kernel.LocalFree(out.data)
else:
    def protect(value, encrypt):
        return value


def _write_atomic(payload):
    dest = None
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as f:
            dest = Path(f.name)
            f.write(payload)
        if not IS_WIN:
            try:
                os.chmod(dest, 0o600)
            except OSError:
                pass
        os.replace(dest, file)
    except OSError:
        if dest:
            dest.unlink(missing_ok=True)
        raise ValueError("无法写入密钥文件，请将知识库解压到可写目录。") from None


def load():
    with guard:
        try:
            if not file.is_file() or not file.stat().st_size:
                return {}
            data = json.loads(protect(file.read_bytes(), False))
            if isinstance(data, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
                return data
        except (OSError, ValueError):
            pass
        raise ValueError("无法读取当前账户的密钥文件，请清除后重新配置。")


def lookup(base):
    return load().get(base, "")


def saved():
    try:
        return list(load().keys())
    except ValueError:
        return []


def save(base, key):
    with guard:
        data = load()
        data[base] = key
        payload = protect(json.dumps(data, ensure_ascii=False).encode("utf-8"), True)
        _write_atomic(payload)


def remove(base):
    with guard:
        data = load()
        if base not in data:
            return
        del data[base]
        if not data:
            clear()
            return
        payload = protect(json.dumps(data, ensure_ascii=False).encode("utf-8"), True)
        _write_atomic(payload)


def clear():
    with guard:
        try:
            file.unlink(missing_ok=True)
        except OSError:
            raise ValueError("未能移除密钥文件，请检查目录权限。") from None
