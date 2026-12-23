#!/usr/bin/env python3
"""One-stop cross-platform environment setup for GPU Architecture & CANN RAG Knowledge Base.

Automates everything excluded from GitHub:
  1. Python dependencies (numpy)
  2. llama.cpp llama-server runtime (auto-download official prebuilt zip on Windows/Linux, or Homebrew check on macOS)
  3. Local GGUF models (Qwen3-Embedding-0.6B-Q8_0 + Qwen3-4B-Instruct-2507-Q4_K_M via hf-mirror/hf with SHA256 check)
  4. Offline index integrity verification (knowledge.sqlite3, rag_index.npz, procedures.sqlite3)
"""
import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))


def step(msg):
    print(f"\n{'=' * 64}\n  {msg}\n{'=' * 64}", flush=True)


def install_python_deps(use_china_pypi=True):
    step("步骤 1/4：检查并安装 Python 依赖 (numpy)")
    try:
        import numpy  # noqa: F401
        print(f"✓ numpy 已安装 ({numpy.__version__})")
        return True
    except ImportError:
        pass
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")]
    if use_china_pypi:
        cmd += ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
    print("正在安装 numpy...")
    r = subprocess.run(cmd)
    if r.returncode != 0 and use_china_pypi:
        print("清华源失败，回退默认 PyPI 重试...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    if r.returncode != 0:
        print("! 自动安装 numpy 失败，请手动运行: pip install numpy")
        return False
    print("✓ Python 依赖安装完成。")
    return True


def _fetch_latest_llamacpp_assets():
    url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "gpu-arch-rag-setup/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("tag_name", "latest"), data.get("assets", [])


def _download_and_extract_runtime(asset_url: str, target_dir: Path, label: str):
    target_dir.mkdir(parents=True, exist_ok=True)
    # Try direct URL first, then domestic GitHub proxy mirror
    urls = [asset_url, f"https://ghfast.top/{asset_url}"]
    with tempfile.TemporaryDirectory(prefix="llama_rt_") as td:
        zpath = Path(td) / "runtime.zip"
        for u in urls:
            try:
                print(f"  正在下载 {label}: {u}")
                req = urllib.request.Request(u, headers={"User-Agent": "gpu-arch-rag-setup/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r, zpath.open("wb") as wf:
                    shutil.copyfileobj(r, wf)
                break
            except Exception as exc:
                print(f"  ! 下载失败 ({exc})，尝试备用线路...")
        else:
            return False

        with zipfile.ZipFile(zpath, "r") as zin:
            for member in zin.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                out_f = target_dir / fname
                with zin.open(member) as src_f, out_f.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                if sys.platform != "win32" and ("llama-" in fname or fname.endswith(".so")):
                    out_f.chmod(out_f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"  ✓ 已解压 {label} -> {target_dir}")
    return True


def setup_llama_runtime(want_vulkan=False):
    step("步骤 2/4：检查 / 安装 llama.cpp 推理运行时 (llama-server)")
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    cpu_exe = MODELS_DIR / "runtime" / exe_name
    vk_exe = MODELS_DIR / "runtime-vulkan" / exe_name

    if sys.platform == "darwin":
        found = cpu_exe.is_file() or Path("/opt/homebrew/bin/llama-server").is_file() or Path("/usr/local/bin/llama-server").is_file() or bool(shutil.which("llama-server"))
        if found:
            print("✓ 已检测到 macOS llama-server（Apple Silicon 自动启用 Metal GPU 加速）。")
            return True
        if shutil.which("brew"):
            print("正在通过 Homebrew 安装 llama.cpp...")
            r = subprocess.run(["brew", "install", "llama.cpp"])
            if r.returncode == 0:
                print("✓ brew install llama.cpp 完成。")
                return True
        print("! 未检测到 llama-server，请在终端手动运行: brew install llama.cpp")
        return False

    need_cpu = not cpu_exe.is_file() and not shutil.which("llama-server")
    need_vk = want_vulkan and sys.platform == "win32" and not vk_exe.is_file()
    if not need_cpu and not need_vk:
        print(f"✓ 推理运行时已就绪: {cpu_exe if cpu_exe.is_file() else shutil.which('llama-server')}")
        return True

    try:
        tag, assets = _fetch_latest_llamacpp_assets()
        print(f"  已查询到 llama.cpp 最新版本: {tag}")
    except Exception as exc:
        print(f"! 查询 llama.cpp Releases 失败 ({exc})。请手动前往 https://github.com/ggml-org/llama.cpp/releases 下载对应平台 zip 解压到 models/runtime/。")
        return False

    def pick_asset(keywords):
        for a in assets:
            nm = a.get("name", "").lower()
            if nm.endswith(".zip") and all(k in nm for k in keywords):
                return a.get("browser_download_url", "")
        return ""

    ok = True
    if need_cpu:
        if sys.platform == "win32":
            url = pick_asset(["bin-win-cpu-x64"]) or pick_asset(["win", "cpu", "x64"])
        else:
            url = pick_asset(["bin-ubuntu-x64"]) or pick_asset(["ubuntu", "x64"])
        if url:
            ok = _download_and_extract_runtime(url, MODELS_DIR / "runtime", "CPU runtime") and ok
        else:
            print("! 未匹配到 CPU 运行时资源包，请从 llama.cpp Releases 手动下载至 models/runtime/。")
            ok = False

    if need_vk:
        url_vk = pick_asset(["bin-win-vulkan-x64"]) or pick_asset(["win", "vulkan", "x64"])
        if url_vk:
            ok = _download_and_extract_runtime(url_vk, MODELS_DIR / "runtime-vulkan", "Windows Vulkan GPU runtime") and ok
        else:
            print("! 未匹配到 Vulkan 运行时资源包（不影响 CPU 模式正常使用）。")
    return ok


def setup_models(mirror, skip_4b, skip_embedding, yes):
    step("步骤 3/4：下载本地 GGUF 模型（不含在 GitHub 仓库中）")
    import download_models
    mirror_order = [mirror] + [m for m in ("hf-mirror", "hf") if m != mirror]
    targets = []
    if not skip_embedding:
        targets.append("embedding")
    if not skip_4b:
        targets.append("4b")
    if not targets:
        print("已跳过模型下载（仅使用在线 AI 路由或已有本地模型）。")
        return True
    ok = True
    for k in targets:
        if not download_models.download_one(k, mirror_order, verify_sha256=True):
            ok = False
    return ok


def verify_assets():
    step("步骤 4/4：核验知识库与索引文件完整性")
    data_dir = (ROOT / "data") if (ROOT / "data").is_dir() else ROOT
    required = [
        "knowledge.sqlite3",
        "rag_index.npz",
        "rag_index.meta.json",
        "rag_books.json",
        "procedures.sqlite3",
        "procedure_index.npz",
    ]
    missing = [f for f in required if not (data_dir / f).is_file()]
    if missing:
        print(f"! 缺少核心索引文件: {missing}")
        return False
    print("✓ 全部知识库与向量/流程索引文件完整！")
    print("\n现在可以启动知识库了：")
    print("  • 全平台通用入口: python run.py")
    if sys.platform == "win32":
        print("  • Windows 双击 : scripts\\windows\\start.bat (纯 CPU 用 start_cpu.bat)")
    elif sys.platform == "darwin":
        print("  • macOS 双击   : scripts/macos/start.command")
    else:
        print("  • Linux 运行   : ./scripts/linux/start.sh")
    return True


def main():
    p = argparse.ArgumentParser(description="一键配置 GPU 架构与编程 RAG 知识库运行环境（安装依赖、下载 llama-server 与模型）")
    p.add_argument("--mirror", choices=["hf-mirror", "hf"], default="hf-mirror", help="模型下载镜像源（默认 hf-mirror 国内镜像）")
    p.add_argument("--gpu", action="store_true", help="Windows 下额外下载 Vulkan GPU 加速运行时（AMD/NVIDIA/Intel 独显 ≥6GB 推荐）")
    p.add_argument("--skip-4b", action="store_true", help="跳过 2.33GB 离线 4B 模型（仅使用在线 DeepSeek/Codex/Antigravity 时适用）")
    p.add_argument("--skip-embedding", action="store_true", help="跳过 609MB 向量检索模型（不推荐，将退化为纯词法检索）")
    p.add_argument("--yes", "-y", action="store_true", help="非交互自动确认")
    args = p.parse_args()

    print("=" * 64)
    print("  GPU 架构与编程 · 离线混合 RAG 知识库 一键环境配置向导")
    print(f"  平台: {platform.system()} ({platform.machine()}) | 目录: {ROOT}")
    print("=" * 64)

    want_gpu = args.gpu
    skip_4b = args.skip_4b
    if not args.yes:
        if sys.platform == "win32" and not want_gpu:
            ans = input("\n是否为独立显卡下载 Windows Vulkan GPU 加速运行时？[y/N]: ").strip().lower()
            want_gpu = ans in ("y", "yes")
        if not skip_4b:
            ans2 = input("是否下载纯离线问答模型 Qwen3-4B (约 2.33 GB，纯离线必选；若只用在线 AI 可选 N)？[Y/n]: ").strip().lower()
            if ans2 in ("n", "no"):
                skip_4b = True

    install_python_deps(use_china_pypi=(args.mirror == "hf-mirror"))
    setup_llama_runtime(want_vulkan=want_gpu)
    setup_models(args.mirror, skip_4b, args.skip_embedding, args.yes)
    verify_assets()


if __name__ == "__main__":
    main()
