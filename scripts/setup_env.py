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
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

# Verified official ggml-org/llama.cpp prebuilt tag containing win-cpu-x64.zip, win-vulkan-x64.zip, ubuntu-x64.tar.gz, macos-arm64.tar.gz
FALLBACK_LLAMA_TAG = "b13640"


def step(msg):
    print(f"\n{'=' * 64}\n  {msg}\n{'=' * 64}", flush=True)


def _venv_python() -> Path:
    return (ROOT / ".venv" / "Scripts" / "python.exe") if sys.platform == "win32" else (ROOT / ".venv" / "bin" / "python")


def _try_pip_install(py_exe: str, req_file: Path, use_china_pypi=True, extra_flags=()):
    def run_pip(index_args):
        cmd = [py_exe, "-m", "pip", "install", *extra_flags, "-r", str(req_file), *index_args]
        return subprocess.run(cmd, text=True, capture_output=True)

    r = run_pip(["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]) if use_china_pypi else run_pip([])
    if r.returncode == 0:
        return True, ""
    err = (r.stderr or "") + "\n" + (r.stdout or "")
    if "externally-managed-environment" in err:
        return False, "pep668"
    if use_china_pypi:
        print("  清华源失败，回退默认 PyPI 重试...")
        r2 = run_pip([])
        if r2.returncode == 0:
            return True, ""
        err2 = (r2.stderr or "") + "\n" + (r2.stdout or "")
        return False, ("pep668" if "externally-managed-environment" in err2 else err2)
    return False, err


def install_python_deps(use_china_pypi=True):
    step("步骤 1/4：检查并安装 Python 依赖 (numpy)")
    vpy = _venv_python()
    if vpy.is_file() and subprocess.call([str(vpy), "-c", "import numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        print(f"✓ 仓库虚拟环境 .venv 已就绪 ({vpy})")
        return True
    try:
        import numpy  # noqa: F401
        print(f"✓ numpy 已安装 ({numpy.__version__})")
        return True
    except ImportError:
        pass

    req_file = ROOT / "requirements.txt"
    print("正在安装 numpy...")
    ok, reason = _try_pip_install(sys.executable, req_file, use_china_pypi=use_china_pypi)
    if ok:
        print("✓ Python 依赖安装完成。")
        return True

    if reason == "pep668":
        print("  检测到系统 Python 受 PEP 668 保护（Ubuntu/Debian/Homebrew），自动创建本地 .venv 虚拟环境...")
        r_venv = subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], text=True, capture_output=True)
        if r_venv.returncode == 0 and vpy.is_file():
            ok2, _ = _try_pip_install(str(vpy), req_file, use_china_pypi=use_china_pypi)
            if ok2:
                print(f"✓ 已在本地虚拟环境 .venv 中安装 numpy（后续 python run.py 会自动使用）。")
                return True
        shutil.rmtree(ROOT / ".venv", ignore_errors=True)
        print("  本地 venv 不可用，改用 --break-system-packages 安装...")
        ok3, _ = _try_pip_install(sys.executable, req_file, use_china_pypi=use_china_pypi, extra_flags=("--break-system-packages",))
        if ok3:
            print("✓ Python 依赖安装完成（--break-system-packages）。")
            return True

    print("! 自动安装 numpy 失败，请手动运行: pip install --break-system-packages numpy  或创建 venv 后安装。")
    return False


def _fetch_latest_llamacpp_tag():
    """Find newest ggml-org/llama.cpp bXXXX prebuilt release tag without failing on unauthenticated API rate limits."""
    headers = {"User-Agent": "gpu-arch-rag-setup/2.0"}
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    try:
        url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        for rel in releases:
            tag = rel.get("tag_name", "")
            assets = rel.get("assets") or []
            if tag.startswith("b") and any("bin-win-cpu-x64" in a.get("name", "") for a in assets):
                return tag, assets
    except Exception as exc:
        print(f"  ! GitHub API 查询受限或超时 ({exc})，自动回退使用已验证版本 {FALLBACK_LLAMA_TAG}。")
    return FALLBACK_LLAMA_TAG, []


def _extract_archive(archive_path: Path, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    name_lo = archive_path.name.lower()
    if name_lo.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zin:
            for member in zin.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname:
                    continue
                out_f = target_dir / fname
                with zin.open(member) as src_f, out_f.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                if sys.platform != "win32" and ("llama-" in fname or ".so" in fname):
                    out_f.chmod(out_f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    else:
        with tarfile.open(archive_path, "r:*") as tin:
            members = tin.getmembers()
            symlinks = []
            for member in members:
                fname = Path(member.name).name
                if not fname or member.isdir():
                    continue
                out_f = target_dir / fname
                if member.issym():
                    symlinks.append((out_f, Path(member.linkname).name))
                elif member.isfile():
                    src_f = tin.extractfile(member)
                    if src_f is not None:
                        if out_f.is_symlink():
                            out_f.unlink()
                        with src_f, out_f.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        if "llama-" in fname or ".so" in fname or ".dylib" in fname:
                            try:
                                out_f.chmod(out_f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                            except OSError:
                                pass
            for out_f, link_target in symlinks:
                try:
                    if out_f.exists() or out_f.is_symlink():
                        out_f.unlink()
                    os.symlink(link_target, out_f)
                except OSError:
                    src_target = target_dir / link_target
                    if src_target.is_file():
                        shutil.copy2(src_target, out_f)


def _download_and_extract_runtime(asset_url: str, target_dir: Path, label: str):
    target_dir.mkdir(parents=True, exist_ok=True)
    fname = asset_url.rsplit("/", 1)[-1]
    urls = [asset_url, f"https://ghfast.top/{asset_url}", f"https://gh-proxy.com/{asset_url}"]
    with tempfile.TemporaryDirectory(prefix="llama_rt_") as td:
        apath = Path(td) / fname
        for u in urls:
            try:
                print(f"  正在下载 {label}: {u}")
                req = urllib.request.Request(u, headers={"User-Agent": "gpu-arch-rag-setup/2.0"})
                with urllib.request.urlopen(req, timeout=180) as r, apath.open("wb") as wf:
                    shutil.copyfileobj(r, wf)
                if apath.stat().st_size > 1_000_000:
                    break
                print("  ! 下载文件异常偏小，尝试备用线路...")
            except Exception as exc:
                print(f"  ! 下载失败 ({exc})，尝试备用线路...")
        else:
            return False

        _extract_archive(apath, target_dir)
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

    tag, assets = _fetch_latest_llamacpp_tag()
    print(f"  选用 llama.cpp 发布版本: {tag}")

    def pick_url(keywords, default_filename):
        for a in assets:
            nm = a.get("name", "").lower()
            if (nm.endswith(".zip") or nm.endswith(".tar.gz")) and all(k in nm for k in keywords):
                return a.get("browser_download_url", "")
        return f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{default_filename}"

    ok = True
    if need_cpu:
        if sys.platform == "win32":
            url = pick_url(["bin-win-cpu-x64"], f"llama-{tag}-bin-win-cpu-x64.zip")
        else:
            url = pick_url(["bin-ubuntu-x64"], f"llama-{tag}-bin-ubuntu-x64.tar.gz")
        ok = _download_and_extract_runtime(url, MODELS_DIR / "runtime", "CPU runtime") and ok

    if need_vk:
        url_vk = pick_url(["bin-win-vulkan-x64"], f"llama-{tag}-bin-win-vulkan-x64.zip")
        if not _download_and_extract_runtime(url_vk, MODELS_DIR / "runtime-vulkan", "Windows Vulkan GPU runtime"):
            print("! Vulkan 运行时下载失败（不影响 CPU 模式正常使用）。")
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
