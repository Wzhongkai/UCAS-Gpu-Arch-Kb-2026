#!/usr/bin/env python3
"""Cross-platform local GGUF model downloader for GPU Architecture & CANN RAG Knowledge Base.

Downloads (with hf-mirror.com domestic mirror default, HuggingFace fallback, HTTP Range resume,
and exact byte-size + SHA256 verification):
  1. Qwen3-Embedding-0.6B-Q8_0.gguf (~609 MiB) -> models/embeddings/  (Hybrid RAG semantic search)
  2. Qwen3-4B-Instruct-2507-Q4_K_M.gguf (~2.33 GiB) -> models/        (Pure offline 8K QA model)
"""
import argparse
import hashlib
import os
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
MODELS_DIR = ROOT_DIR / "models"

MODELS_SPEC = {
    "embedding": {
        "label": "Qwen3-Embedding-0.6B (Q8_0 · 混合 RAG 向量检索 · 约 609 MiB)",
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "subdir": "embeddings",
        "repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "rev": "main",
        "size": 639150592,
        "sha256": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
    },
    "4b": {
        "label": "Qwen3-4B-Instruct-2507 (Q4_K_M · 8K 离线问答模型 · 约 2.33 GiB)",
        "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "subdir": "",
        "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "rev": "a06e946bb6b655725eafa393f4a9745d460374c9",
        "size": 2497281120,
        "sha256": "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    },
}

MIRRORS = {
    "hf-mirror": "https://hf-mirror.com",
    "hf": "https://huggingface.co",
}


def _url_for(spec, mirror_key):
    base = MIRRORS[mirror_key].rstrip("/")
    return f"{base}/{spec['repo']}/resolve/{spec['rev']}/{spec['filename']}"


def _dest_for(spec):
    return (MODELS_DIR / spec["subdir"] / spec["filename"]) if spec["subdir"] else (MODELS_DIR / spec["filename"])


def _fmt_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.2f} GiB"


def _sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(key, mirror_order, verify_sha256=True):
    spec = MODELS_SPEC[key]
    dest = _dest_for(spec)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.is_file() and dest.stat().st_size == spec["size"]:
        print(f"[已存在] {spec['filename']} ({_fmt_bytes(spec['size'])}) 大小匹配，跳过下载。")
        if verify_sha256:
            print("  正在校验 SHA256...")
            digest = _sha256_file(dest)
            if digest == spec["sha256"]:
                print("  ✓ SHA256 校验通过。")
                return True
            print(f"  ! SHA256 不一致 ({digest[:16]}...)，将重新下载。")
            dest.unlink(missing_ok=True)
        else:
            return True

    last_err = None
    for mirror in mirror_order:
        url = _url_for(spec, mirror)
        existing = part.stat().st_size if part.is_file() else 0
        if existing > spec["size"]:
            part.unlink(missing_ok=True)
            existing = 0

        print(f"\n[下载] {spec['label']}")
        print(f"  源地址: {url}")
        if existing > 0:
            print(f"  断点续传: 已有 {_fmt_bytes(existing)} / {_fmt_bytes(spec['size'])}")

        headers = {"User-Agent": "gpu-arch-rag-downloader/2.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                downloaded = existing
                t0 = time.monotonic()
                t_last = t0
                start_bytes = downloaded

                with part.open(mode) as out_f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - t_last >= 0.4 or downloaded >= spec["size"]:
                            elapsed = max(0.001, now - t0)
                            speed = (downloaded - start_bytes) / elapsed
                            pct = min(100.0, downloaded * 100.0 / spec["size"])
                            eta = int((spec["size"] - downloaded) / speed) if speed > 1 else 0
                            sys.stdout.write(
                                f"\r  进度: {pct:5.1f}%  {_fmt_bytes(downloaded)} / {_fmt_bytes(spec['size'])}"
                                f"  速度: {_fmt_bytes(speed)}/s  预计剩余: {eta}s   "
                            )
                            sys.stdout.flush()
                            t_last = now
                print()

            got_size = part.stat().st_size
            if got_size != spec["size"]:
                raise RuntimeError(f"下载大小不完整：实际 {got_size}，预期 {spec['size']}（可重试断点续传）")

            if verify_sha256:
                print("  正在校验 SHA256...")
                digest = _sha256_file(part)
                if digest != spec["sha256"]:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA256 校验失败：实际 {digest[:16]}...，预期 {spec['sha256'][:16]}...")
                print("  ✓ SHA256 校验通过。")

            os.replace(part, dest)
            print(f"  ✓ 已保存到: {dest}")
            return True
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            print(f"\n  ! 使用 {mirror} 下载失败: {exc}")

    print(f"[失败] {spec['filename']} 未能完成下载：{last_err}")
    return False


def main():
    parser = argparse.ArgumentParser(description="下载 GPU 架构知识库所需本地 GGUF 模型（支持国内镜像与断点续传）")
    parser.add_argument("--mirror", choices=["hf-mirror", "hf"], default=None, help="下载源：hf-mirror（国内镜像）或 hf（官方）")
    parser.add_argument("--only-4b", action="store_true", help="仅下载 Qwen3-4B 问答模型")
    parser.add_argument("--only-embedding", action="store_true", help="仅下载 Qwen3-Embedding-0.6B 向量模型")
    parser.add_argument("--yes", "-y", action="store_true", help="跳过交互确认直接下载")
    parser.add_argument("--no-sha256", action="store_true", help="跳过 SHA256 校验（仍校验精确字节大小）")
    args = parser.parse_args()

    targets = ["embedding", "4b"]
    if args.only_4b and not args.only_embedding:
        targets = ["4b"]
    elif args.only_embedding and not args.only_4b:
        targets = ["embedding"]

    print("=" * 68)
    print("  GPU 架构与编程 RAG 知识库 · 本机模型下载器（支持断点续传）")
    print(f"  运行平台: {platform.system()} ({platform.machine()})")
    print("=" * 68)
    for k in targets:
        sp = MODELS_SPEC[k]
        p = _dest_for(sp)
        ok = p.is_file() and p.stat().st_size == sp["size"]
        print(f"  • {sp['label']} -> {'[已就绪]' if ok else '[未下载]'}")

    mirror = args.mirror
    if not mirror:
        if args.yes:
            mirror = "hf-mirror"
        else:
            print("\n请选择下载源（失败时会自动回退到备用源）：")
            print("  [1] hf-mirror.com 国内镜像（推荐）")
            print("  [2] huggingface.co 官方源")
            print("  [0] 退出")
            try:
                m_ans = input("请输入选项 [默认 1]: ").strip() or "1"
            except EOFError:
                m_ans = "1"
            if m_ans == "0":
                return
            mirror = "hf" if m_ans == "2" else "hf-mirror"

    mirror_order = [mirror] + [m for m in ("hf-mirror", "hf") if m != mirror]
    all_ok = True
    for k in targets:
        if not download_one(k, mirror_order, verify_sha256=not args.no_sha256):
            all_ok = False
    if all_ok:
        print("\n✓ 所选本机模型已全部准备就绪！")
    else:
        print("\n! 部分模型未完成下载，可重新运行本脚本自动断点续传。")
        sys.exit(1)


if __name__ == "__main__":
    main()
