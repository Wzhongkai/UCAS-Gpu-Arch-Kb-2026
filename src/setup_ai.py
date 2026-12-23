#!/usr/bin/env python3
"""Cross-platform AI initialization & configuration script (Windows / macOS / Linux).

Supports interactive wizard and non-interactive CLI flags:
  - Tier 1 (exclusive choice): Antigravity CLI (agy) OR OpenAI Codex CLI (codex) OR none
  - Tier 2 (optional): DeepSeek API key & model
  - Tier 3 (offline fallback): Local Qwen3 4B (8K, recommended) OR Qwen3 8B
"""
import argparse
import getpass
import json
import platform
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import antigravity_client
import codex_client
import engine
import providers
import token_store


def _print_header():
    sys_name = f"{platform.system()} ({platform.machine()})"
    print("=" * 64)
    print("  GPU 架构与编程知识库 · AI 模型与 CLI 初始化配置脚本")
    print(f"  运行平台: {sys_name}")
    print(f"  项目目录: {ROOT_DIR}")
    print("=" * 64)


def _detect_env(check_auth=True):
    agy_path = antigravity_client.find_cli()
    cdx_path = codex_client.find_cli()
    llama_path = engine.find_llama_server()

    agy_ok, agy_msg = (False, "未安装")
    if agy_path:
        agy_ok, agy_msg = antigravity_client.auth_status(timeout=6) if check_auth else (True, "已安装")

    cdx_ok, cdx_msg = (False, "未安装")
    if cdx_path:
        cdx_ok, cdx_msg = codex_client.auth_status(timeout=6) if check_auth else (True, "已安装")

    print("\n[环境检测]")
    print(f"  • Antigravity CLI (agy):   {'已安装 -> ' + agy_path if agy_path else '未检测到'} | 登录: {agy_msg}")
    print(f"  • OpenAI Codex CLI (codex): {'已安装 -> ' + cdx_path if cdx_path else '未检测到'} | 登录: {cdx_msg}")
    print(f"  • 本机推理引擎 llama-server: {str(llama_path) if llama_path else '未检测到（Mac 可运行 brew install llama.cpp）'}")
    print(f"  • 本机兜底权重 Qwen3 4B (8K): {'已就绪' if engine.has_model('4B') else '未下载（如需离线兜底，运行 下载本机模型 脚本）'}")
    return dict(agy_path=agy_path, agy_ok=agy_ok, cdx_path=cdx_path, cdx_ok=cdx_ok, llama_path=llama_path)


def _print_current():
    providers.load_settings()
    info = providers.current().public(check_auth=False)
    order = " → ".join(info["priority"])
    print("\n[当前配置]")
    print(f"  • 生效链路: {order}")
    print(f"  • 首选 CLI (二选一): {info['cliProvider']}")
    if info["cliProvider"] == "antigravity":
        a = info["antigravity"]
        print(f"    - agy 模型: {a['model'] or '(默认)'} | 推理强度: {a['effort'] or '(默认)'}")
    elif info["cliProvider"] == "codex":
        c = info["codex"]
        print(f"    - codex 模型: {c['model'] or '(默认)'} | 推理强度: {c['effort'] or '(默认)'}")
    ds = info["deepseek"]
    print(f"  • 备用 DeepSeek: {'已启用 (' + ds['model'] + ')' if ds['enabled'] else ('已保存未启用' if ds['saved'] else '未配置')}")
    print(f"  • 本机兜底模型: Qwen3 {engine.size} (8K 上下文)")


def _ask(prompt, default=""):
    suffix = f" [默认: {default}]" if default else ""
    try:
        ans = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default
    return ans if ans else default


def _interactive(args):
    _print_header()
    env = _detect_env(check_auth=True)
    _print_current()

    # Step 1: Tier 1 CLI (二选一)
    print("\n--- 第 1 步：选择首选本机 CLI 工具（Antigravity / Codex 二选一）---")
    print("  [1] Antigravity CLI (agy)      —— 共享本机反重力登录态（Gemini 4 系列）")
    print("  [2] OpenAI Codex CLI (codex)   —— 共享本机 codex login / OPENAI_API_KEY（GPT-5 / Codex / o 系列）")
    print("  [3] 不使用 CLI                 —— 仅使用 DeepSeek 或本机离线模型")

    cur_cli = providers.current().cli_provider
    default_idx = "2" if cur_cli == "codex" else ("3" if cur_cli == "none" else "1")
    if cur_cli == "antigravity" and not env["agy_path"] and env["cdx_path"]:
        default_idx = "2"

    pick = _ask("请选择 1 / 2 / 3", default_idx)
    if pick == "1":
        cur_m = providers.current().agy_model or providers.AGY_DEFAULT_MODEL
        cur_e = providers.current().agy_effort
        live_models = []
        if env["agy_path"]:
            try:
                live_models = antigravity_client.list_models_detailed(timeout=15)
            except Exception as exc:
                print(f"  [提示] 动态获取 agy 模型列表失败（{exc}），仍可手动输入模型名或留空跟随默认。")
        if live_models:
            print("  本机 agy 动态获取到的可用模型（可输入序号选择，也可直接输入/修改任意模型名，输入 - 留空跟随默认）：")
            for idx, item in enumerate(live_models, 1):
                lbl = f" ({item['label']})" if item["label"] != item["id"] else ""
                print(f"    [{idx:2d}] {item['id']}{lbl}")
        else:
            print("  可留空跟随账号默认，或手动输入任意 agy 支持的模型名称（输入 - 清空）。")
        raw_model = _ask("  Antigravity 模型名称（序号或名称）", cur_m)
        if raw_model == "-":
            model = ""
        elif raw_model.isdigit() and 1 <= int(raw_model) <= len(live_models):
            model = live_models[int(raw_model) - 1]["id"]
        else:
            model = raw_model
        effort = _ask("  推理强度 (留空默认 / low / medium / high / xhigh / max)", cur_e)
        if effort not in antigravity_client.EFFORT_LEVELS:
            print("  [提示] 无效强度，使用默认。")
            effort = ""
        providers.configure(dict(provider="antigravity", enabled=True, model=model, effort=effort))
        print("  ✓ 已将首选 CLI 设为 Antigravity (agy)，Codex 已自动关闭。")
        if env["agy_path"] and _ask("  是否立即测试 Antigravity 连接？(y/N)", "N").lower() == "y":
            try:
                reply = providers.test_antigravity(dict(enabled=True, model=model, effort=effort))
                print(f"  ✓ 测试成功，模型返回: {reply}")
            except Exception as exc:
                print(f"  ! 测试未通过: {exc}")
    elif pick == "2":
        cur_m = providers.current().codex_model or providers.CODEX_DEFAULT_MODEL
        cur_e = providers.current().codex_effort
        print("  推荐模型: 6.2sol（默认）, gpt-5.3-codex, gpt-5.2-codex, o4-mini（输入 - 清空跟随 codex 默认配置）")
        model = _ask("  Codex 模型名称", cur_m)
        if model == "-":
            model = ""
        effort = _ask("  推理强度 (留空默认 / low / medium / high / xhigh)", cur_e)
        if effort not in codex_client.EFFORT_LEVELS:
            print("  [提示] 无效强度，使用默认。")
            effort = ""
        providers.configure(dict(provider="codex", enabled=True, model=model, effort=effort))
        print("  ✓ 已将首选 CLI 设为 OpenAI Codex (codex)，Antigravity 已自动关闭。")
        if env["cdx_path"] and _ask("  是否立即测试 Codex 连接？(y/N)", "N").lower() == "y":
            try:
                reply = providers.test_codex(dict(enabled=True, model=model, effort=effort))
                print(f"  ✓ 测试成功，模型返回: {reply}")
            except Exception as exc:
                print(f"  ! 测试未通过: {exc}")
    else:
        providers.configure(dict(provider="cli", choice="none"))
        print("  ✓ 已关闭首选 CLI，后续将按 DeepSeek → 本机模型顺序解答。")

    # Step 2: Optional DeepSeek
    print("\n--- 第 2 步：配置备用在线 DeepSeek（可选，直接回车跳过）---")
    ds_action = _ask("  是否配置 DeepSeek？(y=配置 / d=停用并清除密钥 / N=保持不变)", "N").lower()
    if ds_action == "d":
        providers.clear("deepseek")
        print("  ✓ 已清除 DeepSeek 配置与密钥。")
    elif ds_action == "y":
        ds_model = _ask("  DeepSeek 模型名称", providers.current().model or providers.DEFAULT_MODEL)
        try:
            ds_key = getpass.getpass("  DeepSeek API Key（输入不回显，留空复用已保存）: ").strip()
        except (EOFError, OSError):
            ds_key = _ask("  DeepSeek API Key（留空复用已保存）", "")
        try:
            providers.configure(dict(
                provider="deepseek",
                enabled=True,
                model=ds_model,
                key=ds_key,
                consent=True,
                saveKey=True,
            ))
            print("  ✓ DeepSeek 备用设置已保存。")
        except Exception as exc:
            print(f"  ! DeepSeek 配置失败: {exc}")

    # Step 3: Local Qwen3 4B (8K) fallback status
    print("\n--- 第 3 步：本机离线兜底模型（固定使用 Qwen3 4B · 8K 上下文）---")
    try:
        engine.choice.parent.mkdir(parents=True, exist_ok=True)
        engine.choice.write_text("4B", encoding="utf8")
    except OSError:
        pass
    if engine.has_model("4B"):
        print("  ✓ 本机 Qwen3 4B（8K）权重已就绪。")
    else:
        print("  [提示] 尚未下载本机 Qwen3 4B 权重（约 2.33 GiB）；仅用 agy / codex / DeepSeek 无需下载。")
        print("        如需离线兜底，请运行 下载本机模型.bat（Windows）或 下载本机模型_Mac.command（macOS）。")

    _print_current()
    print("\n配置已保存到:", providers.pref_file())
    print("本机模型设置:", engine.choice)
    print("现在可运行启动脚本打开知识库（Windows: 启动知识库.bat / macOS: 启动知识库_Mac.command）。")


def _non_interactive(args):
    providers.load_settings()
    if args.cli:
        choice = {"agy": "antigravity", "antigravity": "antigravity", "codex": "codex", "none": "none"}[args.cli]
        if choice == "none":
            providers.configure(dict(provider="cli", choice="none"))
        elif choice == "antigravity":
            payload = dict(provider="antigravity", enabled=True)
            if args.cli_model is not None:
                payload["model"] = args.cli_model
            if args.cli_effort is not None:
                payload["effort"] = args.cli_effort
            providers.configure(payload)
        elif choice == "codex":
            payload = dict(provider="codex", enabled=True)
            if args.cli_model is not None:
                payload["model"] = args.cli_model
            if args.cli_effort is not None:
                payload["effort"] = args.cli_effort
            providers.configure(payload)

    if args.clear_deepseek:
        providers.clear("deepseek")
    elif args.deepseek_key is not None or args.deepseek_model is not None:
        providers.configure(dict(
            provider="deepseek",
            enabled=True,
            model=args.deepseek_model or providers.current().model or providers.DEFAULT_MODEL,
            key=args.deepseek_key or "",
            consent=True,
            saveKey=True,
        ))

    if args.local:
        engine.select(args.local)

    if args.test:
        conf = providers.current()
        if conf.cli_provider == "antigravity":
            reply = providers.test_antigravity(dict(enabled=True, model=conf.agy_model, effort=conf.agy_effort))
            print(f"[测试通过] Antigravity 返回: {reply}")
        elif conf.cli_provider == "codex":
            reply = providers.test_codex(dict(enabled=True, model=conf.codex_model, effort=conf.codex_effort))
            print(f"[测试通过] Codex 返回: {reply}")
        else:
            print("[提示] 当前未启用任何 CLI，跳过 CLI 连通性测试。")

    if args.json:
        print(json.dumps(providers.current().public(check_auth=args.status), ensure_ascii=False, indent=2))
    else:
        _print_current()


def main():
    parser = argparse.ArgumentParser(
        description="GPU 架构与编程知识库 AI 配置与初始化脚本（支持 Antigravity / Codex 二选一）"
    )
    parser.add_argument("--cli", choices=["agy", "antigravity", "codex", "none"], help="首选 CLI 工具（二选一，或 none 关闭）")
    parser.add_argument("--cli-model", default=None, help="指定 CLI 模型名（传空字符串表示跟随默认）")
    parser.add_argument("--cli-effort", default=None, help="指定 CLI 推理强度（low/medium/high/xhigh 或空）")
    parser.add_argument("--deepseek-key", default=None, help="配置并保存备用 DeepSeek API Key")
    parser.add_argument("--deepseek-model", default=None, help="指定 DeepSeek 模型名（默认 deepseek-flash）")
    parser.add_argument("--clear-deepseek", action="store_true", help="停用并清除已保存的 DeepSeek 密钥")
    parser.add_argument("--local", choices=["4B", "8B"], help="选择本机离线兜底模型（4B 或 8B）")
    parser.add_argument("--status", action="store_true", help="仅检测环境与当前配置状态")
    parser.add_argument("--test", action="store_true", help="测试当前所选 CLI 连通性")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出当前配置")
    args = parser.parse_args()

    has_flags = any([
        args.cli is not None,
        args.cli_model is not None,
        args.cli_effort is not None,
        args.deepseek_key is not None,
        args.deepseek_model is not None,
        args.clear_deepseek,
        args.local is not None,
        args.status,
        args.test,
        args.json,
    ])
    if args.status and not any([args.cli, args.local, args.deepseek_key, args.clear_deepseek]):
        providers.load_settings()
        if args.json:
            print(json.dumps(providers.current().public(check_auth=True), ensure_ascii=False, indent=2))
        else:
            _print_header()
            _detect_env(check_auth=True)
            _print_current()
        return

    if has_flags:
        _non_interactive(args)
    else:
        _interactive(args)


if __name__ == "__main__":
    main()
