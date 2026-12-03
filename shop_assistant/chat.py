"""Interactive natural-language entry point for the local shop demo."""

import argparse
import json
from pathlib import Path

from .dialogue import Dialogue
from .providers import ModelError, from_env


def main():
    parser = argparse.ArgumentParser(description="以自然语言询问门店经营问题")
    parser.add_argument("--scenario", choices=["A", "B", "C", "D", "T2"], default="A")
    parser.add_argument("--timeout-once", action="store_true", help="首次明细查询注入一次超时")
    parser.add_argument("--output", type=Path, help="保存对话及本轮证据 JSON")
    args = parser.parse_args()
    provider = from_env()
    faults = {"funnel_and_supply": "timeout"} if args.timeout_once else None
    conversation = Dialogue(provider, args.scenario, faults=faults)
    history = []
    print(f"街角咖啡 · 模拟经营数据 · 模型 {provider.label}")
    print("输入经营问题。:scenario B 切换样本重查，:trace 查看本轮记录，:quit 退出。")
    while True:
        try:
            message = input("店主 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == ":quit":
            break
        if message == ":trace":
            print(json.dumps(conversation.transcript(), ensure_ascii=False, indent=2))
            continue
        try:
            if message.startswith(":scenario "):
                previous = conversation
                conversation, reply = previous.reanalyse(message.split()[-1])
                history.append(previous.transcript())
            else:
                reply = conversation.send(message)
            print("助手 >", reply["text"])
        except (ModelError, ValueError) as exc:
            print("本轮未完成：", exc)
        if args.output:
            args.output.write_text(json.dumps(history + [conversation.transcript()], ensure_ascii=False,
                                              indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
