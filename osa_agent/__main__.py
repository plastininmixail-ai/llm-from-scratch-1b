"""
CLI osa_agent.

    python -m osa_agent "Посчитай 2+2"
    python -m osa_agent --tools
"""
import argparse
import json
import sys

from . import Agent, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="osa_agent")
    ap.add_argument("message", nargs="?", help="запрос к агенту")
    ap.add_argument("--model", default=None, help="модель (Ollama)")
    ap.add_argument("--backend", default=None, choices=["ollama", "openai"])
    ap.add_argument("--session", default="cli")
    ap.add_argument("--tools", action="store_true",
                    help="показать зарегистрированные инструменты")
    ap.add_argument("--json", action="store_true",
                    help="вывести результат в JSON")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.model:
        cfg.backend.model = args.model
    if args.backend:
        cfg.backend.kind = args.backend
    agent = Agent(cfg, session=args.session)

    if args.tools:
        print(json.dumps(agent.schemas(), ensure_ascii=False, indent=2))
        return 0

    if not args.message:
        ap.print_help()
        return 2

    res = agent.run(args.message)
    if args.json:
        print(res.to_json())
    else:
        print(res.final_text or f"[{res.stop_reason}]")
        if res.tool_calls:
            print(f"\n--- вызовы инструментов ({len(res.tool_calls)}) ---",
                  file=sys.stderr)
            for tc in res.tool_calls:
                print(f"  {tc['step']}. {tc['tool']} "
                      f"ok={tc['ok']} {tc['duration_ms']}мс",
                      file=sys.stderr)
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
