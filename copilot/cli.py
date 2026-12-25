"""Interactive CLI:  python -m copilot.cli --role east
Roles: east | west | analyst
"""
from __future__ import annotations

import argparse

from .agent import ClaimsCopilot

ROLE_ALIASES = {
    "east": "CLAIMS_ADJUSTER_EAST",
    "west": "CLAIMS_ADJUSTER_WEST",
    "analyst": "CLAIMS_ANALYST",
    "auditor": "CLAIMS_AUDITOR",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=ROLE_ALIASES, default="east")
    p.add_argument("--user", default="demo.user")
    p.add_argument("--debug", action="store_true", help="show tools, flags and tokens")
    p.add_argument("question", nargs="*", help="one-shot question (omit for interactive mode)")
    args = p.parse_args()

    role = ROLE_ALIASES[args.role]
    bot = ClaimsCopilot()
    try:
        def run(q: str) -> None:
            r = bot.ask(q, user=args.user, role=role)
            print(f"\n{r.answer}\n")
            if args.debug:
                print(f"[tools={r.tools_called} flags={r.flags} latency={r.latency_s}s "
                      f"tokens={r.input_tokens}/{r.output_tokens} id={r.request_id}]\n")

        if args.question:
            run(" ".join(args.question))
        else:
            print(f"Claims copilot ({role}). Ctrl+C or empty line to exit.")
            while True:
                q = input("> ").strip()
                if not q:
                    break
                run(q)
    except KeyboardInterrupt:
        pass
    finally:
        bot.close()


if __name__ == "__main__":
    main()
