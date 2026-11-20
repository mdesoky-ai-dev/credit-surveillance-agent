"""One-off check: which model endpoints does this workspace serve?

Run from the project root:
    python -m scripts.list_models
"""

from __future__ import annotations

from src.db import get_client


def main() -> None:
    w = get_client()
    endpoints = sorted(w.serving_endpoints.list(), key=lambda e: (e.task or "", e.name or ""))
    print(f"{'task':<22}{'ready':<12}name")
    for e in endpoints:
        ready = e.state.ready.value if e.state and e.state.ready else "-"
        print(f"{(e.task or '-'):<22}{ready:<12}{e.name}")
    chat = [e.name for e in endpoints if e.task and "chat" in e.task]
    print(f"\nChat models available: {len(chat)}")
    for name in chat:
        print(f"  {name}")


if __name__ == "__main__":
    main()
