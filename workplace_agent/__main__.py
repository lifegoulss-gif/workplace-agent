"""python -m workplace_agent [demo|chat|serve]"""
import sys

from .agent import WorkplaceAgent, run_cli

DEMO = [
    ("E100", "Book a room for 6 tomorrow at 10am with VC and order 2 webcams at 300 AED each from TechSource"),
    ("E100", "Can I fly business class to Mumbai?"),
    ("E100", "Plan a trip to London on 15 Feb for 2 nights in business class"),
    ("E100", "order 3 laptops at 4500 AED each from Dell Direct"),
    ("E100", "approve {id}"),
    ("E200", "What's waiting for me?"),
    ("E200", "approve {id}"),
    ("F001", "approve {id}"),
    ("E100", "What is the parental leave policy?"),
]


def demo() -> None:
    from .core.directory import EMPLOYEES
    ag, rid = WorkplaceAgent(), None
    for who, msg in DEMO:
        msg = msg.format(id=rid)
        r = ag.handle(who, msg)
        if "laptops" in msg:
            rid = next(a.detail["request"] for a in r.actions if a.detail.get("request"))
        print(f"\n\033[1m{EMPLOYEES[who].name} ({who})\033[0m: {msg}\n{r.text}")
        if r.flags:
            print(f"  ⚑ {', '.join(r.flags)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "serve":
        import uvicorn
        uvicorn.run("workplace_agent.api:app", port=8000)
    elif cmd == "chat":
        run_cli()
    else:
        demo()
