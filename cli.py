"""Headless command line (servers, scheduled retraining).

  python cli.py prepare --name medical-v1 --public medmcqa=5000 medquad=3000 \
                        --files my_qa.csv protocols.pdf --eval medmcqa medqa
  python cli.py train   --dataset medical-v1 --model Qwen/Qwen2.5-1.5B-Instruct --run med-qwen15
  python cli.py eval    --run med-qwen15
  python cli.py chat    --run med-qwen15
  python cli.py merge   --run med-qwen15
"""
import argparse
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless Windows cache warning

from pathlib import Path

from medtune.data import DEFAULT_SYSTEM_PROMPT, BuildConfig, build_dataset

HOME = Path(os.environ.get("MEDTUNE_HOME", Path(__file__).resolve().parent / "workspace"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--name", required=True)
    p.add_argument("--public", nargs="*", default=[], help="key=count, e.g. medmcqa=5000")
    p.add_argument("--files", nargs="*", default=[])
    p.add_argument("--eval", nargs="*", default=[], help="benchmarks to hold out: medmcqa medqa pubmedqa")
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--weight", type=int, default=3)
    p.add_argument("--no-scrub", action="store_true")
    p.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)

    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    t.add_argument("--run", required=True)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--seq-len", type=int, default=1024)
    t.add_argument("--no-4bit", action="store_true")

    for name in ("eval", "chat", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        if name == "eval":
            s.add_argument("--max", type=int, default=None)

    a = ap.parse_args()
    if a.cmd == "prepare":
        cfg = BuildConfig(public={k: int(v) for k, v in (x.split("=") for x in a.public)}, user_files=a.files,
                          eval_sources=a.eval, eval_per_source=a.eval_n, user_weight=a.weight,
                          scrub=not a.no_scrub, system_prompt=a.system or None)
        build_dataset(cfg, HOME / "datasets" / a.name)
    elif a.cmd == "train":
        from medtune.train import main as train_main
        run_dir = HOME / "runs" / a.run
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(dict(
            base_model=a.model, data_dir=str(HOME / "datasets" / a.dataset), load_4bit=not a.no_4bit,
            lora_r=a.rank, lora_alpha=a.rank * 2, learning_rate=a.lr, epochs=a.epochs, max_steps=a.max_steps,
            batch_size=a.batch, grad_accum=a.accum, max_seq_len=a.seq_len), indent=2))
        train_main(str(run_dir))
        print(json.loads((run_dir / "status.json").read_text())["message"])
    elif a.cmd == "eval":
        from medtune.evaluate import run_eval
        res = run_eval(HOME / "runs" / a.run, max_items=a.max)
        print(json.dumps({k: res[k] for k in ("base", "tuned") if k in res}, indent=2))
    elif a.cmd == "chat":
        from medtune.serve import ChatSession
        s = ChatSession(HOME / "runs" / a.run)
        hist = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        while True:
            q = input("\nyou> ").strip()
            if q in ("", "exit", "quit"):
                break
            hist.append({"role": "user", "content": q})
            r = s.generate(hist)
            hist.append({"role": "assistant", "content": r})
            print(f"\nmodel> {r}")
    elif a.cmd == "merge":
        from medtune.serve import merge_and_save
        print(merge_and_save(HOME / "runs" / a.run))


if __name__ == "__main__":
    main()
