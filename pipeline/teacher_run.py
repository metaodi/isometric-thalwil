"""Phase 2 – the teacher run: draw every frame of a selection, check, retry.

    python pipeline/teacher_run.py --selection train_v1 [--workers 4] [--retries 3]
        [--max-usd 40] [--model gpt-image-2.6-sunburst] [--dry-run]

(run with `uv run --env-file .env python …` for the API key)

* For each frame of out/selections/<name>.json (train and holdout): send the teacher
  input (model_input.render_to_input + teacher prompt, as stylize.py --prompt teacher),
  check the drawing (checks.py), and redraw up to --retries times until it passes.
  Attempt k is saved as <frame>/teacher/<model>_t<k>.png; an accepted drawing is also
  saved with its shift undone as <frame>/teacher/aligned/<model>_t<k>.png.
* <frame>/teacher/status.json records every attempt (file, failed checks, metrics) and
  the accepted file. The run is resumable: frames that are accepted or have used all
  attempts are skipped, so a stopped run continues where it was.
* --workers calls run in parallel (threads). Rate-limit / server errors (429, 5xx) are
  retried with back-off and do not count as attempts.
* Spending cap (stylize.Budget): before each call its estimate is reserved; the real
  cost (from the token usage and config prices) is charged when it returns. Every call
  goes to out/runs.jsonl.
* --recheck: judge the attempts already drawn again with the current thresholds (no
  calls; the first passing attempt becomes the accepted one). Use it after changing
  the checks, before resuming.
* At the end: out/selections/<name>_teacher.json (one row per frame) and a summary.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from checks import RenderData, check_drawing, load_drawing, thresholds  # noqa: E402
from common import load_config, write_json  # noqa: E402
from select_frames import frame_dir, frame_label, load_selection  # noqa: E402
from stylize import (  # noqa: E402
    Budget,
    build_request,
    est_call_usd,
    openai_cost,
    openai_edit,
    openai_models,
    resolve,
)

TRANSIENT = (" 429", " 500", " 502", " 503", " 504", "timed out", "Connection")
# no point in retrying or going on: the account is out of credit or the key is wrong
FATAL = ("insufficient_quota", "credit_balance_exhausted", " 401")


def drawn(status: dict | None) -> list[dict]:
    """Attempts that produced a drawing; calls that failed (API errors) don't count."""
    return [a for a in (status or {}).get("attempts", []) if "file" in a]


def frame_state(status: dict | None, retries: int) -> str:
    """'accepted', 'failed' (all attempts used), or 'todo'."""
    if not status:
        return "todo"
    if status.get("accepted"):
        return "accepted"
    if len(drawn(status)) >= retries:
        return "failed"
    return "todo"


def recheck_status(d: Path, st: dict, th: dict) -> dict:
    """Judge every drawn attempt again; the first that passes becomes the accepted one."""
    tdir = d / "teacher"
    rd = RenderData(d, th)
    size = rd.rgb.shape[1::-1]
    st.pop("accepted", None)
    for att in st.get("attempts", []):
        if "file" not in att:
            continue
        res, aligned = check_drawing(rd, load_drawing(tdir / att["file"], size), th)
        att.update(fails=res["fails"], metrics=res)
        if res["accepted"] and not st.get("accepted"):
            (tdir / "aligned").mkdir(exist_ok=True)
            Image.fromarray(np.asarray(aligned)).save(tdir / "aligned" / att["file"])
            st["accepted"] = att["file"]
    write_json(tdir / "status.json", st)
    return st


class SharedBudget(Budget):
    """Budget for several threads: reserve the estimate before a call, settle after."""

    def __init__(self, max_usd: float):
        super().__init__(max_usd)
        self.lock = threading.Lock()

    def reserve(self, est_usd: float) -> bool:
        with self.lock:
            if not self.allows(est_usd):
                return False
            self.spent += est_usd
            return True

    def settle(self, cost_usd: float | None, est_usd: float) -> float:
        with self.lock:
            c = est_usd if cost_usd is None else float(cost_usd)
            self.spent += c - est_usd
            return c


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--selection", required=True)
    ap.add_argument("--model", help="default: first available of stylize.models.openai.prefer")
    ap.add_argument("--retries", type=int, default=3, help="attempts per frame")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, help="hard cap (default config budget)")
    ap.add_argument("--projection", default="dimetric")
    ap.add_argument("--only-split", choices=["train", "holdout"])
    ap.add_argument("--limit", type=int, help="only the first N frames still to do")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--recheck", action="store_true", help="re-judge drawn attempts first")
    args = ap.parse_args()
    cfg = load_config()
    sc, th = cfg["stylize"], thresholds(cfg)
    out_root = cfg["paths"]["out"]
    log_path = out_root / "runs.jsonl"
    log_lock = threading.Lock()

    frames = load_selection(out_root, args.selection)
    if args.only_split:
        frames = [fr for fr in frames if fr.get("split") == args.only_split]
    todo, done = [], {"accepted": 0, "failed": 0}
    for fr in frames:
        d = frame_dir(out_root, fr, args.projection)
        st_path = d / "teacher" / "status.json"
        st = json.loads(st_path.read_text()) if st_path.exists() else None
        if st and args.recheck:
            before = st.get("accepted")
            st = recheck_status(d, st, th)
            if st.get("accepted") != before:
                print(f"  recheck {frame_label(d)}: {before} -> {st.get('accepted')}")
        state = frame_state(st, args.retries)
        if state == "todo":
            todo.append((fr, d, st))
        else:
            done[state] += 1
    if args.limit:
        todo = todo[: args.limit]

    mcfg = sc["models"]["openai"]
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("no OPENAI_API_KEY (run with uv run --env-file .env ...)")
    model = resolve(
        openai_models(key), {**mcfg, "model": args.model or mcfg.get("model")}, "openai"
    )
    est = est_call_usd(mcfg, model)
    budget = SharedBudget(
        args.max_usd if args.max_usd is not None else sc["budget"]["max_usd_per_run"]
    )
    worst = sum(args.retries - len(drawn(st)) for _, _, st in todo) * est
    print(
        f"{len(frames)} frames ({done['accepted']} accepted, {done['failed']} failed earlier), "
        f"{len(todo)} to draw with {model}, {args.workers} workers"
    )
    print(
        f"  first attempts ~${len(todo) * est:.2f}, all {args.retries} attempts at most "
        f"~${worst:.2f}; cap ${budget.max_usd:.2f}"
    )
    if args.dry_run or not todo:
        return

    req_args = SimpleNamespace(
        prompt="teacher", style=None, input_scale=sc.get("teacher_input_scale", 1.0)
    )
    stop = threading.Event()

    def call(images, prompt):
        """One billed call with back-off on transient errors; returns (img, usage, cost)."""
        for k in range(6):
            try:
                img, usage, _ = openai_edit(key, model, prompt, images, mcfg)
                return img, usage, openai_cost(usage, mcfg.get("price_per_1m_tokens")), None
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if any(t in msg for t in FATAL):
                    return None, None, None, msg
                if any(t in msg for t in TRANSIENT) and k < 5:
                    time.sleep(10 * 2**k)
                    continue
                return None, None, None, msg
        return None, None, None, "gave up"

    def do_frame(fr, d, st):
        label = frame_label(d)
        tdir = d / "teacher"
        tdir.mkdir(exist_ok=True)
        st = st or {"frame": label, "split": fr.get("split"), "model": model, "attempts": []}
        images, prompt = build_request(d, sc, req_args)
        Image.open(io.BytesIO(images[0][1])).save(tdir / "input_color.png")
        sha = json.loads((d / "frame.json").read_text())["sha256"]["render_color.png"]
        rd = RenderData(d, th)
        size = rd.rgb.shape[1::-1]
        while len(drawn(st)) < args.retries and not st.get("accepted"):
            if stop.is_set():
                break
            if not budget.reserve(est):
                stop.set()
                print(f"spending cap ${budget.max_usd:.2f} reached", flush=True)
                break
            k = 1 + max((a["attempt"] for a in st["attempts"]), default=-1)
            t0 = time.time()
            img, usage, cost, err = call(images, prompt)
            charged = budget.settle(cost, est)  # a failed call may still be billed
            rec = dict(
                ts=datetime.now(UTC).isoformat(),
                tile=label,
                area=fr.get("area"),
                render_sha256=sha,
                projection=args.projection,
                provider="openai",
                model=model,
                sample=k,
                tag=f"teacher_{args.selection}",
                prompt=prompt,
                prompt_profile="teacher",
                input_scale=req_args.input_scale,
                style=sc.get("default_style"),
                background=sc.get("input_background"),
                water_tint=sc.get("water_tint"),
                inputs=["render_color.png"],
                ok=err is None,
                usage=usage,
                cost_usd=cost,
                charged_usd=round(charged, 5),
                run_spent_usd=round(budget.spent, 5),
                latency_s=round(time.time() - t0, 2),
            )
            att = {"attempt": k}
            if err is None:
                name = f"{model}_t{k}.png"
                out = tdir / name
                Image.open(io.BytesIO(img)).save(out)
                rec["output"] = str(out.relative_to(out_root))
                res, aligned = check_drawing(rd, load_drawing(out, size), th)
                att.update(file=name, fails=res["fails"], metrics=res)
                if res["accepted"]:
                    (tdir / "aligned").mkdir(exist_ok=True)
                    Image.fromarray(np.asarray(aligned)).save(tdir / "aligned" / name)
                    st["accepted"] = name
            else:
                rec["error"] = err
                att.update(error=err)
                if any(t in err for t in FATAL):
                    stop.set()
                    print(f"stopping: {err[:200]}", flush=True)
            st["attempts"].append(att)
            write_json(tdir / "status.json", st)
            with log_lock:
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            verdict = (
                "ACCEPTED" if st.get("accepted") else ("error: " + err if err else att["fails"])
            )
            print(
                f"  {label} t{k}: {verdict}  (${charged:.3f}, run ${budget.spent:.2f})",
                flush=True,
            )
        return st

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(do_frame, fr, d, st) for fr, d, st in todo]
        for f in as_completed(futs):
            f.result()

    # summary over the whole selection
    rows = []
    for fr in frames:
        d = frame_dir(out_root, fr, args.projection)
        p = d / "teacher" / "status.json"
        st = json.loads(p.read_text()) if p.exists() else {}
        fails: dict[str, int] = {}
        for a in st.get("attempts", []):
            for c in a.get("fails", []):
                fails[c] = fails.get(c, 0) + 1
        rows.append(
            dict(
                frame=frame_label(d),
                split=fr.get("split"),
                type=fr.get("type"),
                state=frame_state(st, args.retries),
                attempts=len(drawn(st)),
                accepted=st.get("accepted"),
                fails=fails,
            )
        )
    write_json(out_root / "selections" / f"{args.selection}_teacher.json", rows)
    n_acc = sum(r["state"] == "accepted" for r in rows)
    n_att = sum(r["attempts"] for r in rows)
    print(
        f"accepted {n_acc}/{len(rows)}, failed {sum(r['state'] == 'failed' for r in rows)}, "
        f"attempts {n_att}; this run ${budget.spent:.2f}"
    )


if __name__ == "__main__":
    main()
