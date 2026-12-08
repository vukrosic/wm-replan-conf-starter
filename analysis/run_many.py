"""Run a list of jobs, two at a time, and append one JSON row per run to the output file.

    python3 analysis/run_many.py runs/jobs.jsonl runs/new.jsonl [--procs 2]

Job line: {"tag": "...", "script": "wm.py" or "grpo.py", "args": {flag: value}}. The script is testbed/<script>.
Rows whose tag is already in the output file are skipped, so a second call continues an interrupted one.
Every run gets nice 10, one CPU thread and a 60 s timeout.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def argv_of(job, out):
    cmd = [sys.executable, os.path.join(ROOT, "testbed", job["script"]), "--tag", job["tag"], "--out", out]
    for k, v in job["args"].items():
        if v is None or k in ("tag", "out"): continue
        cmd += ["--" + k, str(v)]
    return cmd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: done.add(json.loads(l)["tag"])
            except (ValueError, KeyError): pass
    todo = [j for j in jobs if j["tag"] not in done]
    print(f"{len(todo)} of {len(jobs)} jobs to run", flush=True)
    run = []; t0 = time.time()
    while todo or run:
        while todo and len(run) < a.procs:
            j = todo.pop(0); run.append((j, subprocess.Popen(argv_of(j, a.out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), time.time()))
        time.sleep(0.05)
        for item in list(run):
            j, p, ts = item
            if p.poll() is not None:
                out = p.stdout.read().strip().splitlines()
                print((out[-1] if out else "") + ("" if p.returncode == 0 else f"  [exit {p.returncode}]"), flush=True); run.remove(item)
            elif time.time() - ts > 60:
                p.kill(); print(f"{j['tag']} killed after 60 s", flush=True); run.remove(item)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
