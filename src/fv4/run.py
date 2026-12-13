import sys, os, argparse, time, hashlib, json, fcntl, traceback, csv, shutil, threading, gc, platform
from collections import Counter
from .plan import ROOT, OUT, RUNS, PROJ, readcfg, jobs, key, sha


def fingerprint():
    files = [
        *PROJ.rglob("*.py"),
        *(ROOT / "config").glob("*.json"),
        ROOT / "prepare.py",
        ROOT / "reproduce.py",
        ROOT / "requirements.txt",
        ROOT / ".python-version",
    ]
    sums = {f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(files)}
    return (hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest(), sums)


def read(p):
    return json.loads(p.read_bytes())


def printplan():
    OUT.mkdir(parents=True, exist_ok=True)
    for sm, name in [(True, "smoke"), (False, "formal")]:
        rows = list(jobs(sm))
        assert len(set(map(key, rows))) == len(rows) == (78 if sm else 510)
        assert all(((j["seed"] == 9911) == sm for j in rows))
        with (OUT / (name + "-plan.csv")).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["job", *rows[0].keys()])
            w.writeheader()
            w.writerows((dict(job=key(j), **j) for j in rows))
        print(name, len(rows), dict(Counter((j["stage"] for j in rows))), flush=True)


def valid_attempt(d, ident, job):
    for a in sorted(d.glob("attempt_*"), reverse=True):
        receipt = a / "done.json"
        if not receipt.exists():
            continue
        meta = read(receipt)
        if (
            meta["id"] != ident
            or meta["job"] != job
            or any((sha(a / f) != h for f, h in meta["artifacts"].items()))
        ):
            raise RuntimeError("sealed output changed " + str(a))
        return a
    return None


def inspect_locked(root, jobspec, ident):
    receipt = read(root / "success.json")
    if receipt["id"] != ident or len(receipt["completed"]) != len(jobspec):
        raise RuntimeError("invalid job ledger")
    for j in jobspec:
        a = valid_attempt(root / "work" / key(j), ident, j)
        if not a or sha(a / "done.json") != receipt["completed"][key(j)]:
            raise RuntimeError("changed receipt")
    for name, s in receipt["tables"].items():
        if sha(root / "summary" / name) != s:
            raise RuntimeError("summary checksum mismatch " + name)
    return receipt


def mirror(root, target):
    target.mkdir(parents=True, exist_ok=True)
    for f in [
        root / "success.json",
        root / "inputs.json",
        root / "plan.json",
        root / "status.json",
        *sorted((root / "summary").glob("*")),
    ]:
        if not f.is_file():
            continue
        tmp = target / (f.name + ".tmp")
        shutil.copyfile(f, tmp)
        if sha(tmp) != sha(f):
            raise RuntimeError("mirror failure")
        tmp.replace(target / f.name)


def batch(smoke, ident, files, config, environment):
    import torch
    from .common import now, atomic, Context
    from .plan import execute
    from .audit import verify
    from .tables import collect

    tag = "smoke" if smoke else "formal"
    root = RUNS / (tag + "-" + ident[:16])
    root.mkdir(exist_ok=True)
    target = OUT / tag / ident[:16]
    plan = list(jobs(smoke))
    if not smoke:
        sr = RUNS / ("smoke-" + ident[:16])
        checked = inspect_locked(sr, list(jobs(True)), ident)
        if checked["smoke"] is not True:
            raise RuntimeError("Missing smoke approval")
        if checked["id"] != ident or len(checked["completed"]) != 78:
            raise RuntimeError("Incomplete smoke verification")
    if (root / "success.json").exists():
        inspect_locked(root, plan, ident)
        mirror(root, target)
        print("Verified complete, no repeat:", root, flush=True)
        return target
    print("START", now(), root, flush=True)
    if (root / "inputs.json").exists():
        previous = read(root / "inputs.json")
        if previous["id"] != ident or read(root / "plan.json") != plan:
            raise RuntimeError("changed experiment fingerprint")
    else:
        atomic(root / "plan.json", plan)
        atomic(
            root / "inputs.json",
            dict(at=now(), id=ident, sha256=files, environment=environment, parameters=config),
        )
    (root / "work").mkdir(exist_ok=True)
    progress = {
        "run": str(root),
        "mode": tag,
        "id": ident,
        "total": len(plan),
        "status": "RUNNING",
        "done": 0,
        "job": None,
        "pid": os.getpid(),
        "started": now(),
    }
    state = root / "status.json"
    current = RUNS / ("latest-" + tag + ".json")

    def write(**values):
        progress.update(values, at=now())
        atomic(state, progress)
        atomic(current, progress)

    write()
    event = threading.Event()

    def beat():
        while not event.wait(20):
            atomic(root / "heartbeat.json", dict(at=now(), pid=os.getpid(), active_job=progress["job"]))

    worker = threading.Thread(target=beat, daemon=True)
    worker.start()
    attempts = []
    completed = {}
    try:
        for ix, job in enumerate(plan):
            token = key(job)
            d = root / "work" / token
            d.mkdir(exist_ok=True)
            a = valid_attempt(d, ident, job)
            if a is None:
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    raise OSError("less than 5 GiB free")
                num = max([0] + [int(i.name.split("_")[-1]) for i in d.glob("attempt_*")]) + 1
                a = d / f"attempt_{num:04d}"
                a.mkdir()
                write(job=token, attempt=str(a), done=ix)
                print(f"{now()} {ix + 1}/{len(plan)} {token} attempt {num}", flush=True)
                torch.cuda.reset_peak_memory_stats()
                ctx = Context(job, root, a, config)
                try:
                    execute(ctx)
                    ctx.tick("CUDA synchronized")
                finally:
                    ctx.close()
                secs = time.monotonic() - ctx.started
                del ctx
                check = verify(a, job)
                peak = torch.cuda.max_memory_allocated()
                if peak <= 0:
                    raise RuntimeError("no CUDA allocation")
                outputs = {p.relative_to(a).as_posix(): sha(p) for p in sorted(a.rglob("*")) if p.is_file()}
                atomic(
                    a / "done.json",
                    dict(
                        id=ident,
                        job=job,
                        at=now(),
                        seconds=secs,
                        peak_cuda_bytes=peak,
                        audit=check,
                        artifacts=outputs,
                    ),
                )
                print("OK", token, round(secs, 2), check["kinds"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            attempts.append(a)
            completed[token] = sha(a / "done.json")
            write(done=ix + 1, job=token)
            if ix + 1 == len(plan) or job["stage"] != plan[ix + 1]["stage"]:
                if fingerprint()[0] != environment["source_id"]:
                    raise RuntimeError("source changed mid-run")
                atomic(
                    root / (job["stage"] + "-complete.json"),
                    dict(at=now(), stage=job["stage"], completed=ix + 1),
                )
        write(job="summary")
        dest = root / "summary"
        dest.mkdir(exist_ok=True)
        collect(plan, attempts, dest, smoke)
        from tbfu.config import digest as calibration_hash

        (cal,) = (root / "shared").glob("network-public-*.json")
        spec = read(cal)
        assert spec["sha256"] == calibration_hash(spec["payload"])
        assert spec["meta"]["smoke"] == smoke and spec["meta"]["role"] == "public_only"
        for j, a in zip(plan, attempts):
            if j["stage"] == "network":
                with (a / "rows.jsonl").open() as r:
                    (row,) = (q for q in map(json.loads, r) if q["kind"] == "calibration")
                assert row["record_hash"] == spec["sha256"] and row["public_only"]
        shutil.copyfile(cal, dest / "network-public.json")
        digest = {f.name: sha(f) for f in sorted(dest.glob("*")) if f.is_file()}
        if not digest:
            raise RuntimeError("no tables")
        atomic(
            root / "success.json", dict(id=ident, smoke=smoke, completed=completed, tables=digest, at=now())
        )
        write(status="SMOKE_ONLY_DONE" if smoke else "FORMAL_DONE", job=None, attempt=None)
        mirror(root, target)
        print(progress["status"], now(), root, flush=True)
        return target
    except BaseException as e:
        write(status="FAILED", failure=repr(e))
        (root / "failure.log").open("a").write(now() + " " + traceback.format_exc() + "\n")
        raise
    finally:
        event.set()
        worker.join(timeout=2)


def main(argv=None):
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--smoke", action="store_true")
    group.add_argument(
        "--confirm-formal",
        action="store_true",
        help="Explicitly authorize formal evaluation AFTER a verified smoke pass",
    )
    args = parser.parse_args(argv)
    if args.status:
        for tag in ["smoke", "formal"]:
            p = RUNS / ("latest-" + tag + ".json")
            print(p.read_text() if p.exists() else tag + " not started")
        return
    if args.plan:
        printplan()
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "gpu.lock").open("a+") as lock, (RUNS / "device.lock").open("a+") as device:
        try:
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Training process is already active")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("GPU runner is already active")
        printplan()
        from .plan import setup
        import numpy, scipy, torchvision

        environment = setup()
        environment.update(
            python=platform.python_version(),
            numpy=numpy.__version__,
            scipy=scipy.__version__,
            torchvision=torchvision.__version__,
        )
        src, files = fingerprint()
        environment["source_id"] = src
        ident = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
        print("environment", environment, flush=True)
        cfg = readcfg()
        gate = [True]

        def no_test(event, args):
            if not gate[0] or event != "open" or (not isinstance(args[0], (bytes, str))):
                return
            path = os.fsdecode(args[0])
            if os.path.basename(path) in (
                "tx.npy",
                "ty.npy",
                "test_group.npy",
                "test_author.npy",
            ) or os.path.abspath(path).startswith(
                os.path.abspath(os.environ.get("TBFU_RAW_DIR", OUT / "raw")) + os.sep
            ):
                raise PermissionError("smoke test data boundary")

        sys.addaudithook(no_test)
        batch(True, ident, files, cfg, environment)
        gate[0] = False
        if args.confirm_formal:
            return batch(False, ident, files, cfg, environment)
        else:
            print("Stopped at smoke boundary. Formal tasks NOT started.", flush=True)


if __name__ == "__main__":
    main()
