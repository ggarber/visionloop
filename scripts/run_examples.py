"""Runs the examples end to end, as CI does: every example that needs no GPU, plus the ones that
use OpenAI when OPENAI_API_KEY is set.

    python scripts/run_examples.py                 # all of them
    python scripts/run_examples.py distributed     # only the ones whose name contains "distributed"
    python scripts/run_examples.py --list

Each server/client pair runs on its own free port on 127.0.0.1, with a generated test video (4 s of
a still picture, then a moving test pattern) as the client's camera. An example passes when every
process exits with 0 and the output contains what that example is expected to print. Needs ffmpeg
on PATH; YOLO's model (~24 MB) and Chroma's embedding model (~80 MB) are downloaded on first use.
"""

import argparse
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


@dataclass
class Example:
    name: str
    client: list  # the command that runs to the end ({port}, {video} are filled in)
    expect: list  # regexes the combined output must match
    server: list = None  # started first, waited for on {port}; must exit by itself
    needs: list = field(default_factory=list)  # environment variables it needs (else skipped)
    timeout: float = 300


EXAMPLES = [
    Example(
        "getting_started (OpenAI)",
        ["examples/getting_started/agent.py", "--source", "{video}", "--model", "openai"],
        [r""],
        needs=["OPENAI_API_KEY"],
    ),
    Example("memory/facts", ["examples/memory/facts.py"], [r"remember_fact", r"get_fact|list_facts"]),
    Example("memory/vector", ["examples/memory/vector.py"], [r"remember", r"session 2|second"]),
    Example("reconfigure_graph", ["examples/reconfigure_graph/agent.py"], [r"configure_node", r"EveryN\(5\)"]),
    Example(
        "print_detections",
        ["examples/print_detections/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}"],
        [r"bright"],
        server=["examples/print_detections/server.py", "--host", "127.0.0.1", "--port", "{port}"],
    ),
    Example(
        "distributed",
        ["examples/distributed/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}"],
        [r"movement", r"send_alert"],
        server=["examples/distributed/server.py", "--host", "127.0.0.1", "--port", "{port}"],
    ),
    Example(
        "dynamic_tools",
        ["examples/dynamic_tools/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}", "--fast"],
        [r"\barm\b", r"sound_alarm"],
        server=["examples/dynamic_tools/server.py", "--host", "127.0.0.1", "--port", "{port}"],
    ),
    Example(
        "occupancy",
        ["examples/occupancy/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}", "--fast"],
        [r"answer"],
        server=["examples/occupancy/server.py", "--host", "127.0.0.1", "--port", "{port}"],
    ),
    Example(
        "adaptive_vision",
        ["examples/adaptive_vision/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}", "--fast"],
        [r"server\s+context\s+<detection start=\"00:08\""],  # no person in the test video: no answer
        server=["examples/adaptive_vision/server.py", "--host", "127.0.0.1", "--port", "{port}", "--model", "rules"],
    ),
    Example(
        "basic_agent (OpenAI)",
        ["examples/basic_agent/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}", "--fast"],
        [r"answer"],
        server=[
            "examples/basic_agent/server.py",
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
            "--detector",
            "yolo",
            "--model",
            "openai",
        ],
        needs=["OPENAI_API_KEY"],
    ),
    Example(
        "alert_on_person (OpenAI)",
        ["examples/alert_on_person/client.py", "--url", "ws://127.0.0.1:{port}", "--source", "{video}"],
        [r"answer:"],
        server=[
            "examples/alert_on_person/server.py",
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
            "--detector",
            "openai",
            "--model",
            "openai",
        ],
        needs=["OPENAI_API_KEY"],
    ),
]


def make_video(path):
    """12 s: 4 s of a still picture, then 8 s of a moving test pattern, with silent audio."""
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=15:duration=8",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=640x360:rate=15:duration=4",
            "-filter_complex",
            "[1:v][0:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            path,
        ],
        check=True,
    )


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_port(port, proc, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def fill(cmd, **values):
    return [PY, "-u"] + [c.format(**values) for c in cmd]


def run(example, video, logdir):
    """(passed, seconds, log path)."""
    port = free_port()
    log_path = os.path.join(logdir, re.sub(r"\W+", "_", example.name).strip("_") + ".log")
    started = time.monotonic()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "w") as log:
        server = None
        try:
            if example.server:
                server = subprocess.Popen(
                    fill(example.server, port=port, video=video),
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                if not wait_for_port(port, server, example.timeout):
                    log.write("\n[run_examples] the server did not start listening\n")
                    return False, time.monotonic() - started, log_path
            client = subprocess.run(
                fill(example.client, port=port, video=video),
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=example.timeout,
            )
            ok = client.returncode == 0
            if server:
                try:
                    ok = server.wait(timeout=60) == 0 and ok
                except subprocess.TimeoutExpired:
                    log.write("\n[run_examples] the server did not exit after the client\n")
                    ok = False
        except subprocess.TimeoutExpired:
            log.write("\n[run_examples] timed out after %.0f s\n" % example.timeout)
            ok = False
        finally:
            if server and server.poll() is None:
                server.kill()
                server.wait()
    output = open(log_path).read()
    missing = [e for e in example.expect if not re.search(e, output)]
    if missing:
        with open(log_path, "a") as log:
            log.write("\n[run_examples] missing from the output: %s\n" % missing)
    return ok and not missing, time.monotonic() - started, log_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("only", nargs="*", help="run only the examples whose name contains one of these")
    p.add_argument("--list", action="store_true", help="list the examples and exit")
    p.add_argument("--logs", help="folder for the logs (default: a temporary one)")
    args = p.parse_args()
    examples = [e for e in EXAMPLES if not args.only or any(o in e.name for o in args.only)]
    if args.list:
        for e in examples:
            print(e.name + ("  (needs %s)" % ", ".join(e.needs) if e.needs else ""))
        return 0
    logdir = args.logs or tempfile.mkdtemp(prefix="visionloop-examples-")
    os.makedirs(logdir, exist_ok=True)
    video = os.path.join(logdir, "test.mp4")
    make_video(video)
    failed = []
    for e in examples:
        missing_env = [n for n in e.needs if not os.environ.get(n)]
        if missing_env:
            print("SKIP  %-26s (no %s)" % (e.name, ", ".join(missing_env)), flush=True)
            continue
        ok, seconds, log_path = run(e, video, logdir)
        print("%s  %-26s %5.1f s  %s" % ("PASS" if ok else "FAIL", e.name, seconds, log_path), flush=True)
        if not ok:
            failed.append(e.name)
            print("".join("      " + line for line in open(log_path).readlines()[-40:]), flush=True)
    print("\n%d failed: %s" % (len(failed), ", ".join(failed)) if failed else "\nall passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
