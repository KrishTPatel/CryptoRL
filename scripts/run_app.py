"""Launch PortfolioRL, with an explicit archived Bitcoin terminal option."""

import argparse
from importlib.util import find_spec
import signal
from subprocess import Popen, TimeoutExpired
import sys
from pathlib import Path
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cryptorl.paths import PAPER_DB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--etf", action="store_true", help="Launch the ETF terminal (default)")
    parser.add_argument("--dashboard-only", action="store_true")
    parser.add_argument("--replay-only", "--offline", action="store_true",
                        help="Run archived V11 research views without any market-data engine")
    parser.add_argument("--checkpoint")
    parser.add_argument("--bitcoin-archive", action="store_true")
    parser.add_argument("--start-session", action="store_true")
    parser.add_argument("--all-models", action="store_true")
    args = parser.parse_args()
    if not (args.bitcoin_archive or args.start_session):
        launch_etf(args)
        return
    args.port = args.port or 8501
    for package in ("streamlit", "plotly", "sb3_contrib", "websockets"):
        if find_spec(package) is None:
            parser.error(f"Missing {package}; install with python -m pip install -r requirements/requirements-terminal.txt")
    from cryptorl.inference import frozen_models
    from cryptorl.storage import initialize

    _, models = frozen_models()
    initialize(PAPER_DB)
    print(f"Verified {len(models)} frozen checkpoints. PAPER TRADING dashboard at http://127.0.0.1:{args.port}",
          flush=True)
    root = PAPER_DB.parent
    flags = (["--start-session"] if args.start_session or args.all_models else []) + (["--all-models"] if args.all_models else [])
    commands = [
        ([sys.executable, "-m", "cryptorl.paper_trading", *flags], "engine.log"),
        ([sys.executable, "-m", "streamlit", "run", "dashboard/app.py", "--server.address", "127.0.0.1",
          "--server.headless", "true", "--server.port", str(args.port)], "dashboard.log"),
    ]
    children = []

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for command, file in commands:
            with (root / file).open("a") as log:
                children.append(Popen(command, cwd=ROOT, stdout=log, stderr=log))
        print(f"Logs: {root / 'engine.log'} and {root / 'dashboard.log'}", flush=True)
        while all(child.poll() is None for child in children):
            sleep(.5)
        raise SystemExit("A terminal process exited; inspect the local logs")
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for child in children:
            try:
                child.wait(timeout=10)
            except TimeoutExpired:
                child.terminate()
                child.wait(timeout=5)


def launch_etf(args):
    import os
    from portfoliorl.application.models import RUNTIME, inventory

    legacy = bool(args.checkpoint or args.all_models)
    port = args.port or (8512 if legacy else 8518)
    if not (args.replay_only or args.dashboard_only or args.checkpoint or args.all_models):
        inventory()
    logdir = RUNTIME / "logs"
    logdir.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ)
    if args.replay_only:
        env["PORTFOLIORL_REPLAY"] = "1"
    engine = [sys.executable,"-m","portfoliorl.engine" if legacy else "portfoliorl.application.paper"]
    if args.checkpoint:
        engine += ["--checkpoint",args.checkpoint]
    if args.all_models:
        engine.append("--all-models")
    dashboard = [sys.executable,"-m","streamlit","run","dashboard/terminal.py","--server.address","127.0.0.1",
                 "--server.port",str(port),"--server.headless","true"]
    children = {}

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    try:
        jobs = {"dashboard": dashboard}
        if not (args.dashboard_only or args.replay_only):
            jobs["engine"] = engine
        for name,command in jobs.items():
            with (logdir / f"{name}.log").open("a") as log:
                children[name] = Popen(command,cwd=ROOT,stdout=log,stderr=log,env=env)
        print(f"PortfolioRL at http://127.0.0.1:{port} · Logs {logdir}",flush=True)
        while children["dashboard"].poll() is None:
            process = children.get("engine")
            if process is not None and process.poll() is not None:
                if process.returncode != 3:
                    raise SystemExit("ETF engine exited; inspect its log")
                print("Using the existing ETF engine",flush=True)
                children.pop("engine")
            sleep(.5)
        raise SystemExit("ETF dashboard exited; inspect its log")
    except KeyboardInterrupt:
        pass
    finally:
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
        for child in children.values():
            try:
                child.wait(timeout=12)
            except TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
