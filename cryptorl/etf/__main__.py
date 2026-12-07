"""Acquire ETF data, select on development, freeze, or evaluate the reserved period."""

import argparse
import json
from pathlib import Path

from cryptorl.etf.data import DEFAULT, UNIVERSE, acquire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("command", choices=("fetch", "develop", "freeze", "final"))
    parser.add_argument("--symbols", nargs="+", default=UNIVERSE)
    parser.add_argument("--max-budget", type=int, choices=(25000,50000,100000,250000), default=100000)
    args = parser.parse_args()
    if args.command == "fetch":
        print(json.dumps(acquire(args.directory, args.symbols), indent=2))
        return
    from cryptorl.etf import experiment
    operations = {"develop": lambda: experiment.develop(args.directory,args.max_budget),
                  "freeze": lambda: experiment.freeze(args.directory),
                  "final": lambda: experiment.final(args.directory)["success"]}
    print(json.dumps(operations[args.command](), indent=2))


if __name__ == "__main__":
    main()
