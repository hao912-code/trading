"""python -m futures research | factors"""
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
for noisy in ("urllib3",):
    logging.getLogger(noisy).setLevel(logging.WARNING)

cmd = sys.argv[1] if len(sys.argv) > 1 else "research"
if cmd == "research":
    from futures.research import run
    run()
else:
    raise SystemExit("用法：python -m futures research")
