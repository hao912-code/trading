"""python -m futures research | update-data"""
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
for noisy in ("urllib3",):
    logging.getLogger(noisy).setLevel(logging.WARNING)

cmd = sys.argv[1] if len(sys.argv) > 1 else "research"
if cmd == "research":
    from futures.research import run
    run()
elif cmd == "update-data":
    from futures.intraday import update_taifex, update_yahoo_intraday
    added = update_taifex()
    print(f"期交所 1 分 K 新增 {len(added)} 個交易日：{', '.join(added) or '無'}")
    print("NQ 分 K 筆數：", update_yahoo_intraday())
else:
    raise SystemExit("用法：python -m futures research | update-data")
