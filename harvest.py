"""Download raw CAPTCHA images from a target endpoint into a local folder.

Labels are not included -- the server keeps the answer in the session. Use the
images as a validation set, or label them with the consensus/synthetic pipeline.

    python3 harvest.py --out data/raw --count 100 --base https://example.in/nggepnic_home_service
    python3 harvest.py --out data/raw --count 5000 --delay 0.15
"""

import argparse
import os
import sys
import time

import requests

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def new_session(base):
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": base.rstrip("/") + "/"})
    r = s.get(f"{base}/home/getToken", timeout=30)
    r.raise_for_status()
    return s


def fetch(session, base):
    # unique cache-buster; Date.now() alone repeats at high rates
    stamp = int(time.time() * 1000)
    r = session.get(f"{base}/captcha/generate?cd={stamp}", timeout=30)
    if r.status_code == 401:
        return None  # session expired, caller re-bootstraps
    r.raise_for_status()
    if r.headers.get("Content-Type", "").split(";")[0] != "image/png":
        raise ValueError(f"unexpected content type {r.headers.get('Content-Type')!r}")
    if not r.content.startswith(PNG_MAGIC):
        raise ValueError("response is not a PNG")
    return r.content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.2, help="seconds between requests")
    parser.add_argument("--base", required=True, help="target CAPTCHA endpoint base URL")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    existing = len([f for f in os.listdir(args.out) if f.endswith(".png")])
    if existing >= args.count:
        print(f"{args.out} already has {existing} images, nothing to do")
        return

    session = new_session(args.base)
    saved, failed = 0, 0
    index = existing
    while index < args.count:
        try:
            data = fetch(session, args.base)
            if data is None:
                session = new_session(args.base)
                continue
            with open(os.path.join(args.out, f"{index:06d}.png"), "wb") as f:
                f.write(data)
            index += 1
            saved += 1
            if saved % 50 == 0:
                print(f"  {saved}/{args.count - existing} saved", flush=True)
            time.sleep(args.delay)
        except (requests.RequestException, ValueError) as exc:
            failed += 1
            print(f"  retry after error: {exc}", flush=True)
            if failed % 5 == 0:
                session = new_session(args.base)
            time.sleep(max(args.delay, 1.0))
            if failed > 50:
                sys.exit("too many failures, stopping")

    print(f"done: {saved} images in {args.out}")


if __name__ == "__main__":
    main()
