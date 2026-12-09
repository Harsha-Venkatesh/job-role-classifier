#!/usr/bin/env python3
"""Download public job postings from Greenhouse and Lever company boards.

Each company slug is tried on Greenhouse first and then on Lever. The raw JSON
is saved untouched so the dataset can be rebuilt later with build_dataset.py.

Run this on your own computer. It sends one request per company per board with
a pause in between. Only use it on boards whose terms allow it.

Optional: set SCRAPER_CONTACT to an address you are happy to share, and it will
be added to the User-Agent header. Nothing is sent unless you set it.

Example:
    python collect.py --companies companies.txt --out ../data/raw --limit 5
"""
import argparse
import datetime
import json
import os
import pathlib
import time

import requests

GREENHOUSE = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
LEVER = "https://api.lever.co/v0/postings/{slug}?mode=json"


def get_json(url, headers, timeout=30):
    """Return (data, status). data is None unless the request returned valid JSON."""
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        return None, f"error: {type(exc).__name__}"
    if r.status_code != 200:
        return None, r.status_code
    try:
        return r.json(), 200
    except ValueError:
        return None, "bad json"


def count_jobs(board, data):
    if board == "greenhouse" and isinstance(data, dict):
        return len(data.get("jobs", []))
    if board == "lever" and isinstance(data, list):
        return len(data)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--companies", default="companies.txt", help="text file with one board slug per line")
    ap.add_argument("--out", default="../data/raw", help="folder for dated raw snapshots")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds to wait between requests")
    ap.add_argument("--limit", type=int, default=0, help="only try the first N companies (quick test)")
    args = ap.parse_args()

    contact = os.environ.get("SCRAPER_CONTACT", "").strip()
    agent = "ESE590-student-project job-postings-research"
    if contact:
        agent += f" ({contact})"
    headers = {"User-Agent": agent, "Accept": "application/json"}

    slugs = []
    for line in pathlib.Path(args.companies).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            slugs.append(line)
    slugs = list(dict.fromkeys(slugs))  # drop repeated slugs, keep order
    if args.limit:
        slugs = slugs[: args.limit]

    stamp = datetime.date.today().isoformat()
    out = pathlib.Path(args.out) / stamp
    manifest = []

    for slug in slugs:
        found = None
        tried = {}
        for board, template in (("greenhouse", GREENHOUSE), ("lever", LEVER)):
            data, status = get_json(template.format(slug=slug), headers)
            time.sleep(args.pause)
            n = count_jobs(board, data)
            tried[board] = status
            if status == 200 and n > 0:
                folder = out / board
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{slug}.json").write_text(json.dumps(data))
                found = (board, n)
                break
        if found:
            print(f"ok    {slug:<22} {found[0]:<10} {found[1]} postings")
        else:
            print(f"skip  {slug:<22} {tried}")
        manifest.append({"slug": slug, "board": found[0] if found else None,
                         "postings": found[1] if found else 0, "tried": tried})

    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(
        {"collected_on": stamp, "companies_tried": len(slugs), "results": manifest}, indent=2))
    total = sum(m["postings"] for m in manifest)
    boards = sum(1 for m in manifest if m["board"])
    print(f"\nSaved {total} postings from {boards} of {len(slugs)} companies to {out}")


if __name__ == "__main__":
    main()
