"""Stream the first N documents of the first file of every FineFineWeb domain (m-a-p/FineFineWeb).

Reads the jsonl over HTTP and stops after N lines, so only a few MB per domain are downloaded.
out: data/finefineweb/<domain>.jsonl
NOTE: FineFineWeb comes from FineWeb / Common Crawl (2013-2024), so it is NOT guaranteed unseen by the models.
usage: python scripts/fetch_finefineweb.py [--n 5000]
"""
import argparse
import os

import requests
from huggingface_hub import HfApi, hf_hub_url

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "data", "finefineweb")
    os.makedirs(out_dir, exist_ok=True)
    domains = sorted(x.path for x in HfApi().list_repo_tree("m-a-p/FineFineWeb", repo_type="dataset")
                     if x.path != "assets" and "." not in x.path)
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    for k, d in enumerate(domains):
        url = hf_hub_url("m-a-p/FineFineWeb", f"{d}/{d}_000000.jsonl", repo_type="dataset")
        with requests.get(url, headers=headers, stream=True, timeout=60) as r, \
                open(os.path.join(out_dir, f"{d}.jsonl"), "w") as f:
            r.raise_for_status()
            n = 0
            for raw in r.iter_lines():
                line = raw.decode("utf-8")
                if line:
                    f.write(line + "\n")
                    n += 1
                    if n >= args.n:
                        break
        print(f"[{k + 1}/{len(domains)}] {d}: {n} docs", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
