#!/usr/bin/env python3
"""
Download co-located NASA PACE OCI Level-1B (hyperspectral 315-2260 nm) and
Level-2 (OC_AOP, OC_BGC, OC_IOP) granules from the public NASA OB.DAAC
Earthdata Cloud bucket via NASA CMR.

Usage:
  python3 fetch_pace.py --stamp 20250625T162519
"""
import argparse
import json
import os
import time
import urllib.request


SHORT_NAMES = [
    ("L1B",    "PACE_OCI_L1B_SCI"),
    ("L2_AOP", "PACE_OCI_L2_AOP"),
    ("L2_BGC", "PACE_OCI_L2_BGC"),
    ("L2_IOP", "PACE_OCI_L2_IOP"),
]


def query_url(short_name, stamp):
    # Parse YYYYMMDDTHHMMSS into +/- 30s CMR temporal window
    y, m, d = stamp[0:4], stamp[4:6], stamp[6:8]
    hh, mm, ss = stamp[9:11], stamp[11:13], stamp[13:15]
    # Use readable_granule_name wildcard for exact stamp match
    url = (
        f"https://cmr.earthdata.nasa.gov/search/granules.json"
        f"?short_name={short_name}"
        f"&readable_granule_name=*{stamp}*&options[readable_granule_name][pattern]=true"
        f"&page_size=5"
    )
    data = json.loads(urllib.request.urlopen(url, timeout=20).read().decode())
    entries = data.get("feed", {}).get("entry", [])
    if not entries:
        return None, None
    e = entries[0]
    for l in e.get("links", []):
        href = l.get("href", "")
        if href.startswith("https://") and href.endswith(".nc"):
            return e["title"], href
    return None, None


class _AuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep Bearer token on *.earthdata.nasa.gov / *.nasa.gov, strip on CloudFront/S3."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            auth = req.get_header("Authorization")
            if auth and ("earthdata" in newurl or "nasa.gov" in newurl):
                new_req.add_header("Authorization", auth)
        return new_req


def get_token():
    tok = os.environ.get("EARTHDATA_TOKEN", "").strip()
    if tok:
        return tok
    p = os.path.expanduser("~/.earthdata_token")
    if os.path.exists(p):
        with open(p) as f:
            return f.read().strip()
    return ""


def download_file(url, dst, token=""):
    if os.path.exists(dst) and os.path.getsize(dst) > 1e5:
        print(f"[SKIP] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return
    part = dst + ".part"
    t0 = time.time()
    opener = urllib.request.build_opener(_AuthRedirectHandler)
    hdrs = {"User-Agent": "pace-gpu/1.0"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=hdrs)
    with opener.open(req, timeout=180) as r:
        expected = int(r.headers.get("Content-Length", "0") or "0")
        tot = 0
        with open(part, "wb") as f:
            while True:
                b = r.read(4 * 1024 * 1024)
                if not b:
                    break
                f.write(b)
                tot += len(b)
    if expected > 0 and tot != expected:
        raise RuntimeError(f"Truncated download {dst}: {tot}/{expected}")
    os.replace(part, dst)
    print(f"[NASA-OBDAAC] {os.path.basename(dst)} ({tot/1e6:.1f} MB in {time.time()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default="20250625T162519", help="PACE OCI granule timestamp YYYYMMDDTHHMMSS")
    ap.add_argument("--out-dir", default="data/granules")
    ap.add_argument("--only", default="", help="Comma-separated subset e.g. L2_AOP,L2_BGC")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wanted = set(args.only.split(",")) if args.only else None
    token = get_token()
    for tag, sn in SHORT_NAMES:
        if wanted and tag not in wanted:
            continue
        title, href = query_url(sn, args.stamp)
        if not href:
            print(f"[WARN] No {sn} granule found for {args.stamp}")
            continue
        dst = os.path.join(args.out_dir, os.path.basename(href))
        download_file(href, dst, token=token)


if __name__ == "__main__":
    main()
