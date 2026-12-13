"""Download the 25 public ARC-AGI-3 games into eval/real_games/.

The games belong to the ARC Prize Foundation and are not shipped in this repo. This
script downloads the exact versions the agent and the tests were built against, from
the public ARC-AGI-3 API (https://three.arcprize.org), with an anonymous API key (or
ARC_API_KEY if it is set). The pins live in eval/games.lock.json: each game's version,
the SHA-256 of its source (newlines normalised to LF), and the metadata as it was
downloaded in March 2026. The API's baseline action counts have changed since, so the
metadata is written from the pin file, not from the API.

    uv run python scripts/fetch_games.py            # download what is missing
    uv run python scripts/fetch_games.py --force    # download everything again
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "eval" / "games.lock.json"
DEST = ROOT / "eval" / "real_games"
BASE = os.getenv("ARC_BASE_URL", "https://three.arcprize.org")


def api_key() -> str:
    key = os.getenv("ARC_API_KEY", "")
    if key:
        return key
    r = requests.get(f"{BASE}/api/games/anonkey", headers={"Accept": "application/json"}, timeout=30)
    r.raise_for_status()
    return r.json()["api_key"]


def digest(text: bytes) -> str:
    return hashlib.sha256(text.replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="download every game, even ones already present")
    args = ap.parse_args()

    pins = json.loads(LOCK.read_text(encoding="utf-8"))
    headers = None
    bad = []
    for pin in pins:
        gid, version = pin["game_id"].split("-", 1)
        folder = DEST / gid / version
        src = folder / f"{gid}.py"
        if src.exists() and not args.force and digest(src.read_bytes()) == pin["sha256"]:
            continue
        if headers is None:
            headers = {"X-Api-Key": api_key(), "Accept": "application/json"}
        r = requests.get(f"{BASE}/api/games/{pin['game_id']}/source", headers=headers, timeout=60)
        if not r.ok:
            bad.append(f"{pin['game_id']}: HTTP {r.status_code}")
            continue
        if digest(r.content) != pin["sha256"]:
            bad.append(f"{pin['game_id']}: source differs from the pinned version")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        src.write_bytes(r.content)
        meta = dict(pin["metadata"], local_dir=str(folder))
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"downloaded {pin['game_id']}")

    if bad:
        print("FAILED:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    print(f"{len(pins)} games ready in {DEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
