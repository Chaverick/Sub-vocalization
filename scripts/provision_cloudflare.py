#!/usr/bin/env python3
"""Auto-provision Cloudflare Account ID, D1 database, and Worker subdomain URL.

Called by .github/workflows/deploy-worker.yml so the user ONLY needs to supply
CLOUDFLARE_API_TOKEN (no manual D1 creation, Account ID lookup, or wrangler.toml edits).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional

CF_API_BASE = "https://api.cloudflare.com/client/v4"


def cf_request(
    token: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
) -> Dict[str, Any]:
    url = f"{CF_API_BASE}{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "subvocalization-provisioner/1.0",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not body.get("success", False):
        raise RuntimeError(f"Cloudflare API error on {method} {path}: {body.get('errors')}")
    return body


def resolve_account_id(
    token: str,
    existing_account_id: str = "",
    request_fn: Callable[..., Dict[str, Any]] = cf_request,
) -> str:
    if existing_account_id.strip():
        return existing_account_id.strip()
    data = request_fn(token, "GET", "/accounts")
    accounts = data.get("result") or []
    if not accounts:
        raise RuntimeError(
            "No Cloudflare accounts visible to CLOUDFLARE_API_TOKEN. "
            "Ensure token has Account Settings:Read (or provide CLOUDFLARE_ACCOUNT_ID)."
        )
    return str(accounts[0]["id"])


def ensure_d1_database(
    token: str,
    account_id: str,
    db_name: str = "subvocalization-db",
    existing_db_id: str = "",
    request_fn: Callable[..., Dict[str, Any]] = cf_request,
) -> str:
    if existing_db_id.strip():
        return existing_db_id.strip()
    query = urllib.parse.urlencode({"name": db_name})
    listed = request_fn(token, "GET", f"/accounts/{account_id}/d1/database?{query}")
    for db in listed.get("result") or []:
        if db.get("name") == db_name and db.get("uuid"):
            return str(db["uuid"])

    created = request_fn(
        token,
        "POST",
        f"/accounts/{account_id}/d1/database",
        {"name": db_name},
    )
    uuid = (created.get("result") or {}).get("uuid")
    if not uuid:
        raise RuntimeError(f"Failed to create D1 database '{db_name}': {created}")
    return str(uuid)


def resolve_worker_url(
    token: str,
    account_id: str,
    worker_name: str = "subvocalization-api",
    request_fn: Callable[..., Dict[str, Any]] = cf_request,
) -> str:
    try:
        sub = request_fn(token, "GET", f"/accounts/{account_id}/workers/subdomain")
        subdomain = (sub.get("result") or {}).get("subdomain", "").strip()
        if subdomain:
            return f"https://{worker_name}.{subdomain}.workers.dev"
    except Exception:
        pass
    return ""


def patch_wrangler_toml(wrangler_path: pathlib.Path, db_id: str) -> None:
    txt = wrangler_path.read_text(encoding="utf-8")
    if "REPLACE_WITH_YOUR_D1_DATABASE_ID" in txt:
        txt = txt.replace("REPLACE_WITH_YOUR_D1_DATABASE_ID", db_id)
    wrangler_path.write_text(txt, encoding="utf-8")


def main() -> int:
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not token:
        print("CLOUDFLARE_API_TOKEN is empty; nothing to provision.", file=sys.stderr)
        return 1

    account_id = resolve_account_id(token, os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""))
    db_id = ensure_d1_database(
        token,
        account_id,
        db_name=os.environ.get("CF_D1_DATABASE_NAME", "subvocalization-db"),
        existing_db_id=os.environ.get("CF_D1_DATABASE_ID", ""),
    )
    worker_url = resolve_worker_url(token, account_id)

    wrangler_path = pathlib.Path(os.environ.get("WRANGLER_TOML", "wrangler.toml"))
    if wrangler_path.exists():
        patch_wrangler_toml(wrangler_path, db_id)

    github_env = os.environ.get("GITHUB_ENV")
    if github_env:
        with open(github_env, "a", encoding="utf-8") as f:
            f.write(f"CLOUDFLARE_ACCOUNT_ID={account_id}\n")
            f.write(f"CF_D1_DATABASE_ID={db_id}\n")
            if worker_url:
                f.write(f"LIVE_WORKER_URL={worker_url}\n")

    print(f"Provisioned Cloudflare account={account_id[:6]}… d1_id={db_id}")
    if worker_url:
        print(f"LIVE_WORKER_URL={worker_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
