"""Unit tests for scripts/provision_cloudflare.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import provision_cloudflare as prov  # noqa: E402


def test_auto_discovers_account_creates_d1_and_patches_wrangler(tmp_path: Path):
    calls = []

    def fake_cf(token, method, path, payload=None):
        calls.append((method, path, payload))
        if path == "/accounts":
            return {"success": True, "result": [{"id": "acc_123456"}]}
        if method == "GET" and "/d1/database" in path:
            return {"success": True, "result": []}
        if method == "POST" and "/d1/database" in path:
            return {"success": True, "result": {"uuid": "d1-uuid-9999"}}
        if "/workers/subdomain" in path:
            return {"success": True, "result": {"subdomain": "chaverick"}}
        raise AssertionError(f"Unexpected call: {method} {path}")

    acc = prov.resolve_account_id("tok", request_fn=fake_cf)
    assert acc == "acc_123456"

    db_id = prov.ensure_d1_database("tok", acc, request_fn=fake_cf)
    assert db_id == "d1-uuid-9999"

    url = prov.resolve_worker_url("tok", acc, request_fn=fake_cf)
    assert url == "https://subvocalization-api.chaverick.workers.dev"

    wrangler = tmp_path / "wrangler.toml"
    wrangler.write_text('database_id = "REPLACE_WITH_YOUR_D1_DATABASE_ID"\n', encoding="utf-8")
    prov.patch_wrangler_toml(wrangler, db_id)
    assert 'database_id = "d1-uuid-9999"' in wrangler.read_text(encoding="utf-8")


def test_reuses_existing_d1_database():
    def fake_cf(token, method, path, payload=None):
        assert method == "GET"
        return {
            "success": True,
            "result": [{"name": "subvocalization-db", "uuid": "existing-uuid-777"}],
        }

    assert prov.ensure_d1_database("tok", "acc_1", request_fn=fake_cf) == "existing-uuid-777"
