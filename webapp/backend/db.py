"""SQLite WAL persistence layer with atomic per-pet bundle split accounting (P0-6 & P1-2)."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import STANDARD_MILESTONES


def _split_amount_evenly(total_rm: float, pet_ids: list[str]) -> list[dict[str, Any]]:
    """Split RM total evenly in integer sen/cents across unique pet_ids (remainder cent to first pet)."""
    unique_ids: list[str] = []
    for pid in pet_ids:
        if pid and pid not in unique_ids:
            unique_ids.append(pid)
    if not unique_ids:
        return []
    total_cents = int(round(float(total_rm) * 100.0))
    n = len(unique_ids)
    base_cents, rem_cents = divmod(total_cents, n)
    out = []
    for idx, pid in enumerate(unique_ids):
        cents = base_cents + (1 if idx < rem_cents else 0)
        out.append({"pet_id": pid, "amount_rm": round(cents / 100.0, 2)})
    return out


class FurFundDB:
    """Thread-safe SQLite WAL store for itemized milestone pledges and multi-pet campaign bundles."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.wal_enabled = False
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                self.wal_enabled = bool(mode_row and str(mode_row[0]).lower() == "wal")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS campaigns (
                        campaign_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        rescuer_id TEXT,
                        pet_ids_json TEXT NOT NULL,
                        goal_rm REAL NOT NULL,
                        raised_rm REAL NOT NULL DEFAULT 0.0,
                        status TEXT NOT NULL DEFAULT 'active',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS pledges (
                        receipt_id TEXT PRIMARY KEY,
                        timestamp_utc TEXT NOT NULL,
                        pet_id TEXT,
                        pet_name TEXT NOT NULL,
                        rescuer_id TEXT,
                        campaign_id TEXT,
                        milestone_id TEXT NOT NULL,
                        milestone_label TEXT NOT NULL,
                        amount_rm REAL NOT NULL,
                        donor_name TEXT NOT NULL,
                        pledge_type TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS pledge_allocations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        receipt_id TEXT NOT NULL,
                        pet_id TEXT NOT NULL,
                        milestone_id TEXT NOT NULL,
                        amount_rm REAL NOT NULL,
                        FOREIGN KEY (receipt_id) REFERENCES pledges(receipt_id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_pledges_pet_id ON pledges(pet_id);
                    CREATE INDEX IF NOT EXISTS idx_pledges_ts ON pledges(timestamp_utc DESC);
                    CREATE INDEX IF NOT EXISTS idx_alloc_pet_id ON pledge_allocations(pet_id);
                    CREATE INDEX IF NOT EXISTS idx_alloc_receipt ON pledge_allocations(receipt_id);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def record_pledge(
        self,
        *,
        pet_id: str | None,
        pet_name: str,
        rescuer_id: str | None,
        campaign_id: str | None,
        milestone_id: str,
        milestone_label: str,
        amount_rm: float,
        donor_name: str,
        pledge_type: str,
        note: str = "",
        bundled_pet_ids: list[str] | None = None,
        allocations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Atomically persist a pledge + exact per-pet allocations in one SQLite WAL transaction."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        receipt_id = f"FF-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        total_rm = round(float(amount_rm), 2)

        # Build explicit normalized per-pet allocations (P1-2)
        resolved_allocs: list[dict[str, Any]] = []
        if allocations:
            alloc_sum = round(sum(float(a["amount_rm"]) for a in allocations), 2)
            if abs(alloc_sum - total_rm) > 0.02:
                raise ValueError(
                    f"Per-pet allocations sum (RM {alloc_sum:.2f}) does not match pledge amount (RM {total_rm:.2f})."
                )
            resolved_allocs = [
                {"pet_id": str(a["pet_id"]), "amount_rm": round(float(a["amount_rm"]), 2)}
                for a in allocations
            ]
        elif pledge_type == "campaign_bundle" and bundled_pet_ids:
            resolved_allocs = _split_amount_evenly(total_rm, bundled_pet_ids)
        elif pet_id:
            resolved_allocs = [{"pet_id": str(pet_id), "amount_rm": total_rm}]

        primary_pet_id = resolved_allocs[0]["pet_id"] if len(resolved_allocs) == 1 else (
            None if len(resolved_allocs) > 1 else pet_id
        )

        with self._lock:
            conn = self._connect()
            try:
                active_campaign_id = campaign_id
                bundle_ids = [a["pet_id"] for a in resolved_allocs] if pledge_type == "campaign_bundle" else []
                if pledge_type == "campaign_bundle" and bundle_ids:
                    active_campaign_id = active_campaign_id or f"CMP-{uuid.uuid4().hex[:8].upper()}"
                    goal_rm = max(total_rm, float(len(bundle_ids)) * 180.0)
                    title = f"Micro-Campaign Bundle ({len(bundle_ids)} High-Risk Pets)"
                    conn.execute(
                        """
                        INSERT INTO campaigns (campaign_id, title, rescuer_id, pet_ids_json, goal_rm, raised_rm, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
                        ON CONFLICT(campaign_id) DO UPDATE SET raised_rm = raised_rm + excluded.raised_rm
                        """,
                        (
                            active_campaign_id,
                            title,
                            rescuer_id,
                            json.dumps(bundle_ids),
                            goal_rm,
                            total_rm,
                            now_utc,
                        ),
                    )
                elif active_campaign_id:
                    conn.execute(
                        "UPDATE campaigns SET raised_rm = raised_rm + ? WHERE campaign_id = ?",
                        (total_rm, active_campaign_id),
                    )

                conn.execute(
                    """
                    INSERT INTO pledges (
                        receipt_id, timestamp_utc, pet_id, pet_name, rescuer_id, campaign_id,
                        milestone_id, milestone_label, amount_rm, donor_name, pledge_type, note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        receipt_id,
                        now_utc,
                        primary_pet_id,
                        pet_name.strip() or "Shelter Pet",
                        rescuer_id,
                        active_campaign_id,
                        milestone_id,
                        milestone_label,
                        total_rm,
                        donor_name.strip() or "Kind Malaysian Donor",
                        pledge_type,
                        note.strip(),
                    ),
                )

                for alloc in resolved_allocs:
                    conn.execute(
                        """
                        INSERT INTO pledge_allocations (receipt_id, pet_id, milestone_id, amount_rm)
                        VALUES (?, ?, ?, ?)
                        """,
                        (receipt_id, alloc["pet_id"], milestone_id, alloc["amount_rm"]),
                    )

                conn.commit()

                pet_total = 0.0
                if primary_pet_id:
                    row = conn.execute(
                        "SELECT COALESCE(SUM(amount_rm), 0.0) AS total FROM pledge_allocations WHERE pet_id = ?",
                        (primary_pet_id,),
                    ).fetchone()
                    pet_total = round(float(row["total"]), 2) if row else 0.0
                else:
                    pet_total = total_rm
            finally:
                conn.close()

        pet_goal_rm = round(sum(m["amount_rm"] for m in STANDARD_MILESTONES), 2)
        split_summary = (
            f" Split evenly across {len(resolved_allocs)} pets."
            if len(resolved_allocs) > 1
            else ""
        )
        return {
            "receipt_id": receipt_id,
            "timestamp_utc": now_utc,
            "pet_id": primary_pet_id,
            "pet_name": pet_name.strip() or "Shelter Pet",
            "milestone_id": milestone_id,
            "milestone_label": milestone_label,
            "amount_rm": total_rm,
            "donor_name": donor_name.strip() or "Kind Malaysian Donor",
            "pledge_type": pledge_type,
            "allocations": resolved_allocs,
            "pet_total_funded_rm": pet_total,
            "pet_goal_rm": pet_goal_rm,
            "verified_storage": "sqlite_wal",
            "transparency_note": (
                f"Itemized shelter care pledge logged in local SQLite WAL ledger for {milestone_label}.{split_summary} "
                "Zero platform GPU/LLM inference fee deducted."
            ),
        }

    def get_pet_funding_map(self) -> dict[str, float]:
        """Return total RM allocated per PetID across single pledges and multi-pet bundles."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT pet_id, COALESCE(SUM(amount_rm), 0.0) AS total FROM pledge_allocations GROUP BY pet_id"
                ).fetchall()
                return {str(r["pet_id"]): round(float(r["total"]), 2) for r in rows}
            finally:
                conn.close()

    def get_pet_milestone_breakdown(self, pet_id: str) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """Return milestone_id -> allocated RM map and recent pledges touching this pet."""
        with self._lock:
            conn = self._connect()
            try:
                ms_rows = conn.execute(
                    """
                    SELECT milestone_id, COALESCE(SUM(amount_rm), 0.0) AS total
                    FROM pledge_allocations
                    WHERE pet_id = ?
                    GROUP BY milestone_id
                    """,
                    (pet_id,),
                ).fetchall()
                pledge_rows = conn.execute(
                    """
                    SELECT p.*, a.amount_rm AS allocated_rm
                    FROM pledges p
                    JOIN pledge_allocations a ON a.receipt_id = p.receipt_id
                    WHERE a.pet_id = ?
                    ORDER BY p.timestamp_utc DESC
                    LIMIT 12
                    """,
                    (pet_id,),
                ).fetchall()
                return (
                    {str(r["milestone_id"]): round(float(r["total"]), 2) for r in ms_rows},
                    [dict(r) for r in pledge_rows],
                )
            finally:
                conn.close()

    def list_campaigns_and_pledges(self, limit: int = 30) -> dict[str, Any]:
        """Return summary totals, active campaign bundles, and recent pledges with accurate pet counts."""
        with self._lock:
            conn = self._connect()
            try:
                totals = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(amount_rm), 0.0) AS total_rm,
                        COUNT(*) AS total_pledges
                    FROM pledges
                    """
                ).fetchone()
                uniq_row = conn.execute(
                    "SELECT COUNT(DISTINCT pet_id) AS unique_pets FROM pledge_allocations"
                ).fetchone()
                camp_rows = conn.execute(
                    "SELECT * FROM campaigns ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                pledge_rows = conn.execute(
                    "SELECT * FROM pledges ORDER BY timestamp_utc DESC LIMIT ?",
                    (limit,),
                ).fetchall()

                campaigns = []
                for r in camp_rows:
                    item = dict(r)
                    try:
                        item["pet_ids"] = json.loads(item.pop("pet_ids_json", "[]"))
                    except json.JSONDecodeError:
                        item["pet_ids"] = []
                    campaigns.append(item)

                return {
                    "total_pledged_rm": round(float(totals["total_rm"]), 2) if totals else 0.0,
                    "total_pledges": int(totals["total_pledges"]) if totals else 0,
                    "unique_pets_funded": int(uniq_row["unique_pets"]) if uniq_row else 0,
                    "sqlite_wal": self.wal_enabled,
                    "campaigns": campaigns,
                    "recent_pledges": [dict(r) for r in pledge_rows],
                }
            finally:
                conn.close()
