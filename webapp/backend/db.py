"""SQLite WAL persistence layer for FurFund Studio pledges and micro-campaigns."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import STANDARD_MILESTONES


class FurFundDB:
    """Thread-safe SQLite WAL store for milestone pledges and shelter bundles."""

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
                        estimated_risk_reduction_pct REAL NOT NULL DEFAULT 0.0,
                        note TEXT NOT NULL DEFAULT ''
                    );

                    CREATE INDEX IF NOT EXISTS idx_pledges_pet_id ON pledges(pet_id);
                    CREATE INDEX IF NOT EXISTS idx_pledges_ts ON pledges(timestamp_utc DESC);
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
    ) -> dict[str, Any]:
        """Atomically persist a pledge (and optional micro-campaign bundle) and return receipt."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        receipt_id = f"FF-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"

        milestone_lookup = {m["id"]: m for m in STANDARD_MILESTONES}
        if milestone_id in milestone_lookup:
            est_drop = float(milestone_lookup[milestone_id]["risk_reduction_pct"])
        elif pledge_type == "glow_up":
            est_drop = round(min(6.0, max(1.5, amount_rm * 0.25)), 1)
        else:
            est_drop = round(min(22.0, max(2.0, amount_rm / 15.0)), 1)

        with self._lock:
            conn = self._connect()
            try:
                active_campaign_id = campaign_id
                if pledge_type == "campaign_bundle" and bundled_pet_ids:
                    active_campaign_id = active_campaign_id or f"CMP-{uuid.uuid4().hex[:8].upper()}"
                    goal_rm = max(amount_rm, float(len(bundled_pet_ids)) * 180.0)
                    title = f"Micro-Campaign Bundle ({len(bundled_pet_ids)} High-Risk Pets)"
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
                            json.dumps(bundled_pet_ids),
                            goal_rm,
                            float(amount_rm),
                            now_utc,
                        ),
                    )
                elif active_campaign_id:
                    conn.execute(
                        "UPDATE campaigns SET raised_rm = raised_rm + ? WHERE campaign_id = ?",
                        (float(amount_rm), active_campaign_id),
                    )

                conn.execute(
                    """
                    INSERT INTO pledges (
                        receipt_id, timestamp_utc, pet_id, pet_name, rescuer_id, campaign_id,
                        milestone_id, milestone_label, amount_rm, donor_name, pledge_type,
                        estimated_risk_reduction_pct, note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        receipt_id,
                        now_utc,
                        pet_id,
                        pet_name.strip() or "Shelter Pet",
                        rescuer_id,
                        active_campaign_id,
                        milestone_id,
                        milestone_label,
                        round(float(amount_rm), 2),
                        donor_name.strip() or "Kind Malaysian Donor",
                        pledge_type,
                        est_drop,
                        note.strip(),
                    ),
                )
                conn.commit()

                pet_total = 0.0
                if pet_id:
                    row = conn.execute(
                        "SELECT COALESCE(SUM(amount_rm), 0.0) AS total FROM pledges WHERE pet_id = ?",
                        (pet_id,),
                    ).fetchone()
                    pet_total = round(float(row["total"]), 2) if row else 0.0
                else:
                    pet_total = round(float(amount_rm), 2)
            finally:
                conn.close()

        pet_goal_rm = sum(m["amount_rm"] for m in STANDARD_MILESTONES)  # RM 435.00 full care bundle
        return {
            "receipt_id": receipt_id,
            "timestamp_utc": now_utc,
            "pet_id": pet_id,
            "pet_name": pet_name.strip() or "Shelter Pet",
            "milestone_id": milestone_id,
            "milestone_label": milestone_label,
            "amount_rm": round(float(amount_rm), 2),
            "donor_name": donor_name.strip() or "Kind Malaysian Donor",
            "pledge_type": pledge_type,
            "estimated_risk_reduction_pct": est_drop,
            "pet_total_funded_rm": pet_total,
            "pet_goal_rm": pet_goal_rm,
            "verified_storage": "sqlite_wal",
            "transparency_note": (
                f"100% itemized pledge logged in FurFund Studio SQLite WAL ledger for {milestone_label}. "
                "Zero platform GPU/LLM overhead deducted."
            ),
        }

    def get_pet_funding_map(self) -> dict[str, float]:
        """Return total RM funded per PetID."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT pet_id, COALESCE(SUM(amount_rm), 0.0) AS total FROM pledges WHERE pet_id IS NOT NULL GROUP BY pet_id"
                ).fetchall()
                return {str(r["pet_id"]): round(float(r["total"]), 2) for r in rows}
            finally:
                conn.close()

    def get_pet_milestone_breakdown(self, pet_id: str) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """Return milestone_id -> funded RM map and recent pledges for one pet."""
        with self._lock:
            conn = self._connect()
            try:
                ms_rows = conn.execute(
                    "SELECT milestone_id, COALESCE(SUM(amount_rm), 0.0) AS total FROM pledges WHERE pet_id = ? GROUP BY milestone_id",
                    (pet_id,),
                ).fetchall()
                pledge_rows = conn.execute(
                    "SELECT * FROM pledges WHERE pet_id = ? ORDER BY timestamp_utc DESC LIMIT 12",
                    (pet_id,),
                ).fetchall()
                return (
                    {str(r["milestone_id"]): round(float(r["total"]), 2) for r in ms_rows},
                    [dict(r) for r in pledge_rows],
                )
            finally:
                conn.close()

    def list_campaigns_and_pledges(self, limit: int = 30) -> dict[str, Any]:
        """Return summary totals, active campaign bundles, and recent pledges."""
        with self._lock:
            conn = self._connect()
            try:
                totals = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(amount_rm), 0.0) AS total_rm,
                        COUNT(*) AS total_pledges,
                        COUNT(DISTINCT pet_id) AS unique_pets
                    FROM pledges
                    """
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
                    "unique_pets_funded": int(totals["unique_pets"]) if totals else 0,
                    "sqlite_wal": self.wal_enabled,
                    "campaigns": campaigns,
                    "recent_pledges": [dict(r) for r in pledge_rows],
                }
            finally:
                conn.close()
