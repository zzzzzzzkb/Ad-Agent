import sqlite3
from pathlib import Path
from typing import Iterable

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "ad_metrics.db"


def init_db(db_path: str | None = None) -> None:
    """Create ad_metrics table and insert some sample data if empty."""
    path = Path(db_path) if db_path is not None else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS ad_metrics (
            date TEXT,
            campaign TEXT,
            ctr REAL,
            cvr REAL,
            spend REAL,
            impressions INTEGER,
            clicks INTEGER,
            conversions INTEGER
        )
        """
    )

    # check if table already has data
    cur.execute("SELECT COUNT(*) FROM ad_metrics")
    (count,) = cur.fetchone() or (0,)

    if count == 0:
        rows: Iterable[tuple] = [
            ("2025-12-01", "Brand_A_Search", 0.05, 0.02, 500.0, 10000, 500, 200),
            ("2025-12-02", "Brand_A_Search", 0.045, 0.018, 480.0, 9500, 430, 170),
            ("2025-12-01", "Brand_B_Video", 0.04, 0.015, 800.0, 20000, 800, 300),
            ("2025-12-02", "Brand_B_Video", 0.042, 0.017, 820.0, 21000, 880, 350),
            ("2025-12-01", "Retargeting_Campaign", 0.08, 0.05, 300.0, 5000, 400, 250),
            ("2025-12-02", "Retargeting_Campaign", 0.082, 0.052, 320.0, 5100, 420, 260),
        ]
        cur.executemany(
            "INSERT INTO ad_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":  # simple manual init
    init_db()
    print(f"Initialized DB at {DB_PATH}")
