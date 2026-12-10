"""SQLite store for the CFPB complaint sample, plus a vector index over narratives.

The MCP server is a thin layer over these functions, so they are unit-testable without a server.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from typing import Any

import numpy as np

from .config import COMPLAINTS_PATH

COLS = ["complaint_id", "date_received", "product", "sub_product", "issue", "sub_issue", "company",
        "state", "tags", "company_response", "timely", "narrative", "split"]
GROUPABLE = {"product", "issue", "company", "tags", "company_response", "state"}


class Store:
    def __init__(self, path=COMPLAINTS_PATH):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        self.con = sqlite3.connect(":memory:", check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute(f"CREATE TABLE complaints({', '.join(c + ' TEXT' for c in COLS)})")
        self.con.execute("CREATE TABLE drafts(draft_id INTEGER PRIMARY KEY AUTOINCREMENT, complaint_id TEXT, priority TEXT, summary TEXT, status TEXT)")
        self.con.executemany(f"INSERT INTO complaints VALUES ({','.join('?' * len(COLS))})", [tuple(r[c] for c in COLS) for r in rows])
        self._ids = [r["complaint_id"] for r in rows]
        self._vec = None

    # ---------- lookups ----------
    LABEL_FIELDS = ("product", "sub_product", "issue", "sub_issue", "company_response", "timely")

    def get_complaint(self, complaint_id: str, max_chars: int = 1500, include_labels: bool = False) -> dict[str, Any]:
        """By default the CFPB labels (product, issue, outcome) are withheld: they are the eval's gold labels,
        so the copilot has to infer them from the narrative, as triage would on a fresh complaint."""
        row = self.con.execute("SELECT * FROM complaints WHERE complaint_id=?", (str(complaint_id).strip(),)).fetchone()
        if not row:
            return {"error": f"complaint {complaint_id} not found"}
        d = dict(row)
        d.pop("split", None)
        if not include_labels:
            for f in self.LABEL_FIELDS:
                d.pop(f, None)
        d["narrative"] = d["narrative"][:max_chars]
        rec = date.fromisoformat(d["date_received"][:10])
        d["regulator_response_due"] = (rec + timedelta(days=15)).isoformat()
        d["final_response_due"] = (rec + timedelta(days=60)).isoformat()
        return d

    def search(self, query: str = "", product: str = "", issue: str = "", company: str = "", tag: str = "", limit: int = 10) -> list[dict]:
        sql, args = "SELECT complaint_id, date_received, product, issue, company, tags, company_response FROM complaints WHERE 1=1", []
        for col, val in (("narrative", query), ("product", product), ("issue", issue), ("company", company), ("tags", tag)):
            if val:
                sql += f" AND {col} LIKE ?"
                args.append(f"%{val}%")
        sql += " ORDER BY date_received DESC LIMIT ?"
        args.append(int(limit))
        return [dict(r) for r in self.con.execute(sql, args)]

    def stats(self, group_by: str = "product", product: str = "", top: int = 10) -> dict[str, Any]:
        if group_by not in GROUPABLE:
            return {"error": f"group_by must be one of {sorted(GROUPABLE)}"}
        where, args = ("WHERE product LIKE ?", [f"%{product}%"]) if product else ("", [])
        total = self.con.execute(f"SELECT COUNT(*) FROM complaints {where}", args).fetchone()[0]
        rows = self.con.execute(
            f"SELECT {group_by} AS k, COUNT(*) AS n, SUM(timely='Yes') AS timely FROM complaints {where} "
            f"GROUP BY {group_by} ORDER BY n DESC LIMIT ?", args + [int(top)]).fetchall()
        relief = self.con.execute(f"SELECT COUNT(*) FROM complaints {where} {'AND' if where else 'WHERE'} company_response LIKE 'Closed with%relief'", args).fetchone()[0]
        timely = self.con.execute(f"SELECT COUNT(*) FROM complaints {where} {'AND' if where else 'WHERE'} timely='Yes'", args).fetchone()[0]
        return {"total": total, "timely_rate_pct": round(100 * timely / total, 1) if total else None,
                "relief_rate_pct": round(100 * relief / total, 1) if total else None,
                "groups": [{"value": r["k"] or "(none)", "count": r["n"], "timely_pct": round(100 * r["timely"] / r["n"], 1)} for r in rows]}

    # ---------- semantic search over narratives ----------
    def _index(self):
        if self._vec is None:
            from .rag.index import LSA
            from .rag.ingest import Chunk
            texts = [r[0] for r in self.con.execute("SELECT narrative FROM complaints")]
            self._lsa = LSA([Chunk(i, "", "", 0, "", t) for i, t in enumerate(texts)], dim=96)
            self._vec = self._lsa.emb
        return self._lsa

    def similar(self, text: str = "", complaint_id: str = "", k: int = 5) -> list[dict]:
        lsa = self._index()
        if complaint_id:
            c = self.get_complaint(complaint_id, max_chars=10_000, include_labels=True)
            if "error" in c:
                return [c]
            text = c["narrative"]
        sims = self._vec @ lsa.encode(text)
        out = []
        for i in np.argsort(-sims):
            if self._ids[i] == complaint_id:
                continue
            r = self.con.execute("SELECT complaint_id, product, issue, company FROM complaints WHERE complaint_id=?", (self._ids[i],)).fetchone()
            out.append({**dict(r), "similarity": round(float(sims[i]), 3)})
            if len(out) == k:
                break
        return out

    # ---------- the only write: a draft that a human must approve ----------
    def draft_escalation(self, complaint_id: str, priority: str, summary: str) -> dict[str, Any]:
        if "error" in self.get_complaint(complaint_id):
            return {"error": f"complaint {complaint_id} not found"}
        cur = self.con.execute("INSERT INTO drafts(complaint_id, priority, summary, status) VALUES (?,?,?,?)",
                               (complaint_id, priority, summary, "awaiting_human_approval"))
        return {"draft_id": cur.lastrowid, "complaint_id": complaint_id, "priority": priority, "status": "awaiting_human_approval"}
