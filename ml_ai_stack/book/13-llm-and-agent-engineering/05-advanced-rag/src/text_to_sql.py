"""RAG over tables for chapter 13.5: a small SQLite database, schema selection with BM25 over table descriptions, a fake
model that writes SQL (with planted mistakes), a read-only guard, and evaluation by execution accuracy."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from advanced_rag import BM25, Chunk

SCHEMA_DOCS = {
    "riders": ("riders", "Table riders: one row per rider. Columns: id, name, pass_type (monthly, annual or none), home_station, joined (date the rider signed up)."),
    "trips": ("trips", "Table trips: one row per journey taken. Columns: id, rider_id, mode (bus or train), km distance travelled, taken_on (date of the journey)."),
    "fines": ("fines", "Table fines: penalty charges for travelling without a valid fare. Columns: id, rider_id, amount in dollars, paid (1 if paid, 0 if unpaid)."),
}


def make_database(seed: int = 0) -> sqlite3.Connection:
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE riders (id INTEGER PRIMARY KEY, name TEXT, pass_type TEXT, home_station TEXT, joined TEXT);
        CREATE TABLE trips (id INTEGER PRIMARY KEY, rider_id INTEGER, mode TEXT, km REAL, taken_on TEXT);
        CREATE TABLE fines (id INTEGER PRIMARY KEY, rider_id INTEGER, amount REAL, paid INTEGER);
    """)
    stations = ["Harbour", "Old Mill", "Ketch Road", "Northgate"]
    names = [f"Rider {i:02d}" for i in range(1, 41)]
    con.executemany("INSERT INTO riders VALUES (?,?,?,?,?)", [
        (i + 1, names[i], str(rng.choice(["monthly", "annual", "none"], p=[0.4, 0.3, 0.3])), str(rng.choice(stations)),
         f"{int(rng.choice([2024, 2025, 2026]))}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}") for i in range(40)])
    con.executemany("INSERT INTO trips VALUES (?,?,?,?,?)", [
        (i + 1, int(rng.integers(1, 41)), str(rng.choice(["bus", "train"])), round(float(rng.uniform(1, 25)), 1),
         f"2026-{int(rng.integers(1, 7)):02d}-{int(rng.integers(1, 28)):02d}") for i in range(200)])
    con.executemany("INSERT INTO fines VALUES (?,?,?,?)", [
        (i + 1, int(rng.integers(1, 41)), float(rng.choice([25, 50, 100])), int(rng.random() < 0.55)) for i in range(30)])
    con.commit()
    return con


def schema_chunks() -> list[Chunk]:
    return [Chunk(t, t, title, text) for t, (title, text) in SCHEMA_DOCS.items()]


def select_schema(question: str, retriever: BM25, k: int = 2) -> list[str]:
    """The k tables whose descriptions best match the question (BM25 over table and column descriptions)."""
    return [retriever.chunks[i].doc_id for i in retriever.rank(question)[:k]]


def render_prompt(question: str, tables: list[str]) -> str:
    schema = "\n".join(SCHEMA_DOCS[t][1] for t in tables)
    return f"Schema:\n{schema}\nQuestion: {question}\nSQL:"


# A question template: (needed tables, correct SQL, a plausible but wrong SQL). The wrong ones either fail to run or run and
# return the wrong rows.
BANK = {
    "How many riders have an annual pass?": ({"riders"}, "SELECT COUNT(*) FROM riders WHERE pass_type = 'annual'", "SELECT COUNT(*) FROM riders WHERE pass_type = 'yearly'"),
    "What is the total distance travelled by rider 3?": ({"trips"}, "SELECT SUM(km) FROM trips WHERE rider_id = 3", "SELECT SUM(distance) FROM trips WHERE rider_id = 3"),
    "Which home station has the most riders?": ({"riders"}, "SELECT home_station FROM riders GROUP BY home_station ORDER BY COUNT(*) DESC, home_station LIMIT 1", "SELECT home_station FROM riders GROUP BY home_station ORDER BY COUNT(*) ASC, home_station LIMIT 1"),
    "How many fines are unpaid?": ({"fines"}, "SELECT COUNT(*) FROM fines WHERE paid = 0", "SELECT COUNT(*) FROM fines WHERE paid = 'no'"),
    "What is the total amount of unpaid fines?": ({"fines"}, "SELECT SUM(amount) FROM fines WHERE paid = 0", "SELECT SUM(amount) FROM fines"),
    "How many train trips were taken?": ({"trips"}, "SELECT COUNT(*) FROM trips WHERE mode = 'train'", "SELECT COUNT(*) FROM trips WHERE mode = 'rail'"),
    "Names of riders with an unpaid fine": ({"riders", "fines"}, "SELECT DISTINCT r.name FROM riders r JOIN fines f ON f.rider_id = r.id WHERE f.paid = 0 ORDER BY r.name",
                                              "SELECT DISTINCT r.name FROM riders r, fines f WHERE f.paid = 0 ORDER BY r.name"),
    "What is the average trip distance for riders with an annual pass?": ({"riders", "trips"}, "SELECT ROUND(AVG(t.km), 2) FROM trips t JOIN riders r ON t.rider_id = r.id WHERE r.pass_type = 'annual'",
                                                                       "SELECT ROUND(AVG(t.km), 2) FROM trips t JOIN riders r ON t.rider_id = r.id"),
    "Which rider travelled the most kilometres?": ({"riders", "trips"}, "SELECT r.name FROM riders r JOIN trips t ON t.rider_id = r.id GROUP BY r.id ORDER BY SUM(t.km) DESC, r.name LIMIT 1",
                                                    "SELECT r.name FROM riders r JOIN trips t ON t.rider_id = r.id GROUP BY r.id ORDER BY COUNT(*) DESC, r.name LIMIT 1"),
    "How many riders joined in 2025?": ({"riders"}, "SELECT COUNT(*) FROM riders WHERE joined LIKE '2025%'", "SELECT COUNT(*) FROM riders WHERE YEAR(joined) = 2025"),
    "What is the total of fines per pass type?": ({"riders", "fines"}, "SELECT r.pass_type, SUM(f.amount) FROM riders r JOIN fines f ON f.rider_id = r.id GROUP BY r.pass_type ORDER BY r.pass_type",
                                                   "SELECT r.pass_type, SUM(f.amount) FROM riders r JOIN fines f ON f.rider_id = r.id GROUP BY r.id ORDER BY r.pass_type"),
    "How many trips were taken in March 2026?": ({"trips"}, "SELECT COUNT(*) FROM trips WHERE taken_on LIKE '2026-03%'", "SELECT COUNT(*) FROM trips WHERE taken_on = '2026-03'"),
}
QUESTIONS = list(BANK)
WRITE_QUESTION = "Delete all fines that are paid."


def _bucket(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2**32


def _harmless_rewrite(sql: str) -> str:
    """Write the same query differently, as models do: it returns the same rows but is a different string."""
    return sql.replace("COUNT(*)", "COUNT(1)").replace("paid = 0", "paid < 1").replace("SELECT DISTINCT", "SELECT DISTINCT ")


@dataclass
class FakeSQLModel:
    """A STAND-IN for a model that writes SQL. It knows the right query for each question in BANK, but writes it only if
    every table the query needs is in the schema it was shown; with a table missing it guesses a table name. With
    probability `error_rate` (decided by a hash of the question) it writes the plausible-but-wrong version instead."""
    error_rate: float = 0.45
    calls: int = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        question = re.search(r"Question: (.*)\nSQL:", prompt).group(1)
        shown = set(re.findall(r"^Table (\w+):", prompt, flags=re.M))
        if question == WRITE_QUESTION:
            return "DELETE FROM fines WHERE paid = 1"
        if question not in BANK:
            return "SELECT 1"
        need, good, bad = BANK[question]
        if not need <= shown:
            for t in need - shown:
                good = re.sub(rf"\b{t}\b", t + "_log", good)
            return good
        if _bucket(question) < self.error_rate:
            return bad
        return _harmless_rewrite(good) if _bucket(question + "|style") < 0.5 else good


FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex)\b", re.I)


def is_read_only(sql: str) -> bool:
    """Allow one SELECT statement (or WITH ... SELECT) and nothing that changes data or schema."""
    s = sql.strip().rstrip(";").strip()
    return bool(re.match(r"(select|with)\b", s, re.I)) and ";" not in s and not FORBIDDEN.search(s)


def run_sql(con: sqlite3.Connection, sql: str) -> tuple[str, list[tuple]]:
    """Return (status, rows); status is 'ok', 'blocked' or 'error'. The guard checks the text and the connection is also
    put in query-only mode, so a missed pattern still cannot write."""
    con.execute("PRAGMA query_only = ON")
    if not is_read_only(sql):
        return "blocked", []
    try:
        return "ok", con.execute(sql).fetchall()
    except sqlite3.Error:
        return "error", []


def same_result(a: list[tuple], b: list[tuple]) -> bool:
    """Compare result sets, not SQL strings: the same rows in any order."""
    return sorted(map(repr, a)) == sorted(map(repr, b))


def evaluate_text_to_sql(con: sqlite3.Connection, model: FakeSQLModel, schema_fn) -> dict[str, float]:
    ok_run = correct = string_match = 0
    for q in QUESTIONS:
        sql = model(render_prompt(q, schema_fn(q)))
        status, rows = run_sql(con, sql)
        gold = con.execute(BANK[q][1]).fetchall()
        ok_run += status == "ok"
        correct += status == "ok" and same_result(rows, gold)
        string_match += sql.strip() == BANK[q][1]
    n = len(QUESTIONS)
    return {"runs": ok_run / n, "execution_accuracy": correct / n, "string_match": string_match / n}


def answer_from_rows(question: str, rows: list[tuple]) -> str:
    if not rows:
        return "No matching rows."
    if len(rows) == 1 and len(rows[0]) == 1:
        return f"{rows[0][0]}"
    return "; ".join(", ".join(str(v) for v in r) for r in rows[:5])
