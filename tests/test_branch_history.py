"""Forks retain the history that makes their copied summaries meaningful."""

import sqlite3

import pytest

from kiwibro import ledger
from kiwibro.db import Database


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "kiwibro.db")
    database.initialize()
    return database


def test_partial_fork_keeps_only_ledger_steps_in_its_history(db):
    source = db.create_conversation(title="Project", private=True)
    cid = source["id"]
    for content in ("Build the app", "Created app.py", "Delete app.py"):
        db.add_message(cid, "user", content)
    db.add_ledger_entry(cid, 1, "ask", "Build the app")
    db.add_ledger_entry(cid, 2, "file", "app.py", "written")
    db.add_ledger_entry(cid, 3, "file", "app.py", "deleted")
    db.update_conversation(cid, summary="Built app.py", summary_through_seq=2)

    branch = db.fork_conversation(cid, through_seq=2)
    assert branch["private"] is True
    assert branch["summary_through_seq"] == 2
    entries = db.list_ledger(branch["id"])
    assert [(row["seq"], row["detail"]) for row in entries] == [(1, ""), (2, "written")]
    assert "app.py" in ledger.block(db, branch["id"], 2)
    assert "deleted" not in ledger.block(db, branch["id"], 2)
    assert {row["id"] for row in entries}.isdisjoint(row["id"] for row in db.list_ledger(cid))
    db.delete_ledger(branch["id"])
    assert len(db.list_ledger(cid)) == 3


def test_fork_rolls_back_if_ledger_copy_fails(db):
    cid = db.create_conversation()["id"]
    db.add_message(cid, "user", "Build the app")
    db.add_ledger_entry(cid, 1, "ask", "Build the app")
    with db.connect() as conn:
        conn.execute("""CREATE TRIGGER refuse_fork_ledger BEFORE INSERT ON ledger
                        BEGIN SELECT RAISE(ABORT, 'ledger failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="ledger failed"):
        db.fork_conversation(cid)
    assert [row["id"] for row in db.list_conversations()] == [cid]


def test_fork_cut_beyond_transcript_does_not_copy_future_ledger(db):
    cid = db.create_conversation()["id"]
    db.add_message(cid, "user", "First step")
    db.add_ledger_entry(cid, 1, "ask", "First step")
    db.add_ledger_entry(cid, 2, "ask", "Not in the transcript")
    db.update_conversation(cid, extracted_through_seq=2)

    branch = db.fork_conversation(cid, through_seq=99)
    assert [row["seq"] for row in db.list_ledger(branch["id"])] == [1]
    assert branch["extracted_through_seq"] == 1
