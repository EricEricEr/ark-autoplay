"""核对独立关卡目录的完整性、模式隔离与无作业时的零计数。"""

import json

import pytest

from bridge.cloud.__main__ import main
from bridge.cloud.store import CloudStore
from bridge.collector.storage import write_json
from tests.test_cloud_collection import capabilities, entry, register
from tests.test_cloud_collection import server as server  # noqa: F401

STAGES = [
    {"stage_id": "main_00-01", "code": "0-1"},
    {"stage_id": "main_00-01#f#", "code": "0-1"},
    {"stage_id": "main_01-07#f#", "code": "1-7"},
    {"stage_id": "main_03-08#f#", "code": "3-8"},
]


def test_stages_without_jobs_are_visible_with_zero_counts_and_never_dispatched(server):
    store, _ = server
    store.import_catalog([entry()])
    store.seed_counts([{"dataset": "prescribed", "stage": "main_00-01", "accepted": 2}])
    previous = store.public_stats()["datasets"]["prescribed"]["totals"]
    assert store.import_stages(iter(STAGES)) == {
        "imported_stages": 4,
        "catalog_stages": 4,
    }
    progress = store.public_stats()
    assert progress["catalog_stages"] == 4
    for kind, group in progress["datasets"].items():
        rows = {row["stage"]: row for row in group["stages"]}
        assert len(rows) == 4
        for stage in STAGES[1:]:
            row = rows[stage["stage_id"]]
            assert row["mode"] == "challenge" and row["mode_label"] == "突袭"
            assert all(
                row[key] == 0
                for key in (
                    "planned",
                    "in_flight",
                    "attempted",
                    "entered",
                    "won",
                    "accepted",
                )
            )
        if kind == "prescribed":
            assert group["totals"] == previous
            assert rows["main_00-01"]["accepted"] == 2
    account = register(store)
    tasks = store.tasks(
        account["account_id"],
        {"roster_version": account["roster_version"], "capabilities": capabilities()},
    )
    assert len(tasks["jobs"]) == 1
    assert tasks["jobs"][0]["source"]["stage_id_raw"] == "main_00-01"


def test_stage_import_is_idempotent_and_survives_restart(server):
    store, _ = server
    store.import_stages(STAGES)
    store.import_catalog([entry()])
    store.import_stages(STAGES)
    restarted = CloudStore(
        store.root, enrollment_key=store.enrollment_key, admin_token=store.admin_token
    )
    assert restarted.public_stats()["catalog_stages"] == 4
    with restarted.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM catalog").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM catalog_stage").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"stage_id": "main_01-07#f#"},
        {"stage_id": "main_01-07#f#", "code": ""},
        {"stage_id": "main_00-01", "code": "1-7"},
    ],
)
def test_bad_stage_import_rolls_back_without_losing_existing_rows(server, bad):
    store, _ = server
    store.import_catalog([entry()])
    with pytest.raises(ValueError):
        store.import_stages([STAGES[1], bad])
    assert store.public_stats()["catalog_stages"] == 1


@pytest.mark.parametrize("extension", ["json", "jsonl", "jsonl.gz"])
def test_cli_imports_verified_stage_directory_without_creating_jobs(
    server, tmp_path, capsys, extension
):
    import gzip

    store, _ = server
    config = tmp_path / "server.local.json"
    write_json(
        config,
        {
            "data_dir": str(store.root),
            "enrollment_key": store.enrollment_key,
            "admin_token": store.admin_token,
        },
    )
    path = tmp_path / ("stages." + extension)
    if extension == "json":
        write_json(path, STAGES)
    else:
        content = "\n".join(json.dumps(row) for row in STAGES) + "\n"
        if extension.endswith("gz"):
            path.write_bytes(gzip.compress(content.encode()))
        else:
            path.write_text(content, encoding="utf-8-sig")
    assert main(["import-stages", "--config", str(config), "--stages", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["catalog_stages"] == 4
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM catalog").fetchone()[0] == 0
