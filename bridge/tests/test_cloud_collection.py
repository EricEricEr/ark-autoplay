"""云端协作验收：真实本地HTTP、账号隔离、缺口派单、断点与质量记账。"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from bridge.cloud import RETENTION_SECONDS
from bridge.cloud.httpd import CloudHTTPServer
from bridge.cloud.matching import eligible
from bridge.cloud.protocol import endpoint, file_hash
from bridge.cloud.store import CloudStore
from bridge.collection_origin import PRESCRIBED, collection_info, dataset_directory
from bridge.collector.cloud_sync import CloudSync
from bridge.collector.service import CollectorService
from bridge.collector.storage import Settings, append_json, read_json, write_json
from tests.test_convert_episodes import _raw


def roster(level=80):
    return {
        "schema": "roster_state/1.0",
        "own_opers": [
            {
                "name": "synthetic_op",
                "elite": 2,
                "level": level,
                "skill_level": 7,
                "potential": 0,
            }
        ],
    }


def entry(number=11, stage="main_00-01", code="0-1", actions=2):
    return {
        "source": {
            "type": "prts.plus",
            "job_id": number,
            "stage_id_raw": stage,
            "execution_key": f"synthetic-{number}",
            "lineup_raw": [
                {
                    "name": "synthetic_op",
                    "skill": 1,
                    "req": {"elite": 2, "level": 20, "skill_level": 7},
                }
            ],
        },
        "maa_job": {
            "stage_name": code,
            "opers": [{"name": "synthetic_op", "skill": 1}],
            "actions": [{"type": "SpeedUp"} for _ in range(actions)],
        },
    }


@pytest.fixture
def server(tmp_path):
    store = CloudStore(
        tmp_path / "server-data",
        enrollment_key="synthetic-enrollment",
        admin_token="synthetic-admin",
    )
    http = CloudHTTPServer(("127.0.0.1", 0), store)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield store, f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    http.server_close()
    thread.join(5)


def register(store, key="a", practice=None):
    return store.register(
        {
            "enrollment_key": "synthetic-enrollment",
            "client_key": key * 40,
            "alias": "same-display-name",
            "roster": practice or roster(),
        }
    )


def capabilities():
    return {"accessible_stages": ["0-1", "0-2"], "support_limit": 1}


def client(tmp_path, url):
    settings = Settings(
        data_dir=str(tmp_path / "client-data"), account_binding="synthetic-account"
    )
    root = Path(settings.data_dir)
    settings.roster_file = str(root / "roster/merged.json")
    write_json(Path(settings.roster_file), roster())
    settings.extras["cloud"] = {
        "enabled": True,
        "url": url,
        "images": "include",
        **capabilities(),
    }
    sync = CloudSync(settings, tmp_path / "profile")
    sync.save_enrollment("synthetic-enrollment")
    return sync


def record(sync, task):
    root = dataset_directory(sync.root, PRESCRIBED)
    path = _raw(root)
    meta = read_json(path / "episode.json")
    meta.update(
        source=copy.deepcopy(task["source"]),
        entered_battle=True,
        battle_states={"n": 2, "file": "battle_states.jsonl"},
        copilot_actions=2,
        collection=collection_info(PRESCRIBED, "job_replay"),
    )
    meta["source"]["collector_attempt_id"] = "synthetic-attempt"
    write_json(path / "episode.json", meta)
    (path / "shots").mkdir()
    (path / "shots/result.png").write_bytes(b"synthetic-original-image-bytes")
    append_json(
        root / "collection_results.jsonl",
        {
            "attempt_id": "synthetic-attempt",
            "collector_account": sync.account,
            "receipt_complete": True,
            "cloud_task_id": task["source"]["cloud_task_id"],
            "episode": str(path / "episode.json"),
            "collection": collection_info(PRESCRIBED, "job_replay"),
        },
    )
    return path


def test_unique_identity_ignores_alias_and_registration_retry_is_stable(server):
    store, _ = server
    a, again, b = register(store), register(store), register(store, "b")
    assert a == again
    assert a["account_id"] != b["account_id"]
    assert store.authenticate(a["token"]) == a["account_id"]
    with pytest.raises(PermissionError):
        store.authenticate("not-an-account")


def test_requirement_unknown_and_access_are_deferred_without_truncating():
    original = entry(actions=600)
    jobs, reason = eligible(original, roster(), capabilities())
    assert not reason and len(jobs[0]["maa_job"]["actions"]) == 600
    assert eligible(original, roster(1), capabilities())[1] == "requirements_not_met"
    missing_skill = roster()
    missing_skill["own_opers"][0]["skill_level"] = None
    assert (
        eligible(original, missing_skill, capabilities())[1]
        == "requirements_unverified"
    )
    assert eligible(original, roster(), {})[1] == "stage_access_unconfirmed"
    assert (
        eligible(original, roster(), {**capabilities(), "blocked_stages": ["0-1"]})[1]
        == "stage_blocked"
    )


def test_inflight_balancing_and_all_eligible_jobs_are_retained(server):
    store, _ = server
    store.import_catalog(
        [entry(number=i) for i in range(1, 42)] + [entry(42, "main_00-02", "0-2")]
    )
    a, b = register(store), register(store, "b")
    request = {"roster_version": a["roster_version"], "capabilities": capabilities()}
    first = store.tasks(a["account_id"], request)
    second = store.tasks(b["account_id"], request)
    assert len(first["jobs"]) == 41
    assert len(second["jobs"]) == 1
    assert second["jobs"][0]["source"]["stage_id_raw"] == "main_00-02"
    stats = store.stats()[PRESCRIBED]["main_00-01"]
    assert stats["planned"] == stats["in_flight"] == 41
    assert not stats.get("accepted")
    assert store.tasks(a["account_id"], request)["jobs"] == first["jobs"]


def test_http_sync_upload_pull_and_retention_end_to_end(server, tmp_path, monkeypatch):
    from bridge.cloud.httpd import Handler

    dispatch = Handler.dispatch

    def cdn_compatibility(handler):
        if not handler.headers.get("User-Agent", "").startswith("ArkCollector/"):
            handler.respond({"error": "test_cdn_rejected_default_agent"}, 403)
            return
        dispatch(handler)

    monkeypatch.setattr(Handler, "dispatch", cdn_compatibility)
    store, url = server
    store.import_catalog([entry()])
    sync = client(tmp_path, url)
    sync.synchronize(force=True)
    task = next(iter(sync.state["entries"].values()))
    original = record(sync, task)
    hashes = {
        str(path): file_hash(path) for path in original.rglob("*") if path.is_file()
    }
    sync.synchronize(force=True)
    stats = store.stats()[PRESCRIBED]["main_00-01"]
    assert stats["attempted"] == 1 and stats["entered"] == 1 and stats["won"] == 1
    assert stats["accepted"] == 1
    sync.synchronize(force=True)
    assert store.stats()[PRESCRIBED]["main_00-01"]["attempted"] == 1
    assert hashes == {
        str(path): file_hash(path) for path in original.rglob("*") if path.is_file()
    }
    assert len(sync.state["receipts"]) == 1
    batch_id = next(iter(sync.state["receipts"]))
    assert store.cleanup(clock=time.time() + RETENTION_SECONDS + 10) == []
    from bridge.cloud.__main__ import pull

    pulled = pull(url, "synthetic-admin", tmp_path / "main-storage")
    assert pulled == [batch_id]
    assert store.batch_path(batch_id).exists()
    assert store.cleanup() == []
    assert store.cleanup(clock=time.time() + RETENTION_SECONDS + 10) == [batch_id]
    assert not store.batch_path(batch_id).exists()
    assert store.stats()[PRESCRIBED]["main_00-01"]["accepted"] == 1
    payload = (tmp_path / "main-storage" / PRESCRIBED / f"{batch_id}.zip").read_bytes()
    assert (
        hashlib.sha256(payload).hexdigest()
        == sync.state["receipts"][batch_id]["sha256"]
    )
    with zipfile.ZipFile(
        tmp_path / "main-storage" / PRESCRIBED / f"{batch_id}.zip"
    ) as archive:
        assert not any(
            "credentials" in name or ".secrets" in name for name in archive.namelist()
        )


def test_resume_same_chunk_and_commit_ack_loss_are_idempotent(server, tmp_path):
    store, url = server
    store.import_catalog([entry()])
    sync = client(tmp_path, url)
    sync.synchronize()
    record(sync, next(iter(sync.state["entries"].values())))
    batch = sync.make_batch(PRESCRIBED, sync.completed())
    account = sync.credentials["account_id"]
    store.begin_batch(account, batch)
    payload = Path(batch["path"]).read_bytes()
    offset = len(payload) // 2
    assert (
        store.append_chunk(account, batch["batch_id"], 0, payload[:offset])["offset"]
        == offset
    )
    assert (
        store.append_chunk(account, batch["batch_id"], 0, payload[:offset])["offset"]
        == offset
    )
    assert store.begin_batch(account, batch)["offset"] == offset
    with pytest.raises(ValueError):
        store.append_chunk(account, batch["batch_id"], 0, b"conflict")
    sync.state["pending"] = [batch]
    sync.upload(batch)
    receipt = store.commit_batch(account, batch["batch_id"])
    assert store.commit_batch(account, batch["batch_id"]) == receipt
    other = register(store, "b")
    with pytest.raises(ValueError):
        store.begin_batch(other["account_id"], batch)


def test_completed_report_is_separate_from_daily_upload(server, tmp_path):
    store, url = server
    store.import_catalog([entry(), entry(12, "main_00-02", "0-2")])
    sync = client(tmp_path, url)
    sync.synchronize()
    record(sync, next(iter(sync.state["entries"].values())))
    sync.synchronize()
    assert not sync.state.get("receipts")
    assert store.stats()[PRESCRIBED]["main_00-01"]["in_flight"] == 0
    assert not store.stats()[PRESCRIBED]["main_00-01"].get("attempted")
    assert len(sync.state["entries"]) == 2


def test_account_switch_and_unfinished_manual_never_mix(server, tmp_path):
    _, url = server
    sync = client(tmp_path, url)
    sync.identify()
    old = sync.credentials["account_id"]
    root = (
        dataset_directory(sync.root, "everyday") / "manual_sessions/synthetic-session"
    )
    meta = {
        "schema": "manual_session/1",
        "session_id": "synthetic-session",
        "phase": "recording",
        "collector_account": sync.account,
        "collection": collection_info("everyday", "manual_observation"),
    }
    write_json(root / "session.json", meta)
    assert not sync.completed()
    meta["phase"] = "complete"
    write_json(root / "session.json", meta)
    assert len(sync.completed()) == 1
    sync.settings.queue_file = "old-account-queue"
    sync.settings.bind_account("synthetic-other-account")
    assert sync.settings.queue_file == ""
    other = CloudSync(sync.settings, sync.home)
    other.save_enrollment("synthetic-enrollment")
    other.identify()
    assert other.credentials["account_id"] != old
    assert not other.completed()


def test_credentials_not_required_on_repeated_roster_read_and_no_admin_access(
    server, tmp_path
):
    _, url = server
    sync = client(tmp_path, url)
    sync.identify()
    calls = []
    request = sync.transport.request
    sync.transport.request = lambda *a, **kw: (calls.append(a[0]), request(*a, **kw))[1]
    sync.identify()
    assert "/v1/roster" not in calls and "/v1/register" not in calls
    with pytest.raises(RuntimeError):
        sync.transport.request("/v1/admin/batches", method="GET")
    with pytest.raises(ValueError):
        endpoint("http://example.invalid")


def test_settings_require_explicit_upload_scope_and_never_enable_supply(tmp_path):
    service = CollectorService(tmp_path / "profile")
    service.settings.data_dir = str(tmp_path / "data")
    with pytest.raises(ValueError, match="截图"):
        service.configure_cloud({"enabled": True, "url": "http://127.0.0.1:19995"})
    assert not service.settings.extras.get("cloud", {}).get("enabled")
    service.configure_cloud(
        {"enabled": True, "url": "http://127.0.0.1:19995", "images": "omit"}
    )
    assert not service.settings.allow_originite and not service.settings.allow_medicine
    assert "enrollment" not in json.dumps(service.runtime_settings(tmp_path / "data"))


def test_skill_requirement_uses_requested_skill_slot():
    practice = roster()
    practice["own_opers"][0]["skills"] = [{"skill_level": 7}, {"skill_level": 10}]
    task = entry()
    task["source"]["lineup_raw"][0].update(skill=2, req={"skill_level": 10})
    task["maa_job"]["opers"][0]["skill"] = 2
    assert eligible(task, practice, capabilities())[0]
    task["source"]["lineup_raw"][0]["skill"] = 1
    assert eligible(task, practice, capabilities())[1] == "requirements_not_met"


def test_roster_update_and_explicit_release_allow_reassignment(server):
    store, _ = server
    store.import_catalog([entry()])
    a, b = register(store), register(store, "b")
    request = {"roster_version": a["roster_version"], "capabilities": capabilities()}
    assert store.tasks(a["account_id"], request)["jobs"]
    assert not store.tasks(b["account_id"], request)["jobs"]
    store.update_roster(a["account_id"], {"roster": roster(1), "alias": "unchanged-id"})
    assert store.tasks(b["account_id"], request)["jobs"]
    store.release_tasks(b["account_id"])
    assert store.stats()[PRESCRIBED]["main_00-01"]["in_flight"] == 0


def test_bad_file_hash_does_not_acknowledge_or_count(server, tmp_path):
    store, url = server
    sync = client(tmp_path, url)
    sync.identify()
    payload = b"not-a-real-data-package"
    value = {
        "batch_id": "syntheticbad",
        "dataset": "prescribed",
        "bytes": len(payload),
        "sha256": "0" * 64,
    }
    store.begin_batch(sync.credentials["account_id"], value)
    store.append_chunk(sync.credentials["account_id"], value["batch_id"], 0, payload)
    with pytest.raises(ValueError):
        store.commit_batch(sync.credentials["account_id"], value["batch_id"])
    assert not store.received_batches()
    assert not store.stats()[PRESCRIBED]


def test_manual_upload_keeps_images_and_rewrites_export_hashes(server, tmp_path):
    from PIL import Image

    from bridge.battle_lifecycle import LifecycleObservation
    from bridge.manual_capture import ManualSession
    from bridge.manual_input import input_event

    store, url = server
    sync = client(tmp_path, url)
    sync.identify()
    directory = dataset_directory(sync.root, "everyday") / "manual_sessions/synthetic"
    session = ManualSession(
        directory,
        "0-1",
        [],
        {"result_confirmation_frames": 2},
        dataset="everyday",
        collector_account=sync.account,
    )
    session.frame(
        LifecycleObservation(False, None, False, {}, Image.new("RGB", (8, 8))), 0, 1
    )
    session.input(input_event("[ 123.0] EV_KEY KEY_A DOWN", "/dev/input/event4", 2), [])
    session.finish("user_stopped")
    original = {
        str(path): file_hash(path) for path in directory.rglob("*") if path.is_file()
    }
    sync.synchronize(force=True)
    assert not store.stats()[PRESCRIBED]
    assert store.stats()["everyday"]["0-1"]["attempted"] == 1
    assert store.stats()["everyday"]["0-1"]["accepted"] == 0
    batch = next(iter(sync.state["receipts"]))
    with zipfile.ZipFile(store.batch_path(batch)) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
        assert (
            archive.read("manual_sessions/synthetic/shots/00000001.png")
            == (directory / "shots/00000001.png").read_bytes()
        )
    assert original == {
        str(path): file_hash(path) for path in directory.rglob("*") if path.is_file()
    }


def test_sync_during_battle_only_stages_new_queue(server, tmp_path, monkeypatch):
    store, url = server
    store.import_catalog([entry()])
    sync = client(tmp_path, url)
    service = CollectorService(sync.home)
    service.settings = sync.settings
    service.settings.queue_file = "currently-running-queue"
    monkeypatch.setattr(service, "is_running", lambda: True)
    result = service.cloud_synchronize(force=True)
    assert result["queue_file"]
    assert service.settings.queue_file == "currently-running-queue"


def test_public_progress_excludes_alias_credentials_and_player_stage_labels(server):
    store, url = server
    store.import_catalog([entry()])
    identity = register(store)
    with store.transaction() as db:
        db.execute(
            "INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)",
            (
                identity["account_id"],
                "private-record",
                "everyday",
                "private-player-stage-label",
                "",
                1,
                0,
                0,
                '{"private-note":"never-public"}',
            ),
        )
    with urllib.request.urlopen(url + "/progress/data") as response:
        payload = response.read().decode()
        assert response.headers["Cache-Control"] == "no-store"
    for private in (
        identity["account_id"],
        identity["token"],
        "same-display-name",
        "private-player-stage-label",
        "never-public",
        "synthetic-admin",
    ):
        assert private not in payload
    result = json.loads(payload)
    assert result["datasets"]["everyday"]["totals"]["attempted"] == 1
    assert result["datasets"]["everyday"]["totals"]["review"] == 1
    assert result["datasets"]["prescribed"]["stages"][0]["code"] == "0-1"


def test_public_page_and_assets_leave_private_api_protected(server):
    _, url = server
    for path in ("/", "/progress.css", "/progress.js", "/health"):
        with urllib.request.urlopen(url + path) as response:
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store"
            assert response.read()
    for path in ("/v1/stats", "/v1/admin/batches"):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url + path)
        assert error.value.code == 403


def test_public_registry_migration_preserves_prior_catalog(server):
    store, _ = server
    store.import_catalog([entry()])
    with store.transaction() as db:
        db.execute("DROP TABLE stage_catalog")
    reopened = CloudStore(
        store.root, enrollment_key="synthetic-enrollment", admin_token="synthetic-admin"
    )
    assert reopened.public_stats()["catalog_stages"] == 1


def test_transport_identifies_collector_for_cdn_compatibility(server, monkeypatch):
    from bridge.cloud.httpd import Handler
    from bridge.cloud.protocol import Transport

    _, url = server
    observed = []
    dispatch = Handler.dispatch

    def capture(handler):
        observed.append(handler.headers.get("User-Agent", ""))
        dispatch(handler)

    monkeypatch.setattr(Handler, "dispatch", capture)
    assert Transport(url).request("/health", method="GET")["status"] == "ok"
    assert observed and observed[0].startswith("ArkCollector/")


def test_dispatch_reads_only_the_next_needed_stage(server, monkeypatch):
    import bridge.cloud.matching as matching

    store, _ = server
    store.import_catalog(iter([entry(), entry(12, "main_00-02", "0-2")]))
    identity = register(store)
    original = matching.eligible
    visited = []

    def evaluate(row, practice, access):
        visited.append(row["source"]["stage_id_raw"])
        return original(row, practice, access)

    monkeypatch.setattr(matching, "eligible", evaluate)
    result = store.tasks(
        identity["account_id"],
        {"roster_version": identity["roster_version"], "capabilities": capabilities()},
    )
    assert len(result["jobs"]) == 1 and visited == ["main_00-01"]
    assert result["deferred_evaluation_complete"] is False
    assert result["remaining"] is None
    assert store.public_stats()["catalog_stages"] == 2


def test_unavailable_catalog_jobs_are_kept_and_accounted(server):
    store, _ = server
    job = entry()
    job["source"]["entry_supported"] = False
    store.import_catalog(iter([job]))
    identity = register(store)
    result = store.tasks(
        identity["account_id"],
        {"roster_version": identity["roster_version"], "capabilities": capabilities()},
    )
    assert not result["jobs"]
    assert result["deferred"][0]["jobs"] == 1
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM catalog").fetchone()[0] == 1


def test_cli_streams_complete_gzip_jsonl_catalog(tmp_path):
    from bridge.cloud.__main__ import main

    config = tmp_path / "server.local.json"
    data = tmp_path / "cloud-data"
    assert main(["init", "--config", str(config), "--data-dir", str(data)]) == 0
    catalog = tmp_path / "catalog.jsonl.gz"
    with gzip.open(catalog, "wt", encoding="utf-8") as stream:
        for index in range(50):
            stream.write(json.dumps(entry(index + 1, actions=365)) + "\n")
    assert main(["import", "--config", str(config), "--queue", str(catalog)]) == 0
    settings = read_json(config)
    store = CloudStore(
        data,
        enrollment_key=settings["enrollment_key"],
        admin_token=settings["admin_token"],
    )
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM catalog").fetchone()[0] == 50
        row = json.loads(db.execute("SELECT entry FROM catalog LIMIT 1").fetchone()[0])
        assert len(row["maa_job"]["actions"]) == 365


def test_get_data_fetches_using_practice_then_starts_without_manual_stage_list(
    server, tmp_path, monkeypatch
):
    store, url = server
    store.import_catalog([entry()])
    profile = tmp_path / "profile"
    practice = tmp_path / "data/roster/merged.json"
    write_json(practice, roster())
    settings = Settings(
        data_dir=str(tmp_path / "data"),
        roster_file=str(practice),
        accepted_notice=True,
        account_binding="synthetic-one-click",
    )
    settings.extras["cloud"] = {"images": "omit"}
    settings.save(profile / "settings.local.json")
    write_json(
        profile / "collector-cloud.local.json",
        {
            "schema": "collector_cloud_bootstrap/1",
            "url": url,
            "enrollment_key": "synthetic-enrollment",
        },
    )
    service = CollectorService(profile)
    started = []
    monkeypatch.setattr(service, "start", lambda **options: started.append(options))
    result = service.get_data_and_collect()
    assert result["queue_file"] and started == [{"cloud_tasks_ready": True}]
    assert not service.settings.allow_originite and not service.settings.allow_medicine
    assert "synthetic-enrollment" not in json.dumps(
        service.runtime_settings(tmp_path / "data")
    )
    from bridge.collector.task_package import load_queue

    _, jobs = load_queue(Path(result["queue_file"]))
    assert jobs[0]["source"]["cloud_entry_verification"] == "runtime_required"
    assert not service.settings.extras["cloud"].get("main_progress")


def test_get_data_requires_real_practice_and_upload_scope_before_network(
    tmp_path, monkeypatch
):
    service = CollectorService(tmp_path / "profile")
    service.settings.data_dir = str(tmp_path / "data")
    service.settings.accepted_notice = True
    service.settings.extras["cloud"] = {"url": "http://127.0.0.1:19993"}
    monkeypatch.setattr(
        service, "cloud_synchronize", lambda **kw: pytest.fail("must not contact cloud")
    )
    with pytest.raises(ValueError, match="练度"):
        service.get_data_and_collect()
    service.settings.roster_file = str(tmp_path / "roster.json")
    write_json(Path(service.settings.roster_file), roster())
    with pytest.raises(ValueError, match="截图"):
        service.get_data_and_collect()
    assert not service.settings.extras["cloud"].get("enabled")


def test_get_data_does_not_take_over_an_existing_capture(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    monkeypatch.setattr(service, "is_running", lambda: True)
    with pytest.raises(RuntimeError, match="局末"):
        service.get_data_and_collect()


def test_runtime_entry_probe_never_overrides_known_unavailable_or_roster_requirements():
    access = {"probe_unconfirmed_stages": True}
    jobs, reason = eligible(entry(), roster(), access)
    assert (
        not reason
        and jobs[0]["source"]["cloud_entry_verification"] == "runtime_required"
    )
    assert eligible(entry(), roster(1), access)[1] == "requirements_not_met"
    assert (
        eligible(entry(), roster(), {**access, "blocked_stages": ["0-1"]})[1]
        == "stage_blocked"
    )
    unavailable = entry()
    unavailable["source"]["entry_supported"] = False
    assert eligible(unavailable, roster(), access)[1] == "entry_unavailable"


def test_bootstrap_read_alone_never_enables_cloud_or_exports_secret(tmp_path):
    profile = tmp_path / "profile"
    write_json(
        profile / "collector-cloud.local.json",
        {
            "schema": "collector_cloud_bootstrap/1",
            "url": "http://127.0.0.1:19992",
            "enrollment_key": "synthetic-private-bootstrap",
        },
    )
    service = CollectorService(profile)
    assert service.settings.extras["cloud"]["url"].endswith(":19992")
    assert not service.settings.extras["cloud"].get("enabled")
    assert "synthetic-private-bootstrap" not in json.dumps(
        service.runtime_settings(tmp_path / "data")
    )


def test_reregister_updates_roster_version_and_prevents_tasks_deadlock(server):
    """已有账号重连 register() 更新练度时，accounts 表必须同步更新 roster/version。"""
    store, _ = server
    store.import_catalog([entry()])
    first = register(store, practice=roster(1))
    assert not store.tasks(
        first["account_id"],
        {"roster_version": first["roster_version"], "capabilities": capabilities()},
    )["jobs"]
    second = register(store, practice=roster(80))
    assert second["account_id"] == first["account_id"]
    assert second["roster_version"] != first["roster_version"]
    pulled = store.tasks(
        second["account_id"],
        {"roster_version": second["roster_version"], "capabilities": capabilities()},
    )
    assert len(pulled["jobs"]) == 1


def test_assigned_tasks_expire_after_ttl_and_can_be_reassigned(tmp_path):
    """客户端掉线超 TTL 未回报确认时，在途 assigned 任务自动释放供其他客户端领取。"""
    store = CloudStore(
        tmp_path / "ttl-store",
        enrollment_key="synthetic-enrollment",
        admin_token="synthetic-admin",
        task_ttl_seconds=60.0,
    )
    store.import_catalog([entry()])
    a, b = register(store, "a"), register(store, "b")
    req = {"roster_version": a["roster_version"], "capabilities": capabilities()}
    assert len(store.tasks(a["account_id"], req, clock=1000.0)["jobs"]) == 1
    assert not store.tasks(b["account_id"], req, clock=1030.0)["jobs"]
    assert store.stats(clock=1030.0)[PRESCRIBED]["main_00-01"]["in_flight"] == 1
    reassigned = store.tasks(b["account_id"], req, clock=1061.0)
    assert len(reassigned["jobs"]) == 1
    assert store.stats(clock=1061.0)[PRESCRIBED]["main_00-01"]["in_flight"] == 1


def test_sqlite_wal_enabled_and_archive_verification_runs_outside_global_lock(
    server, tmp_path, monkeypatch
):
    """SQLite 开启 WAL 与 busy_timeout，且解压哈希校验不在全局锁内执行。"""
    import bridge.cloud.store as store_mod

    store, url = server
    with store.transaction() as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        busy = db.execute("PRAGMA busy_timeout").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert int(busy) >= 5000

    store.import_catalog([entry()])
    sync = client(tmp_path, url)
    sync.synchronize()
    record(sync, next(iter(sync.state["entries"].values())))
    batch = sync.make_batch(PRESCRIBED, sync.completed())
    account = sync.credentials["account_id"]
    store.begin_batch(account, batch)
    payload = Path(batch["path"]).read_bytes()
    store.append_chunk(account, batch["batch_id"], 0, payload)

    real_verify = store_mod.verify_archive
    concurrent_probe_ok = False

    def checked_verify(path, dataset):
        nonlocal concurrent_probe_ok
        # 在另一线程中验证全局 store.lock 未被当前线程持有！
        acquired = []

        def worker():
            got = store.lock.acquire(blocking=False)
            if got:
                store.lock.release()
            acquired.append(got)

        th = threading.Thread(target=worker)
        th.start()
        th.join(5)
        concurrent_probe_ok = bool(acquired and acquired[0])
        return real_verify(path, dataset)

    monkeypatch.setattr(store_mod, "verify_archive", checked_verify)
    receipt = store.commit_batch(account, batch["batch_id"])
    assert receipt["confirmed"] is True
    assert concurrent_probe_ok is True
