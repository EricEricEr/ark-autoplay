"""采集用途端到端回归：开始即分库、导出不串库、旧记录不猜填、旧账本可续跑。"""

import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from bridge.battle_lifecycle import LifecycleObservation
from bridge.collection_origin import (
    EVERYDAY,
    PRESCRIBED,
    UNCLASSIFIED,
    collection_info,
    collection_of,
    dataset_directory,
)
from bridge.collector.exporting import export_data
from bridge.collector.resilience import account_key
from bridge.collector.service import CollectorService
from bridge.collector.storage import Settings, append_json, read_json, write_json
from bridge.collector.supervisor import run
from bridge.convert_episodes import convert
from bridge.manual_capture import ManualSession
from bridge.manual_input import input_event
from bridge.replay_controller import ReplayController


def recorded(root: Path, dataset: str, name: str, *, legacy=False) -> Path:
    directory = root if legacy else dataset_directory(root, dataset)
    if not legacy:
        write_json(
            directory / "DATASET.json", collection_info(dataset, "manual_observation")
        )
    session_dir = directory / "manual_sessions" / name
    session = ManualSession(
        session_dir, "SYNTHETIC", [], {"result_confirmation_frames": 2}, dataset=dataset
    )
    observed = LifecycleObservation(
        False, None, False, {}, Image.new("RGB", (8, 8), "white")
    )
    session.frame(observed, 0, 10)
    session.input(
        input_event("[ 123.0] EV_KEY KEY_A DOWN", "/dev/input/event4", 15), []
    )
    session.frame(observed, 20, 30)
    session.finish("user_stopped")
    if legacy:
        meta = read_json(session_dir / "session.json")
        meta.pop("collection")
        write_json(session_dir / "session.json", meta)
    return session_dir


def test_manual_purpose_is_frozen_in_distinct_roots_before_capture(
    tmp_path, monkeypatch
):
    service = CollectorService(tmp_path / "profile")
    service.set_data_directory(tmp_path / "data")
    service.settings.adb_path = "synthetic-adb.exe"
    service.settings.device_addr = "127.0.0.1:19996"
    service.settings.maa_dir = str(tmp_path / "templates")
    monkeypatch.setattr("bridge.collector.service.check_runtime", lambda path: {})
    monkeypatch.setattr(
        "bridge.collector.service.subprocess.Popen",
        lambda *a, **k: SimpleNamespace(poll=lambda: 0),
    )
    specs = []
    for dataset in (PRESCRIBED, EVERYDAY):
        request = service.start_manual("SYNTHETIC", dataset=dataset)
        spec = read_json(request / "run.json")
        specs.append(spec)
        assert spec["collection"]["dataset"] == dataset
        assert (
            Path(spec["settings"]["data_dir"]) == tmp_path / "data/datasets" / dataset
        )
        assert (
            read_json(Path(spec["settings"]["data_dir"]) / "DATASET.json")["dataset"]
            == dataset
        )
    assert specs[0]["session_dir"] != specs[1]["session_dir"]
    assert Path(service.settings.data_dir) == tmp_path / "data"
    with pytest.raises(ValueError):
        service.start_manual(dataset=UNCLASSIFIED)


def test_manual_recovery_retains_prescribed_purpose(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    service.set_data_directory(tmp_path / "data")
    service.settings.extras.update(
        last_capture_mode="manual", manual_dataset=PRESCRIBED
    )
    calls = []
    monkeypatch.setattr(
        service, "start_manual", lambda label, **kwargs: calls.append(kwargs["dataset"])
    )
    service.recover()
    assert calls == [PRESCRIBED]


def test_automatic_capture_uses_prescribed_root(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    service.set_data_directory(tmp_path / "data")
    queue = tmp_path / "queue.json"
    write_json(queue, {"stage_name": "SYN", "actions": [{"type": "Output"}]})
    service.import_tasks(queue)
    service.settings.accepted_notice = True
    service.settings.adb_path = "synthetic-adb.exe"
    service.settings.maa_dir = str(tmp_path / "templates")
    service.settings.device_addr = "127.0.0.1:19994"
    monkeypatch.setattr("bridge.collector.service.check_runtime", lambda path: {})
    monkeypatch.setattr(
        "bridge.collector.service.subprocess.Popen",
        lambda *a, **k: SimpleNamespace(poll=lambda: 0),
    )
    directory = service.start()
    spec = read_json(directory / "run.json")
    assert spec["collection"]["dataset"] == PRESCRIBED
    assert Path(spec["settings"]["data_dir"]) == tmp_path / "data/datasets/prescribed"
    assert Path(spec["legacy_data_root"]) == tmp_path / "data"


def test_job_package_cannot_claim_to_be_everyday_play():
    entry = {
        "source": {
            "job_id": 1,
            "stage_id_raw": "SYN",
            "unsupported_action_types": ["SYN_UNSUPPORTED"],
            "collection": collection_info(EVERYDAY, "manual_observation"),
        },
        "maa_job": {"stage_name": "SYN", "actions": []},
    }
    summary = ReplayController._run_one_body(SimpleNamespace(), entry)
    assert summary["collection"]["dataset"] == PRESCRIBED
    assert entry["source"]["collection"]["dataset"] == EVERYDAY


def test_manual_demonstration_and_everyday_are_not_classified_by_input_method(tmp_path):
    for dataset in (PRESCRIBED, EVERYDAY):
        session = recorded(tmp_path, dataset, dataset)
        meta = read_json(session / "session.json")
        assert meta["source"] == "player_manual"
        assert meta["collection"]["dataset"] == dataset
        assert meta["collection"]["method"] == "manual_observation"
        assert not meta["policy_imitation_ready"]


def test_conversion_separates_datasets_and_leaves_legacy_manual_unknown(tmp_path):
    root = tmp_path / "data"
    sources = [recorded(root, dataset, dataset) for dataset in (PRESCRIBED, EVERYDAY)]
    sources.append(recorded(root, UNCLASSIFIED, "old", legacy=True))
    before = [(source / "session.json").read_bytes() for source in sources]
    out = tmp_path / "converted"
    report = convert(root, out)
    assert set(report["datasets"]) == {PRESCRIBED, EVERYDAY, UNCLASSIFIED}
    assert not report["samples_merged"]
    assert not (out / "manual_input_samples.jsonl").exists()
    for dataset, parts in report["datasets"].items():
        assert len(parts) == 1
        samples = out / parts[0]["directory"] / "manual_input_samples.jsonl"
        row = json.loads(samples.read_text(encoding="utf-8"))
        assert row["collection"]["dataset"] == dataset
        assert row["tactical_action"] is None
    assert before == [(source / "session.json").read_bytes() for source in sources]
    assert (
        collection_of(read_json(sources[-1] / "session.json"))["dataset"]
        == UNCLASSIFIED
    )


@pytest.mark.parametrize(
    "dataset,other", [(PRESCRIBED, EVERYDAY), (EVERYDAY, PRESCRIBED)]
)
def test_export_selects_one_dataset_from_capture_root(tmp_path, dataset, other):
    root = tmp_path / "data"
    for kind in (dataset, other):
        recorded(root, kind, kind)
    target = tmp_path / "selected.zip"
    export_data(root, target, dataset=dataset, include_images=True)
    with zipfile.ZipFile(target) as bundle:
        manifest = json.loads(bundle.read("MANIFEST.json"))
        assert manifest["collection"]["dataset"] == dataset
        assert set(manifest["file_datasets"].values()) == {dataset}
        assert not any(other in name for name in bundle.namelist())
        assert any(name.endswith(".png") for name in bundle.namelist())
    with pytest.raises(ValueError, match="选择"):
        export_data(root, tmp_path / "mixed.zip")


def test_conflicting_origin_cannot_be_exported_under_another_dataset(tmp_path):
    root = tmp_path / "data"
    source = recorded(root, EVERYDAY, "one")
    meta = read_json(source / "session.json")
    meta["collection"] = collection_info(PRESCRIBED, "manual_observation")
    write_json(source / "session.json", meta)
    target = tmp_path / "bad.zip"
    with pytest.raises(ValueError, match="不一致"):
        export_data(root, target, dataset=EVERYDAY)
    assert not target.exists()


def test_conflicting_directory_is_rejected_during_conversion(tmp_path):
    root = tmp_path / "data"
    source = recorded(root, EVERYDAY, "one")
    meta = read_json(source / "session.json")
    meta["collection"] = collection_info(PRESCRIBED, "manual_observation")
    write_json(source / "session.json", meta)
    report = convert(root, tmp_path / "converted")
    part = report["datasets"][PRESCRIBED][0]["report"]
    assert part["counts"]["accepted_sessions"] == 0
    assert part["rejected"][0]["reason"] == "collection_directory_mismatch"


def test_upgrade_reads_original_ledger_without_repeating_completed_jobs(tmp_path):
    base = tmp_path / "data"
    data = dataset_directory(base, PRESCRIBED)
    write_json(data / "DATASET.json", collection_info(PRESCRIBED, "job_replay"))
    queue = base / "tasks/old.json"
    write_json(
        queue,
        {
            "jobs": [
                {
                    "source": {"job_id": 1, "stage_id_raw": "SYN"},
                    "maa_job": {"stage_name": "SYN", "actions": []},
                }
            ]
        },
    )
    settings = Settings(
        data_dir=str(data),
        queue_file=str(queue),
        account_binding="SYNTHETIC",
        device_addr="127.0.0.1:19995",
    )
    append_json(
        base / "collection_results.jsonl",
        {
            "execution_key": "1",
            "collector_account": account_key(settings),
            "attempt_id": "SYNTHETIC",
            "receipt_complete": True,
            "valid_collected_win": True,
        },
    )
    original = (base / "collection_results.jsonl").read_bytes()
    request = data / "runs/one/run.json"
    write_json(
        request,
        {
            "settings": asdict(settings),
            "run_dir": str(request.parent),
            "run_token": "SYNTHETIC",
            "legacy_data_root": str(base),
        },
    )
    runtime = SimpleNamespace(
        ProcessTree=lambda: SimpleNamespace(close=lambda: None),
        DeviceLease=lambda name: SimpleNamespace(
            acquire=lambda: True, close=lambda: None
        ),
        control=lambda directory: "continue",
    )
    assert run(request, runtime) == 0
    state = read_json(request.parent / "status.json")
    assert state["status"] == "finished" and state["total"] == 0
    assert (base / "collection_results.jsonl").read_bytes() == original
