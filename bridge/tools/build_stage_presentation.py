"""核对真实关卡和游戏区域/活动表，生成仅在运行数据目录使用的显示索引。"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def natural(value):
    """数字按整数比较，避免第二关排在第十关之后。"""
    return tuple(
        (0, int(x)) if x.isdigit() else (1, x.casefold())
        for x in re.split(r"(\d+)", value)
    )


def text(value):
    return str(value or "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-stages", type=Path, required=True)
    parser.add_argument("--game-data", type=Path, required=True)
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.game_data
    dataset = args.dataset_stages
    from bridge.data_paths import data_path

    output = data_path(args.out)
    if output.resolve() in [
        dataset.resolve(),
        *[
            (source / name).resolve()
            for name in ("stage_table.json", "zone_table.json", "activity_table.json")
        ],
    ]:
        raise ValueError("Output must be separate from original source data")
    native = json.loads((source / "stage_table.json").read_text(encoding="utf-8"))[
        "stages"
    ]
    zones = json.loads((source / "zone_table.json").read_text(encoding="utf-8"))[
        "zones"
    ]
    activities = json.loads(
        (source / "activity_table.json").read_text(encoding="utf-8")
    )
    basic = activities["basicInfo"]
    basics_lower = {key.casefold(): value for key, value in basic.items()}
    originals = {}
    for item in basic.values():
        if not item.get("isReplicate") and item.get("startTime", 0) > 0:
            originals.setdefault(text(item["name"]), []).append(item)

    def activity_for(stage, raw):
        prefix = stage["stage_id"].split("_", 1)[0].casefold()
        item = basics_lower.get(prefix)
        if item is None:
            item = basic.get(activities["zoneToActivity"].get(raw["zoneId"]))
        if not item or not item.get("name") or not item.get("startTime", 0) > 0:
            raise ValueError("活动名称或开放时间缺少来源：" + stage["stage_id"])
        if item.get("isReplicate"):
            title = re.sub(r"[·\s]*复刻$", "", text(item["name"]))
            if title in originals:
                item = min(originals[title], key=lambda x: x["startTime"])
        same_name = originals.get(text(item["name"]), [item])
        return min(same_name, key=lambda value: value["startTime"])

    modes = {
        "normal": 0,
        "challenge": 1,
        "story": 0,
        "standard": 1,
        "tough": 2,
        "regular": 0,
        "perilous": 1,
        "extreme": 2,
    }
    from bridge.stage_modes import stage_mode

    records, counts, group_times = [], collections.Counter(), {}
    with dataset.open(encoding="utf-8") as stream:
        for line in stream:
            stage = json.loads(line)
            sid, code, kind = stage["stage_id"], text(stage.get("code")), stage["type"]
            raw = native[sid]
            assert stage.get("code") == raw.get("code"), sid
            assert stage.get("type") == raw.get("stageType"), sid
            assert text(stage.get("name")) == text(raw.get("name")), sid
            zone = zones[raw["zoneId"]]
            name = text(raw.get("name"))
            row = {
                "name": name,
                "display_code": code,
                "group_name": "",
                "category": "other",
            }
            mode = modes[stage_mode(sid, code)]
            if kind in ("MAIN", "SUB"):
                chapter = text(zone.get("zoneNameTitleCurrent"))
                if not chapter.isdigit():
                    raise ValueError("主线章节归属缺少来源：" + sid)
                number = int(chapter)
                family = (
                    1
                    if sid.startswith("sub_")
                    else 2
                    if sid.startswith("hard_")
                    else 3
                    if sid.startswith("tr_")
                    else 0
                )
                ordinal = re.sub(
                    r"^(?:main|tough|easy|hard|sub)_\d+-", "", sid.split("#", 1)[0]
                )
                chapter_zone = zones.get("main_" + str(number), zone)
                row.update(
                    category="main",
                    group_name=" · ".join(
                        filter(
                            None,
                            (
                                text(chapter_zone.get("zoneNameFirst")),
                                text(chapter_zone.get("zoneNameSecond")),
                            ),
                        )
                    ),
                )
                key = (
                    0,
                    number,
                    "",
                    "main_" + str(number),
                    (family, 0),
                    natural(ordinal),
                    mode,
                    sid,
                )
            elif kind == "ACTIVITY":
                item = activity_for(stage, raw)
                group = item["id"]
                row.update(category="activity", group_name=text(item["name"]))
                row["group_key"] = group
                row["opened_at"] = int(item["startTime"])
                group_times[group] = int(item["startTime"])
                key = (
                    1,
                    int(item["startTime"]),
                    text(item["name"]),
                    group,
                    (int(zone["zoneIndex"]), 0),
                    natural(code),
                    mode,
                    sid,
                )
            elif kind == "CAMPAIGN":
                if not name:
                    raise ValueError("剿灭关卡名称缺少来源：" + sid)
                row.update(
                    category="campaign", display_code=name, group_name="剿灭作战"
                )
                key = (2, 0, "", "campaign", (0, 0), natural(sid), mode, sid)
            else:
                category = {
                    "DAILY": "daily",
                    "CLIMB_TOWER": "tower",
                    "GUIDE": "guide",
                }.get(kind, "other")
                rank = {"daily": 3, "tower": 4, "guide": 5, "other": 6}[category]
                row.update(
                    category=category,
                    group_name=text(zone.get("zoneNameSecond"))
                    or text(zone.get("zoneNameFirst")),
                )
                key = (
                    rank,
                    int(zone["zoneIndex"]),
                    row["group_name"],
                    raw["zoneId"],
                    (0, 0),
                    natural(code),
                    mode,
                    sid,
                )
                if code == "???":
                    row["display_code"] = name or "关卡名称待核验"
            counts[row["category"]] += 1
            records.append((key, sid, row))
    records.sort(key=lambda item: item[0])
    result = {}
    for order, (_, sid, row) in enumerate(records):
        result[sid] = {**row, "order": order}
    revisions = args.source_revision
    hashes = {
        filename: hashlib.sha256((source / filename).read_bytes()).hexdigest()
        for filename in ("activity_table.json", "zone_table.json", "stage_table.json")
    }
    document = {
        "schema": "collector_stage_presentation/1",
        "source_revision": revisions,
        "source_sha256": hashes,
        "stages": result,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    groups = sorted(group_times, key=lambda k: (group_times[k], k))
    report = {
        "passed": True,
        "stages_verified": len(result),
        "categories": dict(counts),
        "activity_groups": len(groups),
        "earliest_activity_ids": groups[:8],
        "source_revision": revisions,
        "runtime_file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "originals_modified": False,
    }
    output.with_name(output.name + ".report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
