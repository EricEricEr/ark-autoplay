"""Typed summon identity, evidence and global-target encoding; never squad members."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

KINDS = {'summon', 'summoned_unit', 'automatic_companion'}
ENTITY_DIM = 13
# 目录由本机游戏数据生成（属游戏数据衍生物，不入库），通过 ARK_SUMMON_CATALOG 指定位置。
CATALOG = (
    Path(os.environ['ARK_SUMMON_CATALOG'])
    if os.environ.get('ARK_SUMMON_CATALOG')
    else Path(__file__).resolve().parent.parent / 'summon-catalog.json'
)


@lru_cache(maxsize=1)
def catalog():
    if not CATALOG.is_file():
        raise FileNotFoundError('召唤物身份目录不存在；请设置 ARK_SUMMON_CATALOG 指向本机生成的 summon-catalog.json')
    raw = CATALOG.read_bytes()
    data = json.loads(raw)
    if data.get('schema') != 'summon_identity_catalog/1':
        raise ValueError('Invalid summon identity catalog')
    data['sha256'] = hashlib.sha256(raw).hexdigest()
    return data


def token(entity):
    return 'name:__summon:' + entity['owner_char_id'] + ':' + entity['summon_id']


def reviewed(value):
    return (value.get('status') == 'reviewed' and value.get('method') in
            {'assistant_visual_review', 'human_visual_review'} and bool(value.get('reviewer')))


def identity_names(entry):
    name = entry['name']
    names = {name}
    for left, right in [('“', '”'), ('「', '」'), ('"', '"')]:
        if name.startswith(left) and name.endswith(right):
            names.add(name[1:-1])
    return names


def validate_summons(summons, roster, evidence=None):
    if not isinstance(summons, list):
        raise ValueError('summons must be a separate identity list')
    seen = set()
    for entity in summons:
        key = (entity.get('summon_id'), entity.get('owner_char_id'))
        entry = catalog()['entities'].get(key[0])
        owners = [op for op in roster if op.get('char_id') == key[1]]
        if (not entry or entity.get('name') not in identity_names(entry) or key in seen
                or len(owners) != 1 or key[1] not in {op['char_id'] for op in entry['owners']}
                or (entity.get('owner_name') is not None and entity['owner_name'] != owners[0]['name'])):
            raise ValueError('summon identity/owner is missing, ambiguous or inconsistent with catalog and actual squad')
        seen.add(key)
        if not reviewed(entity.get('review') or {}):
            raise ValueError('summon identity and owner relationship require visual review')
        for field in ['identity_frames', 'owner_relation_frames']:
            frames = entity.get(field)
            if not isinstance(frames, list) or not frames or any(type(f) is not int or f < 0 for f in frames):
                raise ValueError('summon requires identity_frames and owner_relation_frames')
            if evidence:
                for frame in frames:
                    evidence(frame)
    return summons


def action_entity(action, roster, summons):
    validate_summons(summons, roster)
    matches = [s for s in summons if s['summon_id'] == action.get('summon_id')
               and s['owner_char_id'] == action.get('owner_char_id') and s['name'] == action.get('name')]
    if len(matches) != 1:
        raise ValueError('summon action requires exact summon_id, owner_char_id and reviewed name')
    if action.get('target_kind') not in KINDS or action.get('type') not in {'Deploy', 'Skill', 'Retreat'}:
        raise ValueError('Unsupported summon action semantics')
    return matches[0]


def attach_entities(record, sample, vocabulary):
    import numpy as np
    summons = validate_summons(sample.get('summons') or [], sample['roster'])
    if not summons:
        return
    n = len(vocabulary)
    record.update(entity_tokens=list(vocabulary), entity_features=np.zeros((n, ENTITY_DIM), np.float32),
                  entity_feature_mask=np.zeros((n, ENTITY_DIM), bool), entity_owner_slots=np.full(n, -1, np.int64),
                  entity_valid=np.zeros(n, bool), entity_identities=[None] * n,
                  summon_catalog_sha256=catalog()['sha256'])
    for entity in summons:
        name = token(entity)
        if name not in vocabulary:
            continue
        i = vocabulary.index(name)
        entry = catalog()['entities'][entity['summon_id']]
        owner = next(i for i, op in enumerate(sample['roster']) if op['char_id'] == entity['owner_char_id'])
        record['entity_features'][i] = entry['features']
        record['entity_feature_mask'][i] = entry['feature_mask']
        record['entity_owner_slots'][i] = owner
        record['entity_valid'][i] = True
        record['entity_identities'][i] = dict(entity)


def validate_record(record, vocabulary):
    import numpy as np
    decisions = record.get('decision_provenance')
    if decisions is None:
        decisions = [record['sample_provenance']] if record.get('sample_provenance') else []
    if 'entity_tokens' not in record:
        if any(d['action'].get('target_kind') in KINDS for d in decisions):
            raise ValueError('Summon action has no typed training encoding')
        return
    n = len(vocabulary)
    if list(record['entity_tokens']) != list(vocabulary) or len(record['entity_identities']) != n:
        raise ValueError('Summon target vocabulary alignment changed')
    for field, shape, kind in [('entity_features', (n, ENTITY_DIM), 'f'), ('entity_feature_mask', (n, ENTITY_DIM), 'b'),
                               ('entity_owner_slots', (n,), 'i'), ('entity_valid', (n,), 'b')]:
        value = np.asarray(record[field])
        if value.shape != shape or value.dtype.kind != kind:
            raise ValueError('Invalid summon tensor: ' + field)
    if not np.isfinite(record['entity_features']).all() or record['summon_catalog_sha256'] != catalog()['sha256']:
        raise ValueError('Summon numeric features or catalog identity changed')
    roster = (record.get('episode_provenance') or record.get('sample_provenance'))['roster']
    for i, entity in enumerate(record['entity_identities']):
        if entity is None:
            if (record['entity_valid'][i] or record['entity_owner_slots'][i] != -1
                    or record['entity_feature_mask'][i].any() or record['entity_features'][i].any()):
                raise ValueError('Non-summon target contains fabricated entity inputs')
            continue
        validate_summons([entity], roster)
        entry = catalog()['entities'][entity['summon_id']]
        owner = next(i for i, op in enumerate(roster) if op['char_id'] == entity['owner_char_id'])
        if (token(entity) != vocabulary[i] or not record['entity_valid'][i] or record['entity_owner_slots'][i] != owner
                or not np.array_equal(record['entity_feature_mask'][i], entry['feature_mask'])
                or not np.array_equal(record['entity_features'][i], np.asarray(entry['features'], np.float32))):
            raise ValueError('Summon identity, owner pointer or feature masks changed')
    for i, decision in enumerate(decisions):
        action = decision['action']
        if action.get('target_kind') in KINDS:
            entity = action_entity(action, roster, decision.get('summons') or [])
            loc = action.get('location')
            if (not isinstance(loc,list) or len(loc)!=2 or any(type(v) is not int for v in loc)
                    or not 0 <= loc[0] < record['cols'] or not 0 <= loc[1] < record['rows']
                    or int(record['cell'][i]) != loc[1]*record['cols']+loc[0]
                    or np.asarray(record.get('cell_supervision',[])).shape != (len(decisions),)
                    or not record['cell_supervision'][i]):
                raise ValueError('Summon spatial instance target is missing or changed')
            if token(entity) not in vocabulary:
                # 折外未登录实体保留身份和空间标签，目标损失必须显式关闭。
                supervised = record.get('target_supervision')
                if supervised is None or supervised[i] or int(record['target'][i]) != 0:
                    raise ValueError('Unseen summon target must be unknown and masked')
                continue
            expected = vocabulary.index(token(entity)) + 1
            if int(record['target'][i]) != expected or not record['entity_valid'][expected - 1]:
                raise ValueError('Summon action was encoded as operator, unknown or another entity')


def reindex_entities(record, old_vocab, new_vocab):
    import numpy as np
    if 'entity_tokens' not in record:
        return
    old = {k: record[k] for k in ['entity_features', 'entity_feature_mask', 'entity_owner_slots', 'entity_valid', 'entity_identities']}
    n = len(new_vocab)
    record.update(entity_tokens=list(new_vocab), entity_features=np.zeros((n, ENTITY_DIM), np.float32),
                  entity_feature_mask=np.zeros((n, ENTITY_DIM), bool), entity_owner_slots=np.full(n, -1, np.int64),
                  entity_valid=np.zeros(n, bool), entity_identities=[None] * n)
    for i, name in enumerate(old_vocab):
        j = new_vocab.index(name)
        for field in old:
            record[field][j] = old[field][i]
