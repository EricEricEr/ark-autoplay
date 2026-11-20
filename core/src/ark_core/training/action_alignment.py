"""Match an announced action to its execution-point state without index guessing."""
from __future__ import annotations

from collections import Counter
import json
import math

EVENT_TYPE = {'Deploy':'Deploy', 'Skill':'UseSkill', 'Retreat':'Retreat',
              'SpeedUp':'SwitchSpeed', 'BulletTime':'BulletTime',
              'SkillUsage':'SkillUsage', 'SkillDaemon':'SkillDaemon',
              'Output':'Output', 'MoveCamera':'MoveCamera', 'DrawCard':'DrawCard',
              'Click':'Click', 'Swipe':'Swipe', 'SetUnitLocation':'SetUnitLocation',
              'CheckIfStartOver':'CheckIfStartOver', 'ResetStopwatch':'ResetStopwatch'}
SCALARS = ('in_battle','in_speedup','costs','kills','total_kills','camera_count',
           'stage_name','camera_shift')
HAND = ('index','name','role','role_id','cost','available','cooling','rect','is_usual_location')
DEPLOYED = ('name','role','role_id','row','col')


def number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def payload(raw):
    """Use the actual collector's retained fields, excluding independently logged clocks."""
    result = {key:raw[key] for key in SCALARS if key in raw}
    for key, fields in [('hand',HAND),('deployed',DEPLOYED)]:
        if isinstance(raw.get(key),list):
            result[key] = [{k:entry[k] for k in fields if k in entry}
                           for entry in raw[key] if isinstance(entry,dict)]
    return json.dumps(result,sort_keys=True,separators=(',',':'),ensure_ascii=False)


def align_recorded_actions(job, states, events, policy_types):
    """Require an exact job prefix, matching state payload, clock order and battle flag.

    MAA announces CopilotAction *before* waiting for the action's conditions.
    The patched BattleState follows that announcement and precedes dispatch.
    Use the state within that callback's segment, never the preceding action's.
    CopilotAction alone does not document successful completion. Unmatched plans,
    missing callbacks, nonbattle states and ambiguous state copies are quarantined.
    Configuration actions remain in the callback stream until after alignment.
    """
    actions = job.get('actions') or []
    events = events or []
    state_payloads = [payload(state) for state in states]
    mapped_states = {}
    state_event_issues = []
    used = set()
    for event_index,event in enumerate(events):
        outer = event.get('details') or {}
        if outer.get('what') != 'BattleState':
            continue
        value = outer.get('details') or {}
        start = event.get('t_ms')
        end = events[event_index+1].get('t_ms') if event_index+1<len(events) else None
        candidates = [i for i,state in enumerate(states)
                      if i not in used and state_payloads[i]==payload(value)
                      and number(start) and number(state.get('t_ms'))
                      and state['t_ms']>=start
                      and (not number(end) or state['t_ms']<=end)]
        if len(candidates)==1:
            index = candidates[0]
            mapped_states[event_index]=index
            used.add(index)
        else:
            state_event_issues.append({'event_index':event_index,'matches':candidates,
                                       'reason':'missing_or_ambiguous_saved_state'})
    action_callbacks = []
    for index,event in enumerate(events):
        details = event.get('details') or {}
        if details.get('what')=='CopilotAction':
            action_callbacks.append(index)
    accepted, excluded, nonpolicy = [], [], []
    prefix_valid = True
    for action_index,action in enumerate(actions):
        is_policy = action.get('type') in policy_types
        item = {'job_action_index':action_index,'job_type':action.get('type'),
                'job_target':action.get('name')}
        if action_index>=len(action_callbacks):
            item['reason']='no_recorded_action_callback'
        else:
            event_index = action_callbacks[action_index]
            next_index = action_callbacks[action_index+1] if action_index+1<len(action_callbacks) else len(events)
            following = [i for i in range(event_index+1,next_index)
                         if (events[i].get('details') or {}).get('what')=='BattleState']
            event = events[event_index]
            detail = (event.get('details') or {}).get('details') or {}
            item.update(event_index=event_index,event_t_ms=event.get('t_ms'),
                        event_action=detail.get('action'),event_target=detail.get('target'))
            expected = EVENT_TYPE.get(action.get('type'))
            target_ok = (not action.get('name') or action['name']==detail.get('target'))
            if not prefix_valid or expected is None or expected!=detail.get('action') or not target_ok:
                prefix_valid=False
                item['reason']='job_callback_prefix_mismatch'
            elif len(following)!=1:
                item['reason']='missing_or_multiple_pre_action_state_callbacks'
            elif following[0] not in mapped_states:
                item['reason']='saved_state_callback_not_unique'
            else:
                state_index=mapped_states[following[0]]
                state=states[state_index]
                item.update(state_index=state_index,state_t_ms=state.get('t_ms'),
                            state_event_index=following[0],in_battle=state.get('in_battle'),
                            next_action_event_t_ms=(events[next_index].get('t_ms') if next_index<len(events) else None))
                if (not number(event.get('t_ms')) or state['t_ms']<event['t_ms']
                        or (next_index<len(events) and state['t_ms']>events[next_index].get('t_ms',-1))):
                    item['reason']='state_outside_own_announced_action_segment'
                elif state.get('in_battle') is not True:
                    item['reason']='nonbattle_or_unknown_battle_state'
                else:
                    item['reason']='announced_action_with_matching_execution_point_state'
                    if is_policy:
                        accepted.append(item)
                        continue
        (excluded if is_policy else nonpolicy).append(item)
    policy_positions=[i for i,a in enumerate(actions) if a.get('type') in policy_types]
    ordinal={index:i for i,index in enumerate(policy_positions)}
    previous=None
    for item in accepted:
        position=ordinal[item['job_action_index']]
        item['history_reset']=(previous is None or position!=previous+1)
        previous=position
    if len({i['state_index'] for i in accepted})!=len(accepted):
        raise ValueError('A pre-action state was reused')
    return {'version':'recorded_state_action_alignment/1','accepted':accepted,
            'excluded_policy':excluded,'nonpolicy_job_actions':nonpolicy,
            'state_event_issues':state_event_issues,
            'unconsumed_state_indices':[i for i in range(len(states))
                if i not in {x['state_index'] for x in accepted}],
            'extra_action_callbacks':len(action_callbacks)-min(len(actions),len(action_callbacks)),
            'excluded_reasons':dict(Counter(x['reason'] for x in excluded)),
            'dispatch_callback_is_not_success_confirmation':True}
