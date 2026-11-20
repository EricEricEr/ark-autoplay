"""Read existing, same-frame reviewed unit evidence; never infer from action answers."""
from __future__ import annotations
import numpy as np


def reviewed(value):
    return (isinstance(value,dict) and value.get('status')=='reviewed'
            and bool(value.get('reviewer'))
            and value.get('method') in ('human_visual_review','assistant_visual_review'))


def same_frame(source, frame, observation):
    if not isinstance(source,dict) or not isinstance(frame,dict):
        return False
    if source.get('frame_id')!=frame.get('frame_id') or source.get('t_ms')!=frame.get('t_ms'):
        return False
    if not frame.get('sha256') or source.get('frame_sha256')!=frame['sha256']:
        return False
    video=observation.get('video_sha256')
    return bool(video) and source.get('source_sha256')==video


def allowed(entry, key, concept):
    for name in ('field_observed_mask','observed_fields','numeric_value_masks'):
        mask=entry.get(name)
        if isinstance(mask,dict) and (mask.get(key) is False or mask.get(concept) is False):
            return False
    return True


def extract_reviewed_units(observation,frame):
    """Whitelisted skill-indicator and map-footprint schemas only, with review gates."""
    details=observation.get('frame_annotation',{}).get('details',{})
    result=[]
    for entry in details.get('reviewed_operator_skill_indicators',[]) or []:
        if (not isinstance(entry,dict) or not entry.get('name')
                or not reviewed(entry.get('review'))
                or not same_frame(entry.get('source_frame'),frame,observation)):
            continue
        fields={}
        if isinstance(entry.get('operator_present'),bool) and allowed(entry,'operator_present','on_field'):
            fields['on_field']=entry['operator_present']
        if (entry.get('exact_skill_status_observed') is not False
                and entry.get('full_indicator_occluded') is not True
                and entry.get('operator_present') is not False):
            for concept,aliases in [('skill_ready',('skill_ready','skill_available','ready_indicator_visible')),
                                    ('skill_active',('skill_active',))]:
                values=[entry[k] for k in aliases if isinstance(entry.get(k),bool)
                        and allowed(entry,k,concept)]
                if values and all(v==values[0] for v in values):
                    fields[concept]=values[0]
        if fields:
            result.append({'name':entry['name'],'fields':fields,'source':'reviewed_operator_skill_indicators',
                           'source_frame':frame['frame_id'],'review':entry['review']})
    map_review=details.get('map_field_review') or {}
    annotation=observation.get('frame_annotation') or {}
    same_annotation=(annotation.get('frame_id')==frame.get('frame_id')
                     and annotation.get('t_ms')==frame.get('t_ms')
                     and annotation.get('frame_sha256')==frame.get('sha256') and bool(frame.get('sha256')))
    if same_annotation and reviewed(map_review.get('review')):
        for entry in details.get('visible_deployed_footprints',[]) or []:
            if not isinstance(entry,dict) or not entry.get('name'):
                continue
            fields={'on_field':True}
            location=entry.get('location')
            if (isinstance(location,list) and len(location)==2
                    and all(isinstance(v,int) and not isinstance(v,bool) for v in location)
                    and allowed(entry,'location','location')):
                fields.update(row=location[1],col=location[0])
            if entry.get('direction') in ('Up','Down','Left','Right') and allowed(entry,'direction','direction'):
                fields['direction']=entry['direction']
            result.append({'name':entry['name'],'fields':fields,'source':'visible_deployed_footprints',
                           'source_frame':frame['frame_id'],'review':map_review['review']})
    return result


def apply_reviewed_units(raw,names,rows,cols,values,known,occupied,occupied_known):
    """Merge field evidence conservatively; disagreement becomes unknown, never last-wins."""
    lookup={name:i for i,name in enumerate(names)}
    proposals={}
    locations={}
    for entry in raw.get('_reviewed_unit_evidence',[]):
        fields=entry['fields']
        row,col=fields.get('row'),fields.get('col')
        position=(row,col) if (isinstance(row,int) and isinstance(col,int)
                               and 0<=row<rows and 0<=col<cols) else None
        slot=lookup.get(entry['name'])
        if position is not None and fields.get('on_field') is True:
            locations.setdefault(entry['name'],set()).add(position)
        if slot is None:
            continue
        encoded={}
        for key,column in [('on_field',0),('skill_ready',11),('skill_active',16)]:
            if isinstance(fields.get(key),bool):
                encoded[column]=float(fields[key])
        if position is not None:
            encoded.update({5:row/max(1,rows-1),6:col/max(1,cols-1)})
        if fields.get('direction') in ('Up','Down','Left','Right'):
            encoded.update({7+i:float(fields['direction']==d)
                            for i,d in enumerate(('Up','Down','Left','Right'))})
        for column,value in encoded.items():
            proposals.setdefault((slot,column),[]).append(value)
    conflicted=set()
    for (slot,column),candidates in proposals.items():
        if known[slot,column]:
            candidates=[float(values[slot,column]),*candidates]
        if not all(np.isclose(v,candidates[0],rtol=1e-5,atol=1e-7) for v in candidates):
            known[slot,column]=False
            values[slot,column]=0
            conflicted.add((slot,column))
        else:
            known[slot,column]=True
            values[slot,column]=candidates[0]
    for name,positions in locations.items():
        slot=lookup.get(name)
        conflicting=(len(positions)!=1 or (slot is not None and
                     any((slot,column) in conflicted for column in (0,5,6))))
        if conflicting and slot is not None:
            # Previously encoded coordinates can no longer prove occupancy either.
            for entry in raw.get('deployed',[]) or []:
                if entry.get('name')==name:
                    r,c=entry.get('row'),entry.get('col')
                    if isinstance(entry.get('location'),list) and len(entry['location'])==2:
                        c,r=entry['location']
                    if isinstance(r,int) and isinstance(c,int) and 0<=r<rows and 0<=c<cols:
                        occupied_known[r*cols+c]=False
        for r,c in positions:
            index=r*cols+c
            if conflicting or (occupied_known[index] and occupied[index]==0):
                occupied_known[index]=False
            else:
                occupied[index]=1
                occupied_known[index]=True
    # An explicit presence conflict invalidates the former unit's occupied cell.
    for slot,column in conflicted:
        if column==0:
            for entry in raw.get('deployed',[]) or []:
                if entry.get('name')==names[slot]:
                    r,c=entry.get('row'),entry.get('col')
                    if isinstance(entry.get('location'),list) and len(entry['location'])==2:
                        c,r=entry['location']
                    if isinstance(r,int) and isinstance(c,int) and 0<=r<rows and 0<=c<cols:
                        occupied_known[r*cols+c]=False
    return values,known,occupied,occupied_known
