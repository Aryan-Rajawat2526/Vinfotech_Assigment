"""Compare saved canonical observations and existing manual labels; no inference.

Writes only to a new output directory. Labels are development evidence, not an
independent accuracy benchmark. Never joins different canonical IDs.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import process_time, perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from traffic import Analytics, Observation
from validate_mp4 import queue_eligible


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def csv_rows(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v)if isinstance(v,(dict,list,tuple))else v for k,v in row.items()})


def assigned_replay(report,baseline_source):
    spec=importlib.util.spec_from_file_location('measurement_baseline_traffic',baseline_source)
    baseline=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=baseline
    spec.loader.exec_module(baseline)
    rows=defaultdict(list)
    for track in report['tracks']:
        for ts,box,label in track['observations']:
            rows[ts].append(Observation(track['track_id'],tuple(box),label))
    results,times=[],[]
    for cls in [baseline.Analytics,Analytics]:
        a=cls(report['configuration'],report['video']['width'],report['video']['height'])
        wall,cpu=perf_counter(),process_time()
        for ts in report['observation_frame_times']:
            a.update(ts,rows[ts])
        a.finish()
        times.append(dict(wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu))
        results.append(a.results())
    after=dict(results[1]);measurement=after.pop('queue_wait_measurements')
    if results[0] != after:
        raise AssertionError('Protected analytics changed on identical saved canonical observations; STOP')
    return measurement,dict(protected_analytics_unchanged=True,
        baseline=times[0],with_measurements=times[1],
        scope='Analytics only on rounded saved observations; excludes detection/tracking/encoding. Single-run timing, not a speed benchmark.')


def queue_rows(report,measured,labels):
    def active(rows,arm,ts,field):
        return sum(r.get('arm',r.get('entry_arm'))==arm and any(a<=ts<b for a,b in r[field])for r in rows)
    legacy=[t for t in report['tracks']if queue_eligible(t,report)]
    qualified=[r for r in measured['tracks']if r['eligibility']=='confirmed_through']
    candidates=[r for r in measured['tracks']if r['eligibility']!='excluded']
    rows=[]
    for arm,ranges in labels['ranges'].items():
        for start,end,low,high in ranges:
            for ts in range(start,end+1):
                before=active(legacy,arm,ts,'queue_intervals_seconds')
                after=active(qualified,arm,ts,'queue_intervals_seconds')
                visible=active(candidates,arm,ts,'queue_intervals_seconds')
                rows.append(dict(arm=arm,seconds=ts,manual_minimum=low,manual_maximum=high,
                    legacy_qualified_count=before,new_qualified_count=after,
                    new_visible_candidate_count=visible,
                    before_in_manual_range=low<=before<=high,
                    after_in_manual_range=low<=after<=high,
                    candidate_in_manual_range=low<=visible<=high))
    return sorted(rows,key=lambda r:(r['seconds'],r['arm']))


def waiting_rows(report,measured,labels):
    old={t['track_id']:t for t in report['tracks']}
    new={t['track_id']:t for t in measured['tracks']}
    rows=[]
    for label in labels['rows']:
        ids=label.get('system_ids',[])
        candidates=[new[k]for k in ids if k in new]
        # Select an already labelled ID with its own start; never join fragments.
        selected=next((r for r in candidates if r['wait']['first_stop_seconds']is not None),
                      candidates[0]if candidates else None)
        wait=selected['wait']if selected else {}
        start,end=label.get('first_stop_window'),label.get('crossing_window')
        actual=[end[0]-start[1],end[1]-start[0]]if start and end else None
        history_invalid=label.get('prediction_status')=='invalid_identity_history' or label['ref']=='M037'
        value=wait.get('wait_seconds')
        rows.append(dict(physical_ref=label['ref'],arm=label['arm'],system_ids=ids,
            manual_status=label['status'],manual_start_window=start,manual_crossing_window=end,
            manual_wait_range=actual,selected_id=selected['track_id']if selected else None,
            previous_values={k:old[k]['wait_seconds']for k in ids if k in old},
            new_start=wait.get('first_stop_seconds'),new_crossing=wait.get('stop_line_crossing_seconds'),
            new_wait=value,new_estimate=wait.get('estimated_wait_seconds'),
            new_wait_range=wait.get('wait_interval_seconds'),
            measurement_status=wait.get('status','not_observed'),
            eligibility=selected['eligibility']if selected else 'unresolved',
            exclusion_reasons=wait.get('exclusion_reasons',[]),
            manually_invalid_history=history_invalid,
            numeric_in_manual_range=(actual[0]<=value<=actual[1]if actual and value is not None and not history_invalid else None)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--baseline-source',type=Path,required=True)
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    report=read(args.report)
    measured,comparison=assigned_replay(report,args.baseline_source)
    write(args.output/'measurements.json',measured)
    write(args.output/'protected_comparison.json',comparison)
    summary=dict(comparison,source=str(args.report.resolve()),
        source_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
        scope='Saved canonical observations rounded to milliseconds; development labels, no new detector/native-ID accuracy claim.',
        arms=measured['arms'])
    if args.labels:
        queues=queue_rows(report,measured,read(args.labels/'manual_queue_annotations.json'))
        waits=waiting_rows(report,measured,read(args.labels/'manual_waiting_annotations.json'))
        csv_rows(args.output/'queue_comparison.csv',queues)
        csv_rows(args.output/'waiting_comparison.csv',waits)
        write(args.output/'queue_comparison.json',queues)
        write(args.output/'waiting_comparison.json',waits)
        exact=[q for q in queues if q['manual_minimum']==q['manual_maximum']]
        summary['queue_exact_samples']=len(exact)
        summary['legacy_qualified_exact_matches']=sum(q['before_in_manual_range']for q in exact)
        summary['new_qualified_exact_matches']=sum(q['after_in_manual_range']for q in exact)
        summary['new_visible_candidate_exact_matches']=sum(q['candidate_in_manual_range']for q in exact)
        summary['wait_status_counts']=dict(Counter(w['measurement_status']for w in waits))
        summary['manual_scope_warning']='Visible manual queues include unresolved traversals. Qualified counts exclude these; candidate counts are diagnostics, not submitted traffic statistics.'
    write(args.output/'comparison.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
