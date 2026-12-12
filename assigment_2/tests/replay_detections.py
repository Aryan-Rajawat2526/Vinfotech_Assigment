"""Replay saved raw YOLO proposals through production tracking/analytics.

For controlled video regressions, not detector accuracy or inference benchmarks.
The reference report supplies the original detector/scene configuration.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from analyze_traffic import suppress_duplicate_boxes
from traffic import Analytics
from tracking import VehicleTracker
from video import Video, VideoEncoder, annotate, frame_events
from ultralytics.engine.results import Boxes


def replay(video, cache_path, reference, output):
    original = json.loads(reference.read_text())
    config = original['configuration']
    if video.resolve() != Path(original['video']['path']).resolve():
        raise ValueError('Replay must use the exact reference video')
    cache = np.load(cache_path)
    expected_times = [round(float(t),3) for t in cache['times']]
    times = {round(float(t), 3): i for i, t in enumerate(cache['times'])}
    if len(times) != len(cache['times']):
        raise ValueError('Duplicate cached timestamps')
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(config['torch_threads'])
    source = Video(video)
    analytics = Analytics(config, source.width, source.height)
    tracker = VehicleTracker(config['tracker'], config['analysis_fps'],
                             config['max_track_gap_seconds'], analytics)
    names = {1:'bicycle', 2:'car', 3:'motorcycle', 5:'bus', 7:'truck'}
    observed, native, last, observed_at = [], [], [], None
    tracking_seconds = analytics_seconds = 0.
    writer = None
    output_frames = 0
    started = perf_counter()
    try:
        for stamp, frame, analyse, fresh, render in frame_events(
                source.decoded_frames(), config['analysis_fps'], config['output_fps']):
            index = times.get(round(stamp, 3)) if analyse else None
            fresh = index is not None
            if fresh:
                rows = suppress_duplicate_boxes(cache['boxes'][cache['offsets'][index]:
                                                              cache['offsets'][index+1]])
                selected = [analytics.on_road(((b[0]+b[2])/2,b[3])) for b in rows]
                boxes = Boxes(rows[np.asarray(selected,bool)],frame.shape[:2]).numpy()
                tick = perf_counter()
                last = tracker.update(boxes,frame,stamp,names)
                tracking_seconds += perf_counter()-tick
                tick = perf_counter()
                analytics.update(stamp,last)
                analytics_seconds += perf_counter()-tick
                observed.append(round(stamp,3)); observed_at = stamp
                if 9 <= stamp <= 80:
                    native.append({'seconds':round(stamp,3), 'native':[
                        {'native_id':int(t.result[4]),
                         'canonical_id':tracker._root(tracker.aliases[int(t.result[4])])
                         if int(t.result[4]) in tracker.aliases else None,
                         'box':list(map(float,boxes.xyxy[int(t.result[7])]))}
                        for t in tracker.tracker.tracked_stracks if t.is_activated]})
            elif analyse:
                analytics.update(stamp,[])
            if render:
                image = annotate(frame,stamp,last,analytics,fresh,
                                 width=config['output_width'],observed_at=observed_at)
                if writer is None:
                    sink = cv2.VideoWriter(str(output/'annotated.mp4'),
                        cv2.VideoWriter_fourcc(*'mp4v'),config['output_fps'],
                        (image.shape[1],image.shape[0]))
                    if not sink.isOpened():
                        raise OSError('Could not open replay video writer')
                    writer = VideoEncoder(sink)
                writer.write(image); output_frames += 1
            if render and round(stamp*config['output_fps']) % round(20*config['output_fps']) == 0:
                print(f'{stamp:.1f}s; completed={sum(analytics.entry_counts.values())}',flush=True)
        analytics.finish()
    finally:
        source.close()
        cache.close()
        if writer:
            writer.release()
    if observed != expected_times:
        raise ValueError('Not all cached timestamps were replayed')
    report = analytics.results()
    report.update(video=source.metadata(),configuration=config,
        observation_frame_times=observed,analysis_fps=config['analysis_fps'],
        output_fps=config['output_fps'],output_frames=output_frames,
        tracking_seconds=round(tracking_seconds,3),analytics_seconds=round(analytics_seconds,3),
        replay_wall_seconds=round(perf_counter()-started,3),
        cached_detection_frames=len(observed),detector_inferences=0,
        recovered_id_fragments=tracker.recovered_fragments,grouped_vehicle_parts=tracker.grouped_parts,
        validation_scope='Same-video cached raw YOLO proposals; no model inference or accuracy benchmark.')
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'native_associations.json').write_text(json.dumps(native)+'\n')
    print(json.dumps({k:report[k] for k in ('entry_counts','arms','counted_vehicles',
                                          'tracking_seconds','analytics_seconds','replay_wall_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('video','cache','reference','output'):
        parser.add_argument('--'+option,type=Path,required=True)
    args = parser.parse_args()
    replay(args.video,args.cache,args.reference,args.output)
