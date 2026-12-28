"""Summarize named HLO events in a saved latitude CPU trace."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def main():
    """Group event counts and durations without treating them as exclusive time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    traces = list((Path(args.profile_dir) / "trace").glob("plugins/profile/*/*.trace.json.gz"))
    if len(traces) != 1:
        parser.error("profile directory must contain one compressed JSON trace")
    with gzip.open(traces[0], "rt") as stream:
        events = json.load(stream)["traceEvents"]
    names = ("control_synthesis", "control_transpose", "candidate_synthesis", "candidate_transpose")
    ranges = {event["name"]: (event["ts"], event["ts"] + event["dur"], event["dur"])
              for event in events if event.get("name") in names and event.get("ph") == "X"}
    if set(ranges) != set(names):
        raise ValueError("trace is missing a named stage annotation")
    durations = {name: Counter() for name in names}
    counts = {name: Counter() for name in names}
    host_durations = {name: Counter() for name in names}
    host_counts = {name: Counter() for name in names}
    for event in events:
        if event.get("ph") != "X":
            continue
        event_name, timestamp = event.get("name", ""), event.get("ts", 0)
        for name, (start, stop, _) in ranges.items():
            if not start <= timestamp < stop:
                continue
            if "hlo_op" in event.get("args", {}):
                durations[name][event_name] += event.get("dur", 0)
                counts[name][event_name] += 1
            elif event_name.startswith("ThunkExecutor::Execute") or event_name.startswith("PjitFunction"):
                host_durations[name][event_name] += event.get("dur", 0)
                host_counts[name][event_name] += 1
    data = {"note": "Durations are aggregated trace events in microseconds. They can overlap or nest and are not exclusive wall-time shares.",
            "workloads": {name: {"annotation_microseconds": ranges[name][2],
                                 "hlo_events": [{"name": key, "count": counts[name][key], "microseconds": value}
                                                for key, value in durations[name].most_common()],
                                 "host_events": [{"name": key, "count": host_counts[name][key], "microseconds": value}
                                                 for key, value in host_durations[name].most_common()]}
                          for name in names}}
    Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
