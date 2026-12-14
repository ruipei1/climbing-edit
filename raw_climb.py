"""Local raw climbing footage analysis, edit decisions and subject-centered framing."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

from apply_review import binary, grade_filter, h264_options, mix_music, probe


def quantile(values, q, default=0.0):
    if not values:
        return default
    a = sorted(values)
    p = (len(a) - 1) * q
    return a[int(p)] + (a[math.ceil(p)] - a[int(p)]) * (p % 1)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def distance(a, b, aspect=1.0):
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


def shirt_difference(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / 3) if a and b else 0.15


def describe(p, aspect, offset):
    j = p["joints"]
    x, y = j["root"]
    points = list(j.values())
    xs, ys = zip(*points)
    # Root-to-neck is more stable across a reach than the full bounding box.
    torso = distance((x, y), j.get("neck", (x, y)), aspect)
    size = clamp(max(torso * 3.4, (max(ys) - min(ys)) * 0.9, 0.03), 0.03, 1.7)
    # Allow for a missing wrist, head or foot at a low-confidence sample.
    box = [
        min(min(xs), x - 0.13 * size / aspect),
        min(min(ys) - 0.07 * size, y - 0.50 * size),
        max(max(xs), x + 0.13 * size / aspect),
        max(max(ys) + 0.035 * size, y + 0.45 * size),
    ]
    return {
        **p,
        "xy": (x, y),
        "world": (x - offset[0], y - offset[1]),
        "size": size,
        "box": box,
        "foot": max(ys),
        "offset": tuple(offset),
    }


def link_classic(primary, tracks, subject, scenes, aspect):
    """Match fragments by their median appearance, allowing a large rope catch."""
    count = len(subject)
    # Reacquire the selected climber after occlusion, without following a simultaneous belayer.
    for tr in sorted((tr for tr in tracks if tr is not primary), key=lambda q: -q["rank"]):
        obs = tr["obs"]
        if sum(subject[i] is not None for i in obs) > 0.12 * len(obs):
            continue
        color = shirt_difference(primary["color"], tr["color"])
        if color > 0.19 or min(tr["rank"], len(obs)) < 2:
            continue
        same_scene = any(subject[i] is not None and scenes[i] == tr["scene"] for i in range(count))
        if same_scene:
            lo, hi = min(obs), max(obs)
            ends = [
                (abs(j - i), distance(subject[j]["xy"], obs[i]["xy"], aspect), obs[i]["size"])
                for i in (lo, hi)
                for j in range(max(0, i - 45), min(count, i + 46))
                if subject[j] is not None and scenes[j] == tr["scene"]
            ]
            if ends:
                gap, dist, size = min(ends)
                limit = max(0.10, size * (1.1 + 0.12 * gap))
                if color < 0.14 and len(obs) >= 8 and gap <= 4:
                    limit = max(limit, 0.48)  # A rope catch can move several body lengths in one sample.
                if dist > limit:
                    continue
            elif color > 0.12:
                continue
        for i, p in obs.items():
            if subject[i] is None:
                subject[i] = p


def link_updated(primary, tracks, subject, scenes, aspect):
    """Extend only from compatible endpoints, with stricter long-gap checks."""
    # Extend from a connected endpoint first. Reconsider later fragments after
    # each link (e.g. upper wall -> partial occlusion -> return from above).
    pending = [tr for tr in tracks if tr is not primary]
    while pending:
        choices = []
        for tr in pending:
            obs = tr["obs"]
            if sum(subject[i] is not None for i in obs) > 0.12 * len(obs):
                continue
            known = [j for j, p in enumerate(subject) if p and scenes[j] == tr["scene"]]
            if not known:
                # A new camera angle requires appearance and actual climbing evidence.
                if (shirt_difference(primary["color"], tr["color"]) < 0.13 and
                        tr["rank"] >= 4 and any(high_hand(p) for p in obs.values())):
                    choices.append((5, tr))
                continue
            for i in (min(obs), max(obs)):
                j = min(known, key=lambda k: abs(k-i))
                gap, p, q = abs(i-j), obs[i], subject[j]
                scale = min(p["size"], q["size"])
                if max(p["size"], q["size"]) > 1.95 * scale:
                    continue
                space = distance(p["world"], q["world"], aspect) / scale
                # Use clothes near the join. Across a long shot the lighting,
                # body angle and visible part of the shirt can change markedly.
                colors = [o["shirt"] for t, o in obs.items() if abs(t-i) <= 7 and o["shirt"]]
                color = shirt_difference(primary["color"], list(map(statistics.median, zip(*colors))))
                if gap > 18:
                    # After a long absence only accept a close upper-wall return.
                    # A similar shirt alone is never a link to a person on the ground.
                    if max(p["xy"][1], q["xy"][1]) > 0.62 or space > 1.55 or color > 0.14:
                        continue
                elif space > min(2.35, 1.25 + 0.16 * gap) or color > 0.22:
                    continue
                choices.append((space + 2 * color + 0.02 * gap, tr))
        if not choices:
            break
        link = min(choices, key=lambda pair: pair[0])[1]
        pending.remove(link)
        for i, p in link["obs"].items():
            if subject[i] is None:
                subject[i] = p


def track_people(frames, duration, aspect, anchor, *, editing="classic"):
    """Associate poses within shots, then prefer the identity that actually climbs."""
    count = max(1, math.ceil(duration))
    scene = -1
    shift = [0, 0]
    tracks = []
    scenes = [None] * count
    population = [[] for _ in range(count)]
    for f in frames:
        i = clamp(round(f["t"]), 0, count - 1)
        if scene < 0 or f["cut"]:
            scene += 1
            shift = [0, 0]
        else:
            shift = [a + b for a, b in zip(shift, f["shift"])]
        scenes[i] = scene
        people = [describe(p, aspect, shift) for p in f["people"]]
        population[i] = people
        pairs = []
        for k, tr in enumerate(tracks):
            dt = i - tr["last"]
            if tr["scene"] != scene or not 0 < dt <= 18:
                continue
            prev = tr["obs"][tr["last"]]
            for n, p in enumerate(people):
                size = (prev["size"] + p["size"]) / 2
                jump = distance(prev["world"], p["world"], aspect) / size
                color = shirt_difference(prev["shirt"], p["shirt"])
                scale = abs(math.log(p["size"] / prev["size"]))
                if editing == "classic":
                    if jump > min(3.3, 1.35 + 0.23 * dt) or (color > 0.40 and jump > 0.50):
                        continue
                elif (scale > math.log(1.95) or jump > min(2.3, 1.25 + 0.19 * dt)
                      or (color > 0.35 and jump > 0.50)):
                    continue
                cost = jump + 1.75 * color + 0.30 * scale + 0.055 * min(12, dt - 1)
                pairs.append((cost, k, n))
        used_tracks, used_people = set(), set()
        for _, k, n in sorted(pairs):
            if k in used_tracks or n in used_people:
                continue
            tracks[k]["obs"][i] = people[n]
            tracks[k]["last"] = i
            used_tracks.add(k)
            used_people.add(n)
        for n, p in enumerate(people):
            if n not in used_people:
                tracks.append({"scene": scene, "obs": {i: p}, "last": i})
    for i in range(count):
        if scenes[i] is None:
            scenes[i] = scenes[i - 1] if i else 0
    tracks = [tr for tr in tracks if len(tr["obs"]) >= min(3, count)]
    if not tracks:
        raise ValueError(
            "No sustained person track found. Check that a climber is visible in the raw footage."
        )
    for tr in tracks:
        obs = list(tr["obs"].values())
        colors = [p["shirt"] for p in obs if p["shirt"]]
        tr["color"] = list(map(statistics.median, zip(*colors))) if colors else []
        sizes = [p["size"] for p in obs]
        raised = sum(high_hand(p) for p in obs) / len(obs)
        heights = [p["world"][1] for p in obs]
        travel = (quantile(heights, 0.94) - quantile(heights, 0.06)) / statistics.median(sizes)
        tr["rank"] = math.log1p(len(obs)) * (0.25 + 1.8 * raised + min(3.5, travel))
    if anchor:
        t, x, y = anchor
        candidates = [
            (distance((x, y), p["xy"], aspect) / p["size"], tr)
            for tr in tracks
            for k, p in tr["obs"].items()
            if abs(k - t) <= 1.5
        ]
        if not candidates or min(a for a, _ in candidates) > 1.3:
            raise ValueError(
                "No person found near --subject. Choose the center of the torso in a clearly visible frame."
            )
        primary = min(candidates, key=lambda q: q[0])[1]
    else:
        primary = max(tracks, key=lambda tr: tr["rank"])
    subject = [None] * count
    for t, p in primary["obs"].items():
        subject[t] = p
    link = link_classic if editing == "classic" else link_updated
    link(primary, tracks, subject, scenes, aspect)
    for i in range(1, count - 1):
        l, p, r = subject[i - 1 : i + 2]
        if not (l and p and r) or scenes[i - 1] != scenes[i + 1]:
            continue
        if (
            distance(l["xy"], r["xy"], aspect) < 0.35 * l["size"]
            and distance(l["xy"], p["xy"], aspect) > 1.1 * l["size"]
        ):
            subject[i] = None
    return (
        subject,
        scenes,
        population,
        {
            "mode": "user anchor" if anchor else "automatic",
            "anchor": anchor,
            "tracked_seconds": sum(x is not None for x in subject),
            "sample_seconds": count,
            "tracklets": len(tracks),
        },
    )


def high_hand(p):
    j = p["joints"]
    neck = j.get("neck")
    return bool(neck and any(j[h][1] < neck[1] + 0.045 * p["size"] for h in ("lw", "rw") if h in j))


def spans(flags, gap=0):
    ranges = []
    for i, on in enumerate(flags):
        if not on:
            continue
        if ranges and i - ranges[-1][1] <= gap:
            ranges[-1][1] = i + 1
        else:
            ranges.append([i, i + 1])
    return ranges


def median_position(observations, key):
    return tuple(map(statistics.median, zip(*(q[key] for q in observations))))


def pose_window(track, scenes, scene, start, end):
    return [
        track[k]
        for k in range(max(0, start), min(len(track), end))
        if track[k] is not None and scenes[k] == scene
    ]


def limb_motion(left, right, keys, size, aspect):
    def relative_poses(observations, key):
        return [
            (p["joints"][key][0] - p["xy"][0], p["joints"][key][1] - p["xy"][1])
            for p in observations
            if key in p["joints"]
        ]

    delta = []
    for key in keys:
        old, new = relative_poses(left, key), relative_poses(right, key)
        if old and new and len(old) >= min(2, len(left)) and len(new) >= min(2, len(right)):
            old = tuple(map(statistics.median, zip(*old)))
            new = tuple(map(statistics.median, zip(*new)))
            delta.append(distance(old, new, aspect) / size)
    return max(delta, default=0)


def point_extent(points, aspect, size):
    if len(points) < 3:
        return 0.0
    xs, ys = zip(*points)
    return (
        math.hypot(
            (quantile(xs, 0.85) - quantile(xs, 0.15)) * aspect, quantile(ys, 0.85) - quantile(ys, 0.15)
        )
        / size
    )


def evidence(track, scenes, population, aspect, *, editing="classic"):
    n = len(track)
    floor = {}
    for scene in set(scenes):
        feet = [
            p["foot"]
            for i, people in enumerate(population)
            if scenes[i] == scene
            for p in people
            if "la" in p["joints"] or "ra" in p["joints"]
        ]
        floor[scene] = quantile(feet, 0.965, 1)
    action = [False] * n
    ground = [False] * n
    for i, p in enumerate(track):
        if not p:
            continue
        scene = scenes[i]
        size = p["size"]
        near_floor = p["foot"] >= floor[scene] - 0.32 * size and p["foot"] > 0.72
        ground[i] = near_floor and (not high_hand(p) or p["xy"][1] > 0.86)
        left = pose_window(track, scenes, scene, i - 3, i)
        right = pose_window(track, scenes, scene, i + 1, i + 4)
        if not left or not right:
            continue
        a, b = median_position(left, "world"), median_position(right, "world")
        rise = (a[1] - b[1]) / size
        slide = abs(a[0] - b[0]) * aspect / size
        feet = limb_motion(left, right, ("la", "ra", "lk", "rk"), size, aspect)
        hands = limb_motion(left, right, ("lw", "rw"), size, aspect)
        neighbors = left + [p] + right
        support = sum(high_hand(q) for q in neighbors) / len(neighbors)
        if rise > 0.13 and support > 0.25:
            ground[i] = False
        around = pose_window(track, scenes, scene, i - 5, i + 6)
        spread = point_extent([q["world"] for q in around], aspect, size)
        anchors = [
            sorted(
                [
                    (q["joints"][k][0] - q["offset"][0], q["joints"][k][1] - q["offset"][1])
                    for k in ("la", "ra")
                ],
                key=lambda xy: xy[0],
            )
            for q in around
            if "la" in q["joints"] and "ra" in q["joints"]
            # A missing ankle is sometimes reported twice on the visible foot.
            and (editing == "classic" or distance(q["joints"]["la"], q["joints"]["ra"], aspect) > 0.04 * size)
        ]
        foot_spread = max(
            (point_extent([pair[k] for pair in anchors], aspect, size) for k in (0, 1)), default=0
        )
        # Technical sequences can leave the hips almost still. Look for a
        # sustained change of support, not just one hand waving during a rest.
        # Compare ankle *positions* irrespective of left/right labels. Pose
        # detectors can swap legs when somebody rests with a hip turned.
        technical = editing == "updated" and (
            min(len(left), len(right)) >= 2 and support >= 0.33
            and (spread > 0.075 or foot_spread >= 0.15)
            and ((feet > 0.105 and hands > 0.13)
                 or (foot_spread > 0.18 and feet > 0.15)
                 or (hands > 0.20 and slide > 0.055))
        )
        stable = spread < 0.13 and (foot_spread < 0.24 or spread < 0.06) and not technical
        loose_descent = rise < -0.25 and slide < max(0.14, -rise * 0.43) and feet < max(0.32, -rise * 0.8)
        falling = rise < -0.65
        if p["xy"][1] < 0.075 and spread * size < 0.018:
            stable = True  # Only a sliver of the climber is visible against the upper frame edge.
        before = pose_window(track, scenes, scene, i - 9, i - 3)
        after = pose_window(track, scenes, scene, i + 3, i + 10)
        if before and after:
            old, new = median_position(before, "world"), median_position(after, "world")
            drop = (new[1] - old[1]) / size
            if drop > 0.46 and abs(new[0] - old[0]) * aspect / size < drop * 0.52 and rise < 0.04:
                loose_descent = True
        if not ground[i] and not falling and not stable and not loose_descent:
            action[i] = (
                technical
                or rise > 0.12
                and support > 0.22
                or slide > 0.15
                and (support > 0.24 or feet > 0.15)
                or feet > 0.16
                and (support > 0.30 or hands > 0.16)
                or feet > 0.08
                and hands > 0.18
                and support > 0.42
            )
    # Only bridge missing ground observations beside a known touchdown/takeoff.
    for a, b in spans(ground, gap=3):
        ground[a:b] = [True] * (b - a)
        for direction, edge in [(-1, a), (1, b - 1)]:
            for k in range(1, 9):
                i = edge + direction * k
                if not 0 <= i < n or scenes[i] != scenes[edge] or track[i] is not None:
                    break
                ground[i] = True
    if editing == "updated":
        for i, on_floor in enumerate(ground):
            if on_floor:
                action[i] = False
    return action, ground


def attempts(action, ground, scenes, track, *, editing="classic"):
    results = []
    for i in range(1, len(track) - 2):
        p = track[i]
        prev = track[i - 1]
        later = track[i + 2]
        if not (p and prev and later) or scenes[i] != scenes[i - 1]:
            continue
        drop = p["world"][1] - prev["world"][1]
        if drop < 0.68 * prev["size"] or later["world"][1] < prev["world"][1] + drop * 0.5:
            continue
        action[max(0, i - 2) : i + 2] = [True] * len(action[max(0, i - 2) : i + 2])
        quiet = 0
        for k in range(i + 2, min(len(track), i + 65)):
            if scenes[k] != scenes[i] or ground[k]:
                break
            if track[k] and track[k]["world"][1] < prev["world"][1] - 0.08 * prev["size"]:
                break
            quiet = 0 if action[k] else quiet + 1
            action[k] = False
            if quiet >= 6:
                break
    # Classic bridges at most four inactive seconds. Updated treats longer
    # setups as continuous but splits at touchdowns and checks isolated poses.
    updated = editing == "updated"
    for lo, hi in spans(action, gap=12 if updated else 4):
        breaks = [lo] + [
            i for i in range(lo + 1, hi)
            if scenes[i] != scenes[i - 1] or (updated and ground[i] and not ground[i-1])
        ] + [hi]
        for a, b in zip(breaks, breaks[1:]):
            active = [i for i in range(a, b) if action[i]]
            if updated:
                active = [i for i in active if any(
                    action[j] for j in range(max(a, i-3), min(b, i+4)) if j != i
                )]
            if len(active) < 2:
                continue
            a, b = active[0], active[-1] + 1
            for _ in range(2 if updated else 1):
                if a and scenes[a - 1] == scenes[a]:
                    a -= 1
            tail = 2
            if updated:
                last = track[active[-1]]
                tail = 4
                if last and last["xy"][1] < 0.25:
                    tail = 2 if last["box"][1] < 0.035 else 9
            end = b
            while end < len(action) and end < b + tail and scenes[end] == scenes[b - 1] and not ground[end]:
                end += 1
            results.append([a, end])
    return results


def landings(track, scenes, ground, active):
    """Keep the last few seconds of a descent plus touchdown, once per return."""
    ends = []
    for i, on_floor in enumerate(ground):
        if not on_floor or not i or ground[i-1] or not track[i]:
            continue
        scene = scenes[i]
        above = pose_window(track, scenes, scene, i-8, i)
        if not above or not any(a < i and scenes[a] == scene for a, b in active):
            continue
        p = track[i]
        drop = p["world"][1] - min(q["world"][1] for q in above)
        if drop < 0.65 * p["size"]:
            continue
        a, b = i, i+1
        while a > max(0, i-6) and scenes[a-1] == scene and not ground[a-1]:
            a -= 1
        while b < min(len(track), i+4) and scenes[b] == scene and ground[b]:
            b += 1
        ends.append((a, b))
    return ends


def pose_distance(p, q, aspect):
    size = (p["size"] + q["size"]) / 2
    center = distance(p["world"], q["world"], aspect) / size
    common = [k for k in ("lw", "rw", "la", "ra") if k in p["joints"] and k in q["joints"]]
    diffs = []
    for k in common:
        a = [(x - y) / p["size"] for x, y in zip(p["joints"][k], p["xy"])]
        b = [(x - y) / q["size"] for x, y in zip(q["joints"][k], q["xy"])]
        diffs.append(distance(a, b, aspect))
    return center, statistics.median(diffs) if len(diffs) >= 2 else 0.4


def filter_repeats(ranges, track, scenes, aspect, *, editing="classic"):
    # Compare short runs of ordered poses in the same part of the wall. A new
    # high point, different footwork, or traverse should survive the comparison.
    kept = []
    removed = []
    history = defaultdict(list)
    for a, b in ranges:
        scene = scenes[min(len(track) - 1, (a + b) // 2)]
        run = [(i, track[i]) for i in range(a, b, 2) if track[i] and scenes[i] == scene]
        if not run:
            continue
        # Compare to earlier attempts, never to adjacent frames of this same attempt.
        duplicate = []
        for index, (i, p) in enumerate(run):
            nearby = [
                (j, q)
                for j, q in history[scene]
                if i - j > 8
                and distance(p["world"], q["world"], aspect) < 0.27 * max(p["size"], q["size"])
            ]
            match = False
            for j, q in nearby:
                c, d = pose_distance(p, q, aspect)
                if c > 0.22 or d > 0.19:
                    continue
                ni, np = run[min(index + 2, len(run) - 1)]
                if ni <= i:
                    continue
                # The earlier sequence must go to a similar place in the same order.
                for nj, nq in history[scene]:
                    if j + 1 <= nj <= j + (ni - i) + 3:
                        c2, d2 = pose_distance(np, nq, aspect)
                        if c2 < 0.30 and d2 < 0.23:
                            match = True
                            break
                if match:
                    break
            duplicate.append(match)
        discard = set()
        for lo, hi in spans(duplicate, gap=1):
            if hi - lo >= 7 and sum(duplicate[lo:hi]) / (hi - lo) >= 0.75:
                discard.update(range(run[lo][0], min(b, run[hi - 1][0] + 2)))
        if sum(duplicate) >= 0.77 * len(run) and not any(
            min((q["world"][1] for _, q in history[scene]), default=1) - p["world"][1] > 0.17 * p["size"]
            for _, p in run
        ):
            discard = set(range(a, b))
        old_high = min((q["world"][1] for _, q in history[scene]), default=2.0)
        start_y = quantile([p["world"][1] for _, p in run[:3]], 0.5)
        end_y = quantile([p["world"][1] for _, p in run[-3:]], 0.5)
        scale = statistics.median(p["size"] for _, p in run)
        new_high = min(p["world"][1] for _, p in run)
        if start_y - end_y > 0.65 * scale and new_high < old_high - 0.17 * scale:
            discard.clear()  # Keep the approach to a successful extension in sequence.
        # A repeat may be shortened but its start, high point and outcome
        # still matter. Don't break up a sequence for a short matched prefix.
        if editing == "updated" and discard:
            peak = min(run, key=lambda ip: ip[1]["world"][1])[0]
            discard = {i for i in discard if a+4 <= i < b-5 and abs(i-peak) > 3}
            discard = {i for lo, hi in spans([i in discard for i in range(a,b)])
                       if hi-lo >= 12 for i in range(a+lo, a+hi)}
        for lo, hi in spans([i not in discard for i in range(a, b)]):
            if hi - lo >= 3:
                kept.append([a + lo, a + hi])
                history[scene].extend((i, p) for i, p in run if a + lo <= i < a + hi)
        for lo, hi in spans([i in discard for i in range(a, b)]):
            removed.append([a + lo, a + hi])
    return kept, removed


CLASSIC_ROUTE_WORDS = set(
    "climb climbing move moves beta route crux hold holds foot feet hand hands finger fingers "
    "reach reached left right high step heel toe crimp crimping clip draw draws rope belay "
    "fell fall try tried again send sent stuck figured strong nice scared pumped thanks".split()
)


def classic_conversations(ground, audio, duration):
    """Keep complete spoken exchanges at ground level; weight route discussion and reactions."""
    kept = []
    for lo, hi in spans(ground, gap=4):
        if hi - lo < 3:
            continue
        # Use a little adjacent time to avoid entering an exchange mid-sentence.
        phrases = [
            q
            for q in audio["phrases"]
            if q["end"] > lo - 1 and q["start"] < hi + 1 and min(q["end"], hi) - max(q["start"], lo) > 0.3
        ]
        if phrases:
            groups = []
            for q in sorted(phrases, key=lambda q: q["start"]):
                if not groups or q["start"] - groups[-1][-1]["end"] > 3.8:
                    groups.append([])
                groups[-1].append(q)
            for group in groups:
                words = re.findall(r"[\w']+", " ".join(q["text"] for q in group).lower())
                topical = len(CLASSIC_ROUTE_WORDS.intersection(words))
                reaction = any(
                    s["laughter"] > 0.3 and group[0]["start"] - 1 < s["start"] < group[-1]["end"] + 1
                    for s in audio["sounds"]
                )
                if not (
                    topical
                    and len(words) >= 3
                    or len(group) >= 2
                    and len(words) >= 7
                    or len(words) >= 13
                    or reaction
                    and len(words) >= 2
                ):
                    continue
                a = max(0, lo - 2, group[0]["start"] - 1.1)
                b = min(duration, hi + 2, group[-1]["end"] + 1.25)
                if b > a:
                    why = (
                        "ground conversation with route or reaction cues"
                        if topical or reaction
                        else "sustained ground conversation"
                    )
                    kept.append((a, b, why))
            continue
        # This also covers an installed recognizer missing a quiet exchange.
        hits = [
            s
            for s in audio["sounds"]
            if lo <= s["start"] < hi and (s["voice"] > 0.52 or s["laughter"] > 0.40)
        ]
        groups = []
        for s in hits:
            if not groups or s["start"] - groups[-1][-1]["end"] > 2.4:
                groups.append([])
            groups[-1].append(s)
        for group in groups:
            a, b = group[0]["start"], group[-1]["end"]
            if (
                b - a >= 4
                and len(group) * 0.75 / (b - a) > 0.38
                or b - a >= 2
                and any(s["laughter"] > 0.50 for s in group)
            ):
                kept.append(
                    (
                        max(0, a - 1.0),
                        min(duration, b + 1.2),
                        "ground speech and turn-taking cues; review by ear",
                    )
                )
    return kept


ROUTE_WORDS = set(
    "climb climbing beta route crux hold holds heel toe footwork crimp crimping clip "
    "quickdraw rope belay fell fall send sent pumped".split()
)
REACTIONS = re.compile(r"\b(nice|awesome|amazing|strong|let.s go|come on|good job|you got (it|this)|oh yeah)\b")


def meaningful(phrase):
    text = re.sub(r"[^\w' ]+", " ", phrase["text"].lower())
    text = " ".join(text.split())
    words = text.split()
    return bool(REACTIONS.search(text) or (len(words) >= 3 and ROUTE_WORDS.intersection(words)))


def conversations(ground, audio, duration, *, editing="classic"):
    if editing == "classic":
        return classic_conversations(ground, audio, duration)
    # Updated requires positive transcript evidence even in a busy room.
    kept = []
    for q in audio["phrases"]:
        lo, hi = max(0, int(q["start"])), min(len(ground), math.ceil(q["end"]))
        if not meaningful(q) or not any(ground[lo:hi]):
            continue
        a, b = max(0, q["start"]-0.65), min(duration, q["end"]+0.85)
        kept.append((a, b, "route discussion or reaction"))
    return kept


def framing(track, a, b, *, landing=False):
    """Park the camera while the body fits. Pan only to protect the margins."""
    samples = [(i, track[i]) for i in range(int(a), min(len(track), math.ceil(b))) if track[i]]
    wide = 1.0, [[0, 0.5, 0.5]], "wide (uncertain track)"
    if not samples or len(samples) < (b-a) * 0.60:
        return wide
    gaps = [k-j for (j,_), (k,_) in zip(samples, samples[1:])]
    if max([samples[0][0]-a, b-samples[-1][0], *gaps]) > 7:
        return wide

    boxes = [(i, [clamp(x, 0, 1) for x in p["box"]]) for i, p in samples]
    size = statistics.median(p["size"] for _, p in samples)
    travel = max(p["xy"][1] for _, p in samples) - min(p["xy"][1] for _, p in samples)
    # Include route context on longer pitches. Use one focal length per shot.
    fraction = max(0.5 + min(0.16, travel * 0.24), size / 0.245, 0.76 if landing else 0)
    fraction = max(fraction, max(1.22 * (v[j+2] - v[j]) for _, v in boxes for j in (0, 1)))
    while fraction < 1:
        fraction = min(1, math.ceil(fraction*1000)/1000)
        half = fraction / 2
        path = []
        for j in (0, 1):
            # If a single framing fits the whole shot, lock that axis.
            start = min(v[j] for _, v in boxes)
            stop = max(v[j+2] for _, v in boxes)
            center = clamp((start+stop)/2, half, 1-half)
            # Leave space above the hands for the next hold.
            margin = fraction * (0.23 if j and travel > 0.45 else 0.12)
            axis = []
            for i, v in boxes:
                lo = clamp(v[j+2]+margin-half, half, 1-half)
                hi = clamp(v[j]-margin+half, half, 1-half)
                center = clamp(center, lo, hi) if lo <= hi else (lo+hi)/2
                axis.append(center)
            path.append(axis)
        # A symmetric low-pass filter anticipates movement without chasing
        # every shift of weight. Widen if the smoothed path would clip a limb.
        points = []
        safe = True
        for k, (i, v) in enumerate(boxes):
            window = range(max(0, k-8), min(len(boxes), k+9))
            weights = [math.exp(-0.5*((boxes[m][0]-i)/2.8)**2) for m in window]
            xy = [sum(axis[m]*w for m,w in zip(window, weights))/sum(weights) for axis in path]
            if any(x-half > v[j]+1e-6 or x+half < v[j+2]-1e-6 for j,x in enumerate(xy)):
                safe = False
                break
            points.append([max(0, i-a), *[round(x, 6) for x in xy]])
        if safe:
            points[0][0] = 0
            keys = simplify(points, tolerance=0.0005)
            if len({tuple(row[1:]) for row in keys}) == 1:
                return fraction, keys[:1], "locked"
            return fraction, keys, "smooth pan"
        fraction += 0.04
    return 1.0, [[0, 0.5, 0.5]], "wide (movement exceeds margins)"


def simplify(points, tolerance=0.007):
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]

    def error(p):
        u = (p[0] - a[0]) / (b[0] - a[0])
        return max(abs(p[k] - (a[k] + u * (b[k] - a[k]))) for k in (1, 2))

    i = max(range(1, len(points) - 1), key=lambda j: error(points[j]))
    if error(points[i]) <= tolerance:
        return [a, b]
    return simplify(points[: i + 1], tolerance)[:-1] + simplify(points[i:], tolerance)


def select_cuts(frames, audio, duration, aspect, anchor, editing, reactions):
    """Choose intervals on the raw timeline before deciding how to frame them."""
    if editing not in ("classic", "updated"):
        raise ValueError(f"Unknown editing mode: {editing}")
    tr, sc, pop, identity = track_people(frames, duration, aspect, anchor, editing=editing)
    act, ground = evidence(tr, sc, pop, aspect, editing=editing)
    bouts = attempts(act, ground, sc, tr, editing=editing)
    active, duplicates = filter_repeats(bouts, tr, sc, aspect, editing=editing)
    speech = conversations(ground, audio, duration, editing=editing)
    outcomes = landings(tr, sc, ground, active) if editing == "updated" else []
    # Avoid starting a return in the middle of an audible reaction.
    for j, (a, b) in enumerate(outcomes):
        for lo, hi in reactions:
            if a-2 <= lo < a < hi and sc[int(lo)] == sc[a]:
                outcomes[j] = (max(0, lo-0.35), b)
                break
    edges = sorted({max(0, min(duration, float(t))) for a, b, *_ in active + speech + outcomes for t in (a, b)})
    rows = []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2
        why = next((r for x, y, r in speech if x <= mid < y), None)
        if editing == "classic" and why:
            # Classic keeps the entire exchange, including overlaps with climbing.
            kind, reason = "ground", why
        elif any(x <= mid < y for x, y in active):
            kind = "climb"
            reason = ("active climbing or an immediate catch" if editing == "classic"
                      else "continuous movement, setup and follow-through")
        elif any(x <= mid < y for x, y in outcomes):
            kind, reason = "landing", "return to the ground and reaction"
        elif why:
            kind, reason = "ground", why
        else:
            continue
        if (
            rows
            and rows[-1][2] == kind
            and abs(rows[-1][1] - a) < 0.001
            and sc[int(rows[-1][0])] == sc[int(a)]
        ):
            rows[-1][1] = b
        else:
            rows.append([a, b, kind, reason])
    if not rows:
        raise ValueError(
            "No climbing movement or ground conversation qualified for an edit. Try a subject anchor if multiple people are visible."
        )
    if editing == "updated":
        # Establish the whole wall just before leaving the floor on a long ascent.
        for i, (a, b, kind, _) in enumerate(rows):
            if kind == "climb" and b-a >= 30 and any(ground[int(a):int(a)+3]):
                rows[i][0] += 3
                rows.insert(i, [a, a+3, "establish", "show the wall and takeoff"])
                break
    return rows, tr, identity, duplicates


def plan_edit(source, video, frames, audio, anchor, *, editing="classic"):
    duration = float(video["duration"])
    w, h = display_size(video)
    reactions = [(q["start"], q["end"]) for q in audio["phrases"] if meaningful(q)]
    reactions += [(q["start"], q["end"]) for q in audio["sounds"] if q["laughter"] >= 0.65]
    rows, tr, identity, duplicates = select_cuts(frames, audio, duration, w/h, anchor, editing, reactions)
    # Both selectors feed the same stabilized camera and reaction-aware mix.
    shots = []
    for a, b, kind, reason in rows:
        if b - a < 0.25:
            continue
        if kind in ("climb", "landing"):
            fraction, keys, mode = framing(tr, a, b, landing=kind == "landing")
        else:
            fraction, keys, mode = 1.0, [[0, 0.5, 0.5]], "wide"
        shots.append(
            dict(
                start=round(a, 4),
                end=round(b, 4),
                kind=kind,
                reason=reason,
                framing=mode,
                crop_fraction=fraction,
                centers=keys,
            )
        )
        highlights = [[round(max(a, x), 3), round(min(b, y), 3)]
                      for x, y in sorted(reactions) if min(b, y) > max(a, x)]
        if highlights:
            shots[-1]["reactions"] = highlights
        if kind == "ground" and audio["phrases"]:
            shots[-1]["transcript"] = [
                {"start": p["start"], "end": p["end"], "text": p["text"]}
                for p in audio["phrases"]
                if min(b, p["end"]) - max(a, p["start"]) > 0.3
            ]
    dropped = []
    boundaries = sorted(
        {
            0.0,
            duration,
            *[t for s in shots for t in (s["start"], s["end"])],
            *[min(t, duration) for pair in duplicates for t in pair],
        }
    )
    for a, b in zip(boundaries, boundaries[1:]):
        t = (a + b) / 2
        if b - a < 0.01 or any(s["start"] <= t < s["end"] for s in shots):
            continue
        reason = (
            "repeated movement in the same part of the wall"
            if any(x <= t < y for x, y in duplicates)
            else "rest, reset, or insufficient climbing/conversation evidence"
        )
        if dropped and dropped[-1]["end"] == round(a, 4) and dropped[-1]["reason"] == reason:
            dropped[-1]["end"] = round(b, 4)
        else:
            dropped.append(dict(start=round(a, 4), end=round(b, 4), reason=reason))
    return {
        "schema": "climbing-raw-v1",
        "editing": editing,
        "source": str(source.resolve()),
        "source_bytes": source.stat().st_size,
        "duration": duration,
        "display_size": [w, h],
        "identity": identity,
        "speech_analysis": audio["transcript"],
        "shots": shots,
        "excluded": dropped,
    }


def display_size(video):
    w, h = video["width"], video["height"]
    for side in video.get("side_data_list", []):
        if round(float(side.get("rotation", 0)) / 90) % 2:
            return h, w
    return w, h


def analyze(source, streams, work, anchor, language, *, editing="classic"):
    swift = shutil.which("swiftc")
    if sys.platform != "darwin" or not swift:
        raise ValueError(
            "Raw analysis needs macOS and the Swift compiler from Apple’s Command Line Tools."
        )
    exe = work / "climb-signals"
    subprocess.run(
        [
            swift,
            "-O",
            "-suppress-warnings",
            "-parse-as-library",
            str(Path(__file__).with_name("ClimbSignals.swift")),
            "-o",
            str(exe),
        ],
        check=True,
    )
    poses = work / "poses.json"
    sound = work / "audio.json"

    def picture():
        subprocess.run([str(exe), "vision", str(source), str(poses)], check=True)

    def listen():
        if not any(s["codec_type"] == "audio" for s in streams):
            sound.write_text(json.dumps({"transcript": "no audio", "phrases": [], "sounds": []}))
            return
        wav = work / "location.wav"
        subprocess.run(
            [
                binary("ffmpeg"),
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-af",
                "highpass=f=70,dynaudnorm=f=250:g=15:m=18",
                "-c:a",
                "pcm_s16le",
                str(wav),
            ],
            check=True,
        )
        subprocess.run([str(exe), "audio", str(wav), str(sound), language], check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        vision = pool.submit(picture)
        speech = pool.submit(listen)
        vision.result()
        speech.result()
    video = next(s for s in streams if s["codec_type"] == "video")
    return plan_edit(source, video, json.loads(poses.read_text()), json.loads(sound.read_text()), anchor, editing=editing)


def parse_anchor(value):
    if value is None:
        return None
    try:
        stamp, x, y = value.split(",")
        parts = list(map(float, stamp.split(":")))
        if len(parts) not in (1, 2):
            raise ValueError
        t = parts[-1] + (60 * parts[0] if len(parts) == 2 else 0)
        x, y = float(x), float(y)
        if not (math.isfinite(t) and t >= 0 and 0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError
        return (t, x, y)
    except ValueError:
        raise ValueError(
            "Use --subject TIME,X,Y with a time in seconds or M:SS and image coordinates between 0 and 1, measured from the top left."
        ) from None


def camera_path(keys, frames, rate, fraction):
    """Sample monotone cubic Hermite curves. Velocity carries across keyframes."""
    slopes = [[0.0, 0.0] for _ in keys]
    for k in range(1, len(keys)-1):
        a, b, c = keys[k-1:k+2]
        for j in (1, 2):
            left = (b[j]-a[j]) / (b[0]-a[0])
            right = (c[j]-b[j]) / (c[0]-b[0])
            if left * right > 0:
                slopes[k][j-1] = 2 * left * right / (left + right)
    path = []
    k = 0
    half = fraction/2
    for frame in range(frames):
        t = frame/rate
        while k+1 < len(keys) and t >= keys[k+1][0]:
            k += 1
        xy = keys[k][1:]
        if k+1 < len(keys):
            a, b = keys[k:k+2]
            dt = b[0]-a[0]
            u = (t-a[0])/dt
            xy = [a[j+1] + (b[j+1]-a[j+1])*u*u*(3-2*u)
                  + dt*u*(1-u)*((1-u)*slopes[k][j]-u*slopes[k+1][j]) for j in (0, 1)]
        path.append([clamp(x, half, 1-half) for x in xy])
    return path


def validate(plan, source, video):
    if plan.get("schema") != "climbing-raw-v1":
        raise ValueError("Unrecognized raw edit plan.")
    duration = float(video["duration"])
    if source.stat().st_size != plan["source_bytes"] or abs(duration - plan["duration"]) > 0.03:
        raise ValueError("The raw file does not match this edit plan.")
    last = 0.0
    if not plan["shots"]:
        raise ValueError("The plan contains no retained shots.")
    for s in plan["shots"]:
        if not last - 0.0001 <= s["start"] < s["end"] <= duration + 0.001:
            raise ValueError("Shots must be in order, non-overlapping and within the raw timeline.")
        last = s["end"]
        if not 0.05 <= s["crop_fraction"] <= 1:
            raise ValueError("Invalid crop size in the plan.")
        keys = s["centers"]
        if not keys or keys[0][0] != 0:
            raise ValueError("A shot needs a framing key at zero seconds.")
        prev = -1
        for t, x, y in keys:
            if not (prev < t <= s["end"] - s["start"] + 0.002 and 0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Invalid camera key in the plan.")
            prev = t


def render_chunk(command, source, shot, frames, rate, width, height, work):
    """Stream subpixel pans to the encoder. Locked shots need no extra decoder."""
    if not needs_pan(shot):
        subprocess.run(command, check=True)
        return
    exe = work / "smooth-pan"
    if not exe.exists():
        if sys.platform != "darwin" or not shutil.which("swiftc"):
            raise ValueError("Moving crops require macOS and the Swift compiler.")
        subprocess.run(["swiftc", "-O", "-suppress-warnings",
                        str(Path(__file__).with_name("SmoothPan.swift")), "-o", str(exe)], check=True)
    spec = work / "pan.json"
    fraction = shot["crop_fraction"]
    spec.write_text(json.dumps(dict(
        start=shot["start"], rate=rate, width=width, height=height, fraction=fraction,
        centers=camera_path(shot["centers"], frames, rate, fraction),
    )))
    with subprocess.Popen([str(exe), str(source), str(spec)], stdout=subprocess.PIPE) as camera:
        try:
            subprocess.run(command, stdin=camera.stdout, check=True)
        finally:
            camera.stdout.close()
        if camera.wait():
            raise RuntimeError("Could not finish the subpixel pan.")


def needs_pan(shot):
    return shot["crop_fraction"] < 1 and len({tuple(row[1:]) for row in shot["centers"]}) > 1


def camera_levels(shots, rate, with_music):
    """Attenuate gym ambience. Briefly restore a little more sound for reactions."""
    bed = 0.16 if with_music else 0.40
    intervals = []
    elapsed = 0
    for shot in shots:
        frames = max(1, round((shot["end"] - shot["start"]) * rate))
        highlights = shot.get("reactions", [])
        peak = 0.43 if with_music else 0.68
        if shot["kind"] == "ground":
            highlights = [[shot["start"], shot["end"]]]
            peak = 0.85
        for start, end in sorted(highlights):
            lo = elapsed / rate + max(0, start - shot["start"])
            hi = elapsed / rate + min(frames / rate, end - shot["start"])
            if hi <= lo:
                continue
            # Overlapping sound windows should create a single gentle swell.
            if intervals and intervals[-1][1] + 0.6 >= lo and intervals[-1][2] == peak:
                intervals[-1][1] = max(hi, intervals[-1][1])
            else:
                intervals.append([lo, hi, peak])
        elapsed += frames

    # A balanced expression also works on long movies with many exchanges.
    gains = [f"{bed:.3f}"]
    for lo, hi, peak in intervals:
        env = f"clip(min((t-{lo:.4f}+0.55)/0.48,({hi:.4f}+1.1-t)/1.0),0,1)"
        gains.append(f"{peak}*{env}")
    while len(gains) > 1:
        gains = [f"max({a},{b})" for a, b in zip(gains[::2], gains[1::2])] + (
            gains[-1:] if len(gains) % 2 else []
        )
    return f"volume='{gains[0]}':eval=frame"


def render_plan(source, plan, streams, work, output, grade, denoise=True, with_music=False):
    ff = binary("ffmpeg")
    video = next(s for s in streams if s["codec_type"] == "video")
    w, h = display_size(video)
    rate = min(60, max(1, round(float(Fraction(video["avg_frame_rate"])))))
    scale = min(1, 1920 / max(w, h))
    out_w, out_h = (max(2, 2 * round(k * scale / 2)) for k in (w, h))
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    encoder = h264_options({**video, "bit_rate": "18000000" if max(out_w, out_h) > 1280 else "8000000"})
    # Seeking and encoding one shot at a time keeps memory bounded on long recordings.
    manifest = ["ffconcat version 1.0"]
    total_frames = 0
    for i, s in enumerate(plan["shots"]):
        start, end = s["start"], s["end"]
        frames = max(1, round((end - start) * rate))
        duration = frames / rate
        audio_samples = round((total_frames + frames) * 48000 / rate) - round(total_frames * 48000 / rate)
        chunk = work / f"shot-{i:04}.mov"
        command = [ff, "-hide_banner", "-nostdin", "-loglevel", "error", "-n"]
        moving = needs_pan(s)
        if moving:
            command += ["-f", "rawvideo", "-pix_fmt", "nv12", "-video_size", f"{out_w}x{out_h}",
                        "-framerate", str(rate), "-i", "pipe:0"]
        elif "h264_videotoolbox" in encoder:
            command += ["-hwaccel", "auto"]
        if not moving or has_audio:
            command += ["-ss", f"{start:.7f}", "-t", f"{end - start:.7f}", "-i", str(source)]
        if not has_audio:
            command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        vf = ["format=yuv420p"] if moving else [f"fps={rate}:start_time=0"]
        frac = s["crop_fraction"]
        if not moving:
            if frac < 1:
                cw = max(2, 2 * round(w * frac / 2))
                ch = max(2, 2 * round(h * frac / 2))
                _, cx, cy = s["centers"][0]
                x = clamp(2*round((w*cx-cw/2)/2), 0, w-cw)
                y = clamp(2*round((h*cy-ch/2)/2), 0, h-ch)
                vf.append(f"crop={cw}:{ch}:{x}:{y}")
            vf += [f"scale={out_w}:{out_h}:flags=lanczos", "setsar=1"]
        if grade:
            vf.append(grade_filter(video))
        vf += [
            "tpad=stop_mode=clone:stop_duration=0.2",
            f"trim=end_frame={frames}",
            f"settb=1/{rate}",
            "setpts=N",
        ]
        af = ["aresample=48000", "apad", f"atrim=end_sample={audio_samples}", "asetpts=N/SR/TB"]
        # Leave continuous camera audio intact across framing changes.
        fade = min(16800 if s["kind"] == "landing" else 5760, audio_samples // 2)
        if not i or start - plan["shots"][i-1]["end"] > 0.001:
            af.append(f"afade=t=in:ss=0:ns={fade}")
        if i+1 == len(plan["shots"]) or plan["shots"][i+1]["start"] - end > 0.001:
            af.append(f"afade=t=out:ss={audio_samples - fade}:ns={fade}")
        command += [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0" if moving or not has_audio else "0:a:0",
            "-vf",
            ",".join(vf),
            "-af",
            ",".join(af),
            *encoder,
            "-r",
            str(rate),
            "-fps_mode",
            "cfr",
            "-g",
            str(2 * rate),
            "-video_track_timescale",
            str(rate * 1000),
            "-movie_timescale",
            "48000",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-map_metadata",
            "-1",
            str(chunk),
        ]
        print(f"Rendering {i + 1}/{len(plan['shots'])}: {start:.1f}–{end:.1f}s ({s['kind']})", flush=True)
        render_chunk(command, source, s, frames, rate, out_w, out_h, work)
        tracks = probe(chunk)
        if int(tracks[0]["nb_frames"]) != frames:
            raise RuntimeError(f"Incomplete picture in shot {i + 1}.")
        manifest.extend([f"file '{chunk.name}'", f"duration {duration:.9f}"])
        total_frames += frames
    listing = work / "shots.ffconcat"
    listing.write_text("\n".join(manifest) + "\n")
    inputs = [
        ff,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(listing),
    ]
    samples = round(total_frames * 48000 / rate)
    af = f"aresample=48000,apad,atrim=end_sample={samples},asetpts=N/SR/TB"
    if has_audio:
        target = "loudnorm=I=-19:LRA=12:TP=-1.5"
        meter = subprocess.run(
            inputs + ["-vn", "-af", target + ":print_format=json", "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        m = json.loads(re.search(r'\{\s*"input_i".*?\}', meter.stderr, re.S).group())
        if math.isfinite(float(m["input_i"])) and math.isfinite(float(m["target_offset"])):
            names = {
                "measured_I": "input_i",
                "measured_TP": "input_tp",
                "measured_LRA": "input_lra",
                "measured_thresh": "input_thresh",
                "offset": "target_offset",
            }
            af = target + ":" + ":".join(f"{k}={m[v]}" for k, v in names.items()) + ":linear=true," + af
    audio_track = "0:a:0"
    if denoise and has_audio:
        from audio_cleanup import clean_audio

        cleaned = clean_audio(inputs, work, channels=2, audio_filter=af)
        if cleaned:
            inputs += cleaned
            audio_track = "1:a:0"
            af = f"atrim=end_sample={samples},asetpts=N/SR/TB"
    if has_audio:
        af += "," + camera_levels(plan["shots"], rate, with_music)
    subprocess.run(
        inputs
        + [
            "-v",
            "error",
            "-n",
            "-map",
            "0:v:0",
            "-map",
            audio_track,
            "-c:v",
            "copy",
            "-af",
            af,
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            str(rate * 1000),
            "-movie_timescale",
            "48000",
            str(output),
        ],
        check=True,
    )
    return total_frames, total_frames / rate


def raw_workflow(args, music, grade):
    supplied = bool(args.use_plan)
    if supplied:
        plan = json.loads(args.use_plan.read_text())
        source = Path(plan["source"]).expanduser()
        if not source.is_absolute():
            source = args.use_plan.parent / source
    else:
        source = args.raw.expanduser()
    source = source.resolve()
    streams = probe(source)
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    if video is None or not video.get("duration"):
        raise ValueError("Choose a raw movie with a video track and duration.")
    output = (args.output or source.with_name(source.stem + " - auto edit.mp4")).expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("--output must end in .mp4")
    plan_path = output.with_suffix(".json")
    if not args.plan_only and output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use --output for a new filename.")
    if not supplied and plan_path.exists():
        raise FileExistsError(
            f"Plan already exists: {plan_path}. Use --use-plan or choose a new --output."
        )
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".raw-climb-") as folder:
        work = Path(folder)
        if not supplied:
            editing = args.editing or "classic"
            print(f"Analyzing with {editing} cuts and stabilized framing…", flush=True)
            plan = analyze(source, streams, work, parse_anchor(args.subject), args.language, editing=editing)
        validate(plan, source, video)
        if not supplied:
            draft = work / "plan.json"
            draft.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
            os.link(draft, plan_path)
            print(f"Saved cut and framing plan: {plan_path}", flush=True)
        if args.plan_only:
            return
        picture = work / "edit.mp4"
        count, duration = render_plan(source, plan, streams, work, picture, grade,
                                      args.denoise, with_music=bool(music))
        if music:
            mixed = work / "mixed.mp4"
            mix_music(picture, music, mixed, music_lufs=-20)
            picture = mixed
        tracks = probe(picture)
        v = next(s for s in tracks if s["codec_type"] == "video")
        a = next(s for s in tracks if s["codec_type"] == "audio")
        if (
            int(v["nb_frames"]) != count
            or max(abs(float(s["duration"]) - duration) for s in (v, a)) > 0.05
        ):
            raise RuntimeError("Final export failed the picture/sound duration check.")
        os.link(picture, output)
        print(f"Saved {output} ({duration:.2f} seconds).", flush=True)
