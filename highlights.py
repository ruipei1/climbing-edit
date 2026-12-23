"""Find highlights in retained climbing shots and assemble an optional opening."""
from collections import Counter
import math
import re
from statistics import median


INTRO_SECONDS = 6.0
DISSOLVE_SECONDS = 0.4
PREVIEW_SECONDS = INTRO_SECONDS + DISSOLVE_SECONDS
MAX_MOMENTS = 8


def movement(before, pose, after, aspect):
    """Score a move in body lengths, compensating for camera motion and scale."""
    size = median(p["size"] for p in (before, pose, after))
    if any(not 0.6 < p["size"]/size < 1.6 for p in (before, pose, after)):
        return 0, ""

    def points(p, keys):
        x, y = p["xy"]
        joints = [p["joints"][k] for k in keys if k in p["joints"]]
        return [((u-x)*aspect/size, (y-v)/size) for u, v in joints]

    hands = points(pose, ("lw", "rw"))
    previous = points(before, ("lw", "rw"))
    feet = points(pose, ("la", "ra"))
    old_feet = points(before, ("la", "ra"))
    rise = (before["world"][1]-pose["world"][1])/size
    progress = (before["world"][1]-after["world"][1])/size
    side = (pose["world"][0]-before["world"][0])*aspect/size
    # Require an elevated hand before a sustained drop to avoid replaying a hang.
    if -2 < rise < -0.45 and progress < -0.45 and any(y > 0.25 for x, y in previous):
        return 1.5 + min(0.5, -rise/2), "Drop"
    if not any(y > 0.22 for x, y in hands) or not -0.2 < rise < 0.65 or abs(side) > 0.55:
        return 0, ""

    # A detector may swap left and right. Compare with the closest old hold.
    def travel(x, y, old):
        return min((math.hypot(x+side-u, y+rise-v) for u, v in old), default=0)

    lift = max(0, min(0.4, progress))
    scores = [(2.4*lift, "Upward move"), (2.6*abs(side)+lift, "Lateral move")]
    for x, y in hands:
        reach = math.hypot(x, y)
        motion = travel(x, y, previous)
        if y > 0.25 and 0.36 < reach < 0.85 and motion > 0.11:
            scores.append((reach + 0.85*min(0.5, motion) + lift, "Reach"))
    for x, y in feet:
        motion = travel(x, y, old_feet)
        if -0.32 < y < 0.08 and motion > 0.13:
            scores.append((0.55 + y + min(0.5, motion) + lift, "High step"))
    if len(feet) == 2:
        span = abs(feet[0][0]-feet[1][0])
        motion = max(travel(x, y, old_feet) for x, y in feet)
        if 0.45 < span < 1.15 and (motion > 0.09 or lift > 0.08):
            scores.append((span + min(0.32, motion) + lift, "Wide stance"))
    return max(scores)


def suggest_moments(shots, track, scenes, aspect):
    """Select well-separated peaks, then give them stable chronological numbers."""
    ranked = []
    for shot in shots:
        if shot["kind"] != "climb":
            continue
        a, b = shot["start"], shot["end"]
        for t in range(math.ceil(a+1), min(len(track)-1, math.floor(b))):
            before, pose, after = track[t-1:t+2]
            if not before or not pose or scenes[t-1] != scenes[t+1]:
                continue
            score, label = movement(before, pose, after or pose, aspect)
            if label == "Drop":
                # A lowering can be fast too. Look for a distinct onset.
                earlier = track[t-2] if t-2 >= a else None
                if not after or (earlier and before["world"][1]-earlier["world"][1] > 0.25*pose["size"]):
                    continue
            if score < 0.48:
                continue
            # Keep the action near the middle even at the edge of a retained shot.
            peak = t-0.25
            length = min(PREVIEW_SECONDS, b-a)
            start = min(max(peak-length/2, a), b-length)
            end = start+length
            indices = range(math.ceil(start), min(len(track), math.ceil(end)))
            if any(scenes[i] != scenes[t] for i in indices):
                continue
            boxes = [track[i]["box"] for i in indices if track[i]]
            if len(boxes) < 0.65*length:
                continue
            # A fixed crop leaves room for both the reach and the recovery.
            lo = [min(box[j] for box in boxes) for j in (0, 1)]
            hi = [max(box[j+2] for box in boxes) for j in (0, 1)]
            fraction = min(1, max(0.4, 1.4*max(h-l for l, h in zip(lo, hi))))
            half = fraction/2
            center = [round(max(half, min(1-half, (l+h)/2)), 5) for l, h in zip(lo, hi)]
            moment = dict(label=label, peak=peak, start=round(start, 4), end=round(end, 4),
                          crop_fraction=round(fraction, 5), center=center)
            ranked.append((score, moment))

    picks, counts = [], Counter()
    spacing = min(15, max(6.5, sum(s["end"]-s["start"] for s in shots)/30))
    while ranked and len(picks) < MAX_MOMENTS:
        _, best = max(ranked, key=lambda pair: pair[0]/(1+0.32*counts[pair[1]["label"]]))
        picks.append(best)
        counts[best["label"]] += 1
        ranked = [(score, m) for score, m in ranked
                  if abs(m["peak"]-best["peak"]) >= spacing
                  and (m["end"] <= best["start"] or m["start"] >= best["end"])]
    return sorted(picks, key=lambda m: m["peak"])


def check_order(order, count):
    if not isinstance(order, list) or any(type(i) is not int or not 1 <= i <= count for i in order):
        raise ValueError(f"Choose numbers from 1 to {count}.")
    if len(set(order)) != len(order):
        raise ValueError("Choose each moment only once.")
    return order


def parse_order(text, count):
    text = text.strip()
    if not text or text.lower() == "skip":
        return []
    if not re.fullmatch(r"[0-9]{1,2}(?:(?:\s*,\s*|\s+)[0-9]{1,2})*", text):
        raise ValueError("Enter numbers in playback order, separated by commas or spaces.")
    return check_order([int(n) for n in re.findall(r"[0-9]+", text)], count)


def validate_moments(moments, duration):
    if not isinstance(moments, list) or len(moments) > MAX_MOMENTS:
        raise ValueError("Invalid intro moments.")
    for m in moments:
        if not (isinstance(m, dict) and isinstance(m.get("label"), str)
                and isinstance(m.get("center"), list) and len(m["center"]) == 2
                and all(type(v) in (float, int) for v in
                        [m.get(k) for k in ("start", "peak", "end", "crop_fraction")] + m["center"])
                and 0 <= m["start"] < m["peak"] < m["end"] <= duration+0.001
                and 1.99 <= m["end"]-m["start"] <= PREVIEW_SECONDS+0.001
                and 0.05 <= m["crop_fraction"] <= 1 and all(0 <= v <= 1 for v in m["center"])):
            raise ValueError("Invalid intro moment in the plan.")


def playback_shots(plan):
    """Prepend replays without changing the chronological cut list or its framing."""
    main = plan["shots"]
    intro = plan.get("intro", {})
    moments = intro.get("moments", [])
    order = check_order(intro.get("order", []), len(moments))
    if not order:
        return main
    transitions = plan.get("transitions", True)
    dissolve = min(DISSOLVE_SECONDS, (main[0]["end"]-main[0]["start"])/2) if transitions else 0
    opening = []
    for i, number in enumerate(order):
        moment = moments[number-1]
        last = i == len(order)-1
        # Center the action in the visible part, reserving a tail for the dissolve.
        tail = dissolve if last else 0
        length = min(INTRO_SECONDS/len(order) + tail, moment["end"]-moment["start"])
        centered = moment["peak"] - (length-tail)/2
        start = min(max(centered, moment["start"]), moment["end"]-length)
        shot = dict(kind="intro", start=start, end=start+length,
                    centers=[[0, *moment["center"]]], crop_fraction=moment["crop_fraction"])
        if transitions and i:
            shot["transition"] = dict(type="cut", video=0, audio=0.18)
        if last and dissolve:
            shot["zoom_out"] = [max(0.3*length, length-1.1), length]
        opening.append(shot)
    if dissolve:
        join = dict(type="dissolve", video=dissolve, audio=dissolve)
        main = [dict(main[0], transition=join), *main[1:]]
    return opening + main
