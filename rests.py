"""Identify stationary rests and the hang after a catch on one-second pose samples."""
import math
from statistics import median


def points(pose, joints):
    """Wall coordinates, independent of left/right labels and camera translation."""
    dx, dy = pose["offset"]
    return [(x-dx, y-dy) for k, (x, y) in pose["joints"].items() if k in joints]


def near(a, b, aspect, radius):
    return math.hypot((a[0]-b[0])*aspect, a[1]-b[1]) <= radius


def grips(pose):
    return [pt for pt in points(pose, ("lw", "rw"))
            if pt[1] < pose["world"][1] - 0.25*pose["size"]]


def planted_rests(track, scenes, ground, aspect):
    """Find a planted stance even if the free hand is shaking out or chalking."""
    start = 0
    while start+3 < len(track):
        first = track[start]
        if not first or ground[start]:
            start += 1
            continue
        size = first["size"]
        feet = points(first, ("la", "ra"))
        hands = grips(first)
        if len(feet) < 2 or near(*feet, aspect, 0.09*size) or not hands:
            start += 1
            continue
        end = start+1
        while end < len(track):
            p = track[end]
            if not p or ground[end] or scenes[end] != scenes[start]:
                break
            if not near(p["world"], first["world"], aspect, 0.115*size):
                break
            # A detector sometimes reports the visible foot twice. Require every
            # visible ankle to stay on one of the original footholds.
            ankles = points(p, ("la", "ra"))
            if not ankles or any(not any(near(q, f, aspect, 0.085*size) for f in feet) for q in ankles):
                break
            hands = [h for h in hands if any(near(h, q, aspect, 0.095*size) for q in grips(p))]
            if not hands:
                break
            end += 1
        if end-start >= 4:
            # A short pause is often the setup to a move. Only trim one if
            # the free hand actually drops to the hip for several samples.
            lowered = sum(any(y >= p["world"][1]-0.1*size
                              for _, y in points(p, ("lw", "rw"))) for p in track[start:end])
            still = all(near(q["world"], first["world"], aspect, 0.06*size)
                        for q in track[start:end])
            if end-start >= 6 or (lowered >= 3 and still):
                yield start, end
            start = end
        else:
            start += 1


def rope_rests(track, scenes, ground, aspect):
    """Protect a rapid drop and catch, then locate the return to the wall."""
    skip = 0
    for i in range(1, len(track)-10):
        prev, p = track[i-1:i+1]
        if i < skip or not prev or not p or ground[i] or scenes[i-1] != scenes[i]:
            continue
        size = prev["size"]
        y = prev["world"][1]
        if p["world"][1]-y < 0.68*size:
            continue
        # A catch settles well below the release. Reject a single bad detection
        # or a continuing descent to the floor.
        settled = [q["world"] for q in track[i+2:i+9] if q]
        if len(settled) < 5 or any(ground[i:i+9]) or scenes[i+8] != scenes[i]:
            continue
        cx, cy = map(median, zip(*settled))
        if cy-y < 0.65*size or any(abs(q[1]-cy) > 0.35*size for q in settled):
            continue
        # Stop at renewed progress in either direction, a traverse, loss of
        # tracking, or a sustained grip. Kicking and swinging alone don't count.
        last = i+4
        for j in range(i+5, len(track)):
            q = track[j]
            if scenes[j] != scenes[i] or ground[j] or j-last > 3:
                break
            if not q:
                continue
            last = j
            u, v = q["world"]
            if abs(v-cy) > 0.45*size or abs(u-cx)*aspect > 0.85*size:
                break
            following = track[j+1:j+4]
            if len(following) == 3 and any(
                all(r and any(near(hand, h, aspect, 0.075*size) for h in grips(r))
                    for r in following) for hand in grips(q)
            ):
                break
        else:
            j = len(track)
        if j-i >= 13:
            yield i, i+5, j-2
            skip = j


def trim_rests(active, bouts, track, scenes, ground, aspect, reactions):
    """Tighten the chosen ranges without trimming a catch, restart or reaction."""
    keep = [False]*len(track)
    for a, b in active:
        keep[a:b] = [True]*(b-a)
    omitted, protected = [], list(reactions)
    for drop, a, b in rope_rests(track, scenes, ground, aspect):
        # Bridge a pause immediately before the release, but never cross
        # a change of scene or a touchdown.
        lo = drop
        while lo > max(0, drop-8) and scenes[lo-1] == scenes[drop] and not ground[lo-1]:
            lo -= 1
        if not any(keep[lo:a]):
            continue
        protected.append((lo, a))
        keep[lo:a] = [True]*(a-lo)
        keep[a:b] = [False]*(b-a)
        for x, y in reactions:
            if x < b and a < y:
                left, right = max(a, int(x)-1), min(b, math.ceil(y)+1)
                keep[left:right] = [True]*(right-left)
        omitted.append((a, b, "hanging after the catch"))
        # Re-climbing to the high point can fool the repeat filter. Restore
        # the first bout at the restart, including its approach.
        for start, end in bouts:
            if start <= b+2 < end and scenes[b] == scenes[end-1]:
                keep[b:end] = [True]*(end-b)
                break
    for start, end in planted_rests(track, scenes, ground, aspect):
        a, b = start, end-1
        if any(x < b and a < y for x, y in protected):
            continue
        # Require action on both sides. Avoid fragmenting a short move at
        # the edge of an existing cut.
        if a < 3 or b+3 > len(track) or not any(keep[a:b]):
            continue
        if b-a < 5 and not all(keep[a-3:b+3]):
            continue
        if (keep[a] and not all(keep[a-3:a])) or (keep[b-1] and not all(keep[b:b+3])):
            continue
        keep[a:b] = [False]*(b-a)
        omitted.append((a, b, "rest on the same footholds"))
    return keep, omitted
