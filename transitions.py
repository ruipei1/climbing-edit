"""Choose cuts around a rest and keep the picture and ambient sound on one timeline."""
from dataclasses import dataclass
from functools import lru_cache
import math
import statistics
import subprocess


def continuous_ranges(active, scenes, ground, track):
    """Keep the real setup and bridge tiny holes between moves on the same wall."""
    result = []
    for a, b in active:
        visible = [i for i in range(a, b) if track[i]]
        if visible and all(ground[i] for i in visible):
            # A person moving around on the floor can trigger the classic detector.
            continue
        if result:
            end = result[-1][1]
            gap = a-end
            prev, next_pose = track[end-1], track[a]
            # A brief loss of the pose (e.g. while clipping the rope) is weak
            # evidence for a rest. Don't jump through a continuing descent.
            bridge = 0 <= gap <= 2
            if 2 < gap <= 8 and prev and next_pose:
                drop = (next_pose["world"][1]-prev["world"][1])/prev["size"]
                bridge = ((gap <= 4 and drop > 0.35) or
                          (abs(drop) < 0.5 and track[end:a].count(None) >= gap/2))
            if bridge and scenes[end-1] == scenes[a] and not any(ground[end:a+1]):
                result[-1][1] = b
                continue
        # Look just outside the active interval for the last feet-on-floor sample.
        limit = result[-1][1] if result else 0
        near = [i for i in range(max(limit, a-3), min(b, a+4))
                if ground[i] and track[i] and scenes[i] == scenes[a]]
        if near:
            first = max(limit, near[-1]+1-3)
            while first < a and scenes[first] != scenes[a]:
                first += 1
            a = min(a, first)
        result.append([a, b])
    return result


def match_rest(track, scenes, times, end, start, aspect):
    """Look inside omitted time and the short padding at each end of a move."""
    if start-end < 2 or scenes[int(end)-1] != scenes[int(start)]:
        return None
    scene = scenes[int(start)]
    # Don't put most of a short rest back for a marginally closer pose.
    extension = min(2.0, (start-end)*0.25)
    best = None
    for i in range(max(0, int(end)-1), min(len(track), int(end)+5)):
        p = track[i]
        if not p or scenes[i] != scene:
            continue
        for j in range(max(i+1, int(start)-5), min(len(track), int(start)+2)):
            q = track[j]
            if not q or scenes[j] != scene or times[j]-times[i] < 1:
                continue
            if not (end-1 <= times[i] <= end+extension and start-extension <= times[j] <= start+1):
                continue
            # Do not lengthen a rest through an occlusion to reach a matching pose.
            if (sum(o is None for o in track[int(end):i]) >= 2
                    or sum(o is None for o in track[j+1:int(start)]) >= 2):
                continue
            size = (p["size"]+q["size"])/2

            def delta(a, b):
                return math.hypot(aspect*(a[0]-b[0]), a[1]-b[1])/size

            hips = delta(p["world"], q["world"])
            screen = delta(p["xy"], q["xy"])
            scale = abs(math.log(p["size"]/q["size"]))
            if max(hips, screen) > 0.35 or scale > 0.45:
                continue
            limbs = [delta(p["joints"][k], q["joints"][k]) for k in ("lw", "rw", "la", "ra")
                     if k in p["joints"] and k in q["joints"]]
            if len(limbs) < 2 or statistics.median(limbs) > 0.28:
                continue
            # A turning torso or one jumping hand can spoil an otherwise
            # good hip match. The later image pass also sees rope and gear.
            upper = [delta(p["joints"][k], q["joints"][k]) for k in ("ls", "rs", "neck", "nose")
                     if k in p["joints"] and k in q["joints"]]
            cost = (hips + screen + statistics.mean(limbs) + 0.12*scale
                    + 0.3*max(limbs) + 0.5*(statistics.median(upper) if upper else 0)
                    + 0.04*(4-len(limbs)) + 0.018*(abs(times[i]-end)+abs(times[j]-start))
                    + 0.10*(max(0, end-times[i])+max(0, times[j]-start)))
            candidate = (cost, i, j)
            if best is None or candidate < best:
                best = candidate
    return best[1:] if best else None


def movement_score(left, right):
    """Return a scorer for equal-sized 10 Hz luma windows, in 8-bit levels."""
    @lru_cache(None)
    def difference(i, j):
        squares = [(a-b)**2 for a, b in zip(left[i], right[j])]
        rms = math.sqrt(sum(squares)/len(squares))
        if len(squares) != 48*80:
            return rms, 0
        # Check 8x8 tiles too. A free hand at the edge of the crop
        # contributes very little to a whole-frame average.
        blocks = [sum(squares[x:x+8]) for x in range(0, len(squares), 8)]
        peak = max(sum(blocks[k:k+48:6]) for y in range(0, len(blocks), 48)
                   for k in range(y, y+6))
        return rms, math.sqrt(peak/64)

    def score(i, j):
        center, peak = difference(i, j)
        if min(i, j, len(left)-i-1, len(right)-j-1) < 2:
            return center
        # Compare both the pose and signed changes over 400 ms. A hand
        # passing the same point in opposite directions is a poor match.
        before, first = difference(i-2, j-2)
        after, last = difference(i+2, j+2)
        context = (before+after)/2
        motion = math.sqrt(sum(((b-a)-(d-c))**2 for a,b,c,d in
                               zip(left[i-2], left[i+2], right[j-2], right[j+2]))/len(left[i]))
        return 0.55*center + 0.3*context + 0.15*motion + 0.1*peak + 0.05*max(first, last)
    return score


def refine_match(read_frames, track, times, pair, aspect, end, start, *, smooth=False):
    """Pick source times. For a new render also return the motion blend length.

    Only a short, tracked pause may be kept intact (None). Never restore
    a discarded attempt because its endpoints look different.
    """
    i, j = pair
    p, q = track[i], track[j]
    x, y = ((a+b)/2 for a, b in zip(p["xy"], q["xy"]))
    fraction = min(1, 2.0*max(p["size"], q["size"]))
    center = [min(1-fraction/2, max(fraction/2, a)) for a in (x, y)]
    gap = start-end
    if smooth:
        # Search inside the pause. Allow a small correction at the boundary
        # only when the pose pass already put it outside the original gap.
        lo = min(end, times[i])
        hi = max(start, times[j])
        radius = min(3.5, gap-0.8)
        a, b = max(0, lo-0.3), max(0, start-radius-0.3)
        stop_l, stop_r = end+radius+0.3, hi+0.3
        minimum = max(1, gap*0.25)
    else:
        a = max(0, min(times[i], end), times[i]-0.5)
        b = max(0, start-4.5, times[j]-0.5)
        stop_l = min(end+4.5, times[i]+0.5)
        stop_r = min(max(times[j]+0.1, start), times[j]+0.5)
        minimum = max(1, gap*0.65)

    def read(size, point):
        return (read_frames(a, size, point, round((stop_l-a)*10)),
                read_frames(b, size, point, round((stop_r-b)*10)))

    wide = None
    try:
        left, right = read(fraction, center)
        if smooth and fraction < 0.8:
            # The belayer or rope can move independently of the climber.
            wall_l, wall_r = read(1.0, [0.5, 0.5])
            if len(wall_l) == len(left) and len(wall_r) == len(right):
                wide = movement_score(wall_l, wall_r)
    except subprocess.CalledProcessError:
        # A phone recording can have a gap at a candidate timestamp.
        left = right = []
    score = movement_score(left, right)
    first, tail = (3, 2) if smooth else (0, 0)
    best = fallback = None
    for u in range(first, len(left)-tail):
        for v in range(first, len(right)-tail):
            t, s = a+u/10, b+v/10
            trimmed = s-t+1e-6
            if trimmed < 1 or (trimmed < minimum and (not wide or gap > 8)):
                continue
            error = score(u, v)
            background = wide(u, v) if wide else 0
            # Downweight small distant changes but avoid a second person
            # jumping across the picture, even at a very good pose match.
            penalty = 0.18*background + 1.6*max(0, background-4)
            if smooth:
                penalty += 0.4*(abs(t-end)+abs(s-start))
            candidate = (error+penalty, t, s, error, background)
            if trimmed >= minimum and (best is None or candidate < best):
                best = candidate
            if fallback is None or candidate < fallback:
                fallback = candidate
    if best and best[4] > 4 and fallback and fallback < best:
        # Permit a shorter removal when the wider view needs extra time.
        best = fallback
    if best is None:
        return (times[i], times[j], 0) if smooth else (times[i], times[j])
    _, t, s, error, background = best
    if not smooth:
        return t, s
    # A short setup, clip or new hold is worth keeping if no similar
    # body and motion exist. A long gap stays cut even on a poor match.
    if (error > 13 or background > 8) and gap <= 8 and all(track[int(end):math.ceil(start)+1]):
        return None
    duration = 0
    if 5 <= error <= 17 and background <= 8:
        duration = 0.3 if error < 11 else 0.47
    return t, s, duration


def match_cuts(rows, track, scenes, frames, aspect, refine=None):
    """Mark the incoming shot at each cut. Never dissolve between climbing moves."""
    times = list(range(len(track)))
    for f in frames:
        times[min(len(times)-1, max(0, round(f["t"])))] = f["t"]
    joins = [None]*len(rows)
    for k in range(1, len(rows)):
        prev, shot = rows[k-1], rows[k]
        end, start = prev[1], shot[0]
        if start-end <= 0.001:
            continue
        kind = "cut"
        motion = 0
        if prev[2] == shot[2] == "climb":
            pair = match_rest(track, scenes, times, end, start, aspect)
            if pair:
                result = (refine(track, times, pair, aspect, end, start) if refine
                          else (times[pair[0]], times[pair[1]]))
                if result is None:
                    # Rejoin the two ranges before framing and audio analysis.
                    prev[1] = start
                    continue
                a, b = result[:2]
                if a-prev[0] >= 1 and shot[1]-b >= 1 and b-a >= 1-1e-6:
                    prev[1], shot[0] = a, b
                    kind = "match"
                    if len(result) == 3:
                        motion = result[2]
        elif prev[2] == "climb" and shot[2] == "landing":
            kind = "dissolve"
        joins[k] = dict(type=kind, audio=0.8, video=0.4 if kind == "dissolve" else 0)
        if motion:
            joins[k].update(motion=motion, audio=1.0)
    return joins


@dataclass(frozen=True)
class Timing:
    start: int       # first frame on the exported timeline
    frames: int      # includes the incoming dissolve
    overlap: int     # frames already rendered with the preceding picture
    crossfade: int   # samples overlapping the preceding sound

    @property
    def end(self):
        return self.start + self.frames


def timeline(shots, rate):
    """Round once to output frames. Derive audio sample positions from those frames."""
    result = []
    for i, shot in enumerate(shots):
        frames = max(1, round((shot["end"]-shot["start"])*rate))
        join = shot.get("transition", {})
        start = overlap = crossfade = 0
        if i:
            prev = result[-1]
            start = prev.end
            gap = shot["start"]-shots[i-1]["end"]
            # Intro clips can jump backward or forward on the source timeline.
            replay = shots[i-1].get("kind") == "intro"
            if join and (replay or gap > 0.001):
                # Neither handle can consume more than half of a very short shot.
                limit = min(prev.frames, frames)//2
                overlap = min(round(join["video"]*rate), limit)
                start -= overlap
                # Borrow ambience on both sides of the gap. Only the picture
                # dissolve shortens the edit. A match cut loses no frames.
                available = 2*shot["start"] if replay else gap
                crossfade = round(48000*min(join["audio"], available+overlap/rate,
                                              min(prev.frames, frames)/rate))
        result.append(Timing(start, frames, overlap, crossfade))
    return result


def motion_handles(shots, timing, rate):
    """Read the opposite source handle with the current frame's camera path."""
    handles = [[] for _ in shots]
    for k in range(1, len(shots)):
        shot, prev = shots[k], shots[k-1]
        transition = shot.get("transition", {})
        seconds = transition.get("motion", 0)
        if not seconds or transition["type"] != "match":
            continue
        left, right = timing[k-1], timing[k]
        out = prev["start"] + left.frames/rate
        incoming = shot["start"]
        count = min(round(rate*seconds/2), left.frames//2, right.frames//2,
                    math.floor((incoming-out)*rate/2))
        if count < 2:
            continue
        handles[k-1].append(dict(start=left.frames-count, count=count,
                                 other=incoming-count/rate, incoming=False))
        handles[k].append(dict(start=0, count=count, other=out, incoming=True))
    return handles


def render_ambience(ff, source, shots, timing, rate, work):
    """Crossfade the camera audio on the picture clock with short source handles."""
    def sample(frame):
        return round(frame*48000/rate)

    def extra(i):
        if not 0 < i < len(timing):
            return 0
        # The part of a dissolve already in both clips needs no extra audio.
        return max(0, timing[i].crossfade - (sample(timing[i-1].end)-sample(timing[i].start)))

    # Bound the number of concurrently open decoders even for long compilations.
    def combine(parts, level):
        output = []
        for offset in range(0, len(parts), 24):
            batch = parts[offset:offset+24]
            path = work / f"ambience-{level}-{offset}.wav"
            command = [ff, "-v", "error", "-nostdin", "-n", "-filter_complex_threads", "1"]
            filters = []
            for j, (i, file) in enumerate(batch):
                if level:
                    command += ["-i", str(file)]
                    filters.append(f"[{j}:a:0]anull[a{j}]")
                else:
                    shot, clock = shots[i], timing[i]
                    before = extra(i)//2
                    after = extra(i+1)-extra(i+1)//2
                    length = sample(clock.end)-sample(clock.start)+before+after
                    start = max(0, shot["start"]-before/48000)
                    command += ["-ss", f"{start:.8f}", "-t", f"{length/48000:.8f}",
                                "-vn", "-sn", "-dn", "-i", str(file)]
                    chain = ["aresample=48000", "aformat=channel_layouts=stereo", "apad",
                             f"atrim=end_sample={length}", "asetpts=N/SR/TB"]
                    fade = min(16800 if shot["kind"] == "landing" else 5760, length//2)
                    if not i or (not clock.crossfade and (
                            shots[i-1]["kind"] == "intro" or shot["start"]-shots[i-1]["end"] > 0.001)):
                        chain.append(f"afade=t=in:ns={fade}")
                    if i+1 == len(shots) or (not timing[i+1].crossfade and
                            (shot["kind"] == "intro" or shots[i+1]["start"]-shot["end"] > 0.001)):
                        chain.append(f"afade=t=out:ss={length-fade}:ns={fade}")
                    filters.append(f"[{j}:a:0]{','.join(chain)}[a{j}]")
                if j:
                    n = timing[i].crossfade
                    mix = f"acrossfade=ns={n}:c1=qsin:c2=qsin" if n else "concat=n=2:v=0:a=1"
                    filters.append(f"[{last}][a{j}]{mix}[mix{j}]")
                last = f"mix{j}" if j else "a0"
            command += ["-filter_complex", ";".join(filters), "-map", f"[{last}]",
                        "-c:a", "pcm_f32le", "-rf64", "auto", str(path)]
            subprocess.run(command, check=True)
            output.append((batch[0][0], path))
        return output[0][1] if len(output) == 1 else combine(output, level+1)

    return combine([(i, source) for i in range(len(shots))], 0)
