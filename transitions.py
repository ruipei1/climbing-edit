"""Choose cuts around a rest and keep the picture and ambient sound on one timeline."""
from dataclasses import dataclass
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
            # Penalize missing landmarks, a zoom change and extending the rest.
            cost = (hips + screen + statistics.mean(limbs) + 0.12*scale
                    + 0.04*(4-len(limbs)) + 0.018*(abs(times[i]-end)+abs(times[j]-start))
                    + 0.10*(max(0, end-times[i])+max(0, times[j]-start)))
            candidate = (cost, i, j)
            if best is None or candidate < best:
                best = candidate
    return best[1:] if best else None


def refine_match(read_frames, track, times, pair, aspect, end, start):
    """Compare small luminance crops around the two poses at 10 Hz."""
    i, j = pair
    p, q = track[i], track[j]
    x, y = ((a+b)/2 for a, b in zip(p["xy"], q["xy"]))
    fraction = min(1, 1.5*max(p["size"], q["size"]))
    center = [min(1-fraction/2, max(fraction/2, a)) for a in (x, y)]

    def samples(t, lower, upper):
        first = max(0, lower, t-0.5)
        count = math.floor((min(upper, t+0.5)-first)*10)
        if count <= 0:
            return []
        pictures = read_frames(first, fraction, center, count)
        return [(first+k/10, image) for k, image in enumerate(pictures)]

    try:
        left = samples(times[i], min(times[i], end), end+4.5)
        right = samples(times[j], start-4.5, max(times[j]+0.1, start))
    except subprocess.CalledProcessError:
        # A phone recording can have a gap at a candidate timestamp.
        return times[i], times[j]
    # Keep the fine adjustment from undoing the trim made by the pose pass.
    minimum = max(1, (start-end)*0.65)
    best = min(((sum(abs(u-v) for u, v in zip(a, b)), t, s)
                for t, a in left for s, b in right if s-t >= minimum), default=None)
    return best[1:] if best else (times[i], times[j])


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
        if prev[2] == shot[2] == "climb":
            pair = match_rest(track, scenes, times, end, start, aspect)
            if pair:
                a, b = (refine(track, times, pair, aspect, end, start) if refine
                        else (times[pair[0]], times[pair[1]]))
                if a-prev[0] >= 1 and shot[1]-b >= 1 and b-a >= 1:
                    prev[1], shot[0] = a, b
                    kind = "match"
        elif prev[2] == "climb" and shot[2] == "landing":
            kind = "dissolve"
        joins[k] = dict(type=kind, audio=0.8, video=0.4 if kind == "dissolve" else 0)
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
            if gap > 0.001 and join:
                # Neither handle can consume more than half of a very short shot.
                limit = min(prev.frames, frames)//2
                overlap = min(round(join["video"]*rate), limit)
                start -= overlap
                # Borrow ambience on both sides of the gap. Only the picture
                # dissolve shortens the edit. A match cut loses no frames.
                crossfade = round(48000*min(join["audio"], gap+overlap/rate,
                                              min(prev.frames, frames)/rate))
        result.append(Timing(start, frames, overlap, crossfade))
    return result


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
                    if not i or (not clock.crossfade and shot["start"]-shots[i-1]["end"] > 0.001):
                        chain.append(f"afade=t=in:ns={fade}")
                    if i+1 == len(shots) or (not timing[i+1].crossfade and
                                             shots[i+1]["start"]-shot["end"] > 0.001):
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
