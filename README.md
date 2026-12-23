# Make a climbing edit

In Terminal, open the `climbing-edit` folder and run the editor with one raw movie. You can type the command up to the movie path and drag your file from Finder into Terminal.

```sh
python3 apply_review.py "/path/to/your-footage.mov"
```

After analysis, a local browser page opens with up to eight numbered climbing moments. Play the muted clips, click **Add to intro** in the order you want, then use the arrows to rearrange them. Click **Use this order** or **Skip intro**. Return to Terminal for the music, color, and noise prompts.

You can also type the numbers in Terminal, such as `03,06,04`, or press Return to skip. Closing the browser tab leaves the Terminal prompt active. The previews stay on your Mac.

The editor aims for a six-second intro. It takes a short section around the main move in each selected clip and eases back to the original opening. The full climb keeps its original edits. Music runs continuously across the intro and the climb.

1. Drag in a music file or press Return for camera audio only. The editor sets background music to −24 LUFS by default and lowers it further under voices. This also applies to `--music`.
2. Enter `y` for a subtle warm filter. The default keeps the original colors.
3. Press Return to reduce wind and steady noise, or enter `n` to skip cleanup.

For a new video with no prompts, run `python3 apply_review.py "/path/to/your-footage.mov" --no-intro --no-music --no-grade --denoise`. Replace `--denoise` with `--no-denoise` to disable cleanup.

The export and its cut list appear next to the footage as `your-footage - auto edit.mp4` and `your-footage - auto edit.json`.

For a fresh analysis of footage that already has an edit, use a new output name. Supply your own local song with `--music` or choose `--no-music`.

```sh
python3 apply_review.py "/path/to/your-footage.mov" --output "/path/to/second edit.mp4" --music "/path/to/music.mp3" --no-grade
```

## Review the intro again

The editor looks for reaches, changes of stance, high steps, rapid drops and other movement in retained climbing shots. It numbers the suggestions by time in the raw movie. Labels are estimates from body tracking, so check the clips themselves. If no clear moves are found, the original opening stays in place.

The JSON plan stores numbered previews as source times and crops in `intro.moments` and your playback order in `intro.order`. The first moment is 1. A saved plan reuses its order unless you change it. To review the same moments again without rerunning analysis, use a new output name.

```sh
python3 apply_review.py --use-plan "/path/to/your-footage - auto edit.json" --choose-intro --output "/path/to/another intro.mp4"
```

- `--no-intro` skips the picker and starts with the original opening.
- `--intro-order 3,6,4` uses those numbers in that order without opening the picker. Each number can be used once.
- `--plan-only` saves suggestions without prompting or exporting. Add `--choose-intro` to pick the intro while making the plan.
- In a noninteractive run, a new movie defaults to no intro. A saved plan keeps its choices. Older plans without suggestions work as before. Analyze the raw movie again to generate suggestions for those plans.

When changing an intro with `--use-plan`, use a new output name to save a separate JSON plan beside the new export. The original plan stays unchanged.

## Choose the cuts

**Classic cuts with smooth transitions are the default** for raw movies. Classic joins movements separated by up to four inactive seconds, trims repeated attempts, and keeps immediate catches. Both editing modes then check for rests within shots, protect catches and adjust the cuts.

Use `--editing updated` to join pauses of up to twelve seconds, give more weight to changes in foot placement, and protect the approach to a new high point. Both modes use the same transition pass.

```sh
python3 apply_review.py "/path/to/your-footage.mov" --editing updated --output "/path/to/alternate edit.mp4"
```

## Transitions

- **Opening.** The first climbing shot starts with the full wall for 1.25 seconds, then zooms gradually into the tracked framing by second seven. A shorter shot finishes the zoom earlier. Shots under five seconds and shots already framed wide skip the zoom.
- **Continuous movement.** The editor keeps a few seconds of preparation before takeoff. It bridges brief gaps on the same wall, including short losses of tracking while clipping. Classic mode also checks for foot and hand movements near a cut before trimming.
- **Rests.** The editor looks for planted feet, steady hips and a hand on the same hold. This helps it shorten shake-outs within an otherwise active sequence. It checks hands, feet, hips, shoulders and head, then compares movement over 0.4 seconds at ten samples per second. A wider comparison also checks for jumps elsewhere in the frame, including the belayer. If a tracked pause of up to eight seconds has no close match, the editor can keep it. This helps preserve clips and reaches. Review the cut list when a hand is hidden or people cross the frame.
- **Motion across a cut.** Consecutive shots on the same wall share a camera path. Close matches cut directly. For small differences, the renderer aligns frames from both sides with optical flow for about 0.3 or 0.47 seconds. Both views use the same moving crop. This takes extra rendering time near cuts and leaves the total frame count unchanged. Large mismatches across long breaks use a direct cut.
- **Falls.** A rapid drop followed by a sustained hang keeps the approach, fall, catch and first swing. The editor skips the middle of the hang until it detects a new grip, progress or a change in tracking. It keeps the first move back up even when it resembles an earlier attempt. Check the cut list if someone is working moves at the same height.
- **Return.** The camera eases back to a wide view for a continuous landing when the preceding shot has room. After a gap, a 0.4-second dissolve introduces the return.
- **Sound.** Camera audio crossfades over one second at motion transitions and 0.8 seconds at other gaps, using extra sound from both sides of the cut to keep reactions in sync. Short clips and small gaps can shorten the blend. Music runs over the finished timeline.

For the previous behavior, add `--no-transitions` when analyzing a raw movie. This skips the camera zooms, the additional rest and catch checks, and the cut and audio transitions. It works with either editing mode.

## Camera and sound in both modes

- Both modes use the current pose detector. A second, closer search around recent poses helps recover small climbers high on a wall. The modes use different rules to match detections across gaps, so classic cuts can differ from exports made with an older detector.
- Automatic crops vary by shot, up to 2×. The editor holds the frame steady while there is room to move, pans smoothly to leave space for the next moves and goes wide when uncertain. Subpixel pans use Core Image via `SmoothPan.swift`. A source that cuts off the top of the wall will still cut off those moves.
- The editor lowers the camera sound, raises it gently around likely reactions, and gives ground conversations more volume. A supplied song runs continuously across cuts and ducks under voices. Background voices can still be audible, particularly when they overlap a reaction.

Noise reduction defaults to on for raw footage, saved plans and reviewed cuts. It defaults to off for `--mix-existing`. The `--denoise` and `--no-denoise` flags skip the noise prompt. The editor eases off when speech or a brief sound rises above the background. It prints the duration of detected noise and bypasses clean audio. Music is mixed afterward. Use `--no-denoise` to skip noise reduction. The volume adjustments and fades still apply.

The cut list uses seconds on the **raw movie’s timeline**. It lists each retained shot, why it was selected, its crop, and the omitted intervals. Ground shots include recognized dialogue when available. A repeat with subtle new footwork or a nearby conversation can be difficult to distinguish. The cut list lets you change those decisions.

## Review or adjust a cut

To generate just the cut list, add `--plan-only` to the original command. To make a revised export, edit the plan’s `shots` list and run it again under a new output name.

```sh
python3 apply_review.py --use-plan "/path/to/your-footage - auto edit.json" --output "/path/to/revised edit.mp4"
```

Reusing a saved plan preserves its timing, zoom and transitions. Older plans keep their original cuts. The `editing` and `transitions` fields record how a plan was made. Each incoming shot's optional `transition` entry controls its join, with `video` and `audio` durations in seconds. If you remove a shot, check the join on the following shot and remove the entry if it becomes the first shot. To regenerate cuts and framing, run the raw movie again with a new output name. Pass your music choice again on export.

A new matched cut may include `"motion": 0.3` in the incoming shot’s `transition`. This is the total interpolation time in seconds. Use 0 to 0.6 and keep `"video": 0` for a match. If fingers or a rope look doubled, try moving the cut to a quieter moment or remove `motion` to use the same timing with a direct cut. Plans without `motion` keep their original rendering behavior.

The optional `zoom_in` and `zoom_out` pairs give the start and end times in seconds from the start of that shot. For example, `"zoom_in": [1.25, 7]` holds the full view for 1.25 seconds before easing in. Remove the pair to keep the tracked framing throughout. Older plans without these fields render as before.

You can remove an entire shot by deleting its entry. Keep shots in chronological order. Each `centers` entry gives seconds from the start of that shot and the normalized horizontal and vertical center. If you change the duration, keep all keys within the new length. One key holds the camera still. Optional `reactions` pairs use absolute seconds on the original movie’s timeline. For an original wide shot, set `crop_fraction` to `1` and `centers` to `[[0, 0.5, 0.5]]`.

If two people climb at once, identify yourself with a point on your torso. For example, `--subject 0:12,0.65,0.40` selects the person 65% across and 40% down the upright frame at 12 seconds. Use a new `--output` name when repeating an analysis.

To clean the camera audio in a previously exported edit, run the editor with `--mix-existing` and `--denoise`.

```sh
python3 apply_review.py --mix-existing "/path/to/finished-edit.mp4" --denoise --no-music --no-grade
```

This processes the existing soundtrack. If it already includes music, use the version with camera audio and supply the music separately to keep the score intact. Voices from bystanders and noise that overlaps speech can remain audible.

## Local requirements

Use macOS with Python 3.9 or newer, Apple’s Command Line Tools (Swift and C), and FFmpeg and FFprobe. The script can also use those binaries from an installed copy of CapCut. Keep the files in this folder together. Running an edit requires temporary space alongside the output for the retained shots, a working copy of the audio, and the export.

Pose and sound analysis run on the Mac. On macOS 26 with a matching Swift toolchain and an installed Apple speech model, the script also uses the on-device transcript to identify route discussion and reactions. The default language is US English. Set another locale with `--language fr-FR`, for example. The route and reaction vocabulary is English. Both modes can bring up laughter within a retained shot even without a transcript.

Run `python3 -m unittest -v` from this folder for the synthetic tracking, camera, cutting and audio checks.
