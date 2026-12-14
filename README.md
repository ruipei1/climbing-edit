# Make a climbing edit

In Terminal, open the `climbing-edit` folder and run the editor with one raw movie. You can type the command up to the movie path and drag your file from Finder into Terminal.

```sh
python3 apply_review.py "/path/to/your-footage.mov"
```

The script asks for a background music file and whether to apply the subtle warm filter. Press Return at either prompt to skip that option. If you choose music, the script reduces its volume under voices. The export and its cut list appear next to the footage as `your-footage - auto edit.mp4` and `your-footage - auto edit.json`.

For a fresh analysis of footage that already has an edit, use a new output name. Supply your own local song with `--music` or choose `--no-music`.

```sh
python3 apply_review.py "/path/to/your-footage.mov" --output "/path/to/second edit.mp4" --music "/path/to/music.mp3" --no-grade
```

## Choose the cuts

**Classic cuts are the default** for raw movies. Classic joins movements separated by up to four inactive seconds, trims repeated attempts, and keeps immediate catches. It can include a ground conversation based on voices or laughter alone. It can skip a slow setup or the descent back to the floor.

Use `--editing updated` to join pauses of up to twelve seconds, give more weight to changes in foot placement, and look for a high point and a landing. This mode uses stricter checks when the climber disappears and requires a recognized route or reaction phrase for a standalone conversation. It can start a long ascent with a brief view of the full wall.

```sh
python3 apply_review.py "/path/to/your-footage.mov" --editing updated --output "/path/to/alternate edit.mp4"
```

## Camera and sound in both modes

- Both modes use the current pose detector. A second, closer search around recent poses helps recover small climbers high on a wall. The modes use different rules to match detections across gaps, so classic cuts can differ from exports made with an older detector.
- Automatic crops vary by shot, up to 2×. The editor holds the frame steady while there is room to move, pans smoothly to leave space for the next moves and goes wide when uncertain. Subpixel pans use Core Image via `SmoothPan.swift`. A source that cuts off the top of the wall will still cut off those moves.
- The editor lowers the camera sound, raises it gently around likely reactions, and gives ground conversations more volume. A supplied song runs continuously across cuts and ducks under voices. Background voices can still be audible, particularly when they overlap a reaction.

Raw footage, saved plans and reviewed cuts get automatic wind and steady noise reduction during export. The editor eases off when speech or a brief sound rises above the background. It prints the duration of detected noise and bypasses clean audio. Music is mixed afterward. Use `--no-denoise` to skip noise reduction. The volume adjustments and fades still apply.

The cut list uses seconds on the **raw movie’s timeline**. It lists each retained shot, why it was selected, its crop, and the omitted intervals. Ground shots include recognized dialogue when available. A repeat with subtle new footwork or a nearby conversation can be difficult to distinguish. The cut list lets you change those decisions.

## Review or adjust a cut

To generate just the cut list, add `--plan-only` to the original command. To make a revised export, edit the plan’s `shots` list and run it again under a new output name.

```sh
python3 apply_review.py --use-plan "/path/to/your-footage - auto edit.json" --output "/path/to/revised edit.mp4"
```

Reusing a saved plan preserves its original timing and zoom, including any old framing mistakes. The `editing` field records which rules created the plan. To change modes or regenerate framing, run the raw movie again with a new output name. Pass your music choice again on export.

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
