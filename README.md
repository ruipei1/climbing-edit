# Make a climbing edit

In Terminal, open the `climbing-edit` folder and run the editor with one raw movie. You can type the command up to the movie path and drag your file from Finder into Terminal.

```sh
python3 apply_review.py "/path/to/your-footage.mov"
```

The script asks for a background music file and whether to apply the subtle warm filter. Press Return at either prompt to skip that option. If you choose music, the script reduces its volume under voices. The export and its cut list appear next to the footage as `your-footage - auto edit.mp4` and `your-footage - auto edit.json`.

Raw footage, saved plans and reviewed cuts get automatic audio cleanup during export. The editor detects low wind rumble and sustained broadband noise such as hiss. It reduces the affected frequencies and eases off when speech or a brief sound rises above the background. It prints the duration of detected noise and bypasses clean audio. Music you add is mixed afterward. Add `--no-denoise` to keep the untreated camera sound.

The editor follows the person whose movements look most like climbing. It compares body position and hand and foot movement to trim rests, and compares sequences on the same part of the wall to trim repeated attempts. It allows room for reaches and falls in the moving crop. When tracking becomes unreliable, it widens the frame. Ground conversations stay wide.

The cut list uses seconds on the **raw movie’s timeline**. It lists each retained shot, why it was selected, its crop, and the omitted intervals. Ground shots include recognized dialogue when available. A repeat with subtle new footwork or a nearby conversation can be difficult to distinguish. The cut list lets you change those decisions.

## Review or adjust a cut

To generate just the cut list, add `--plan-only` to the original command. To make a revised export, edit the plan’s `shots` list and run it again under a new output name.

```sh
python3 apply_review.py --use-plan "/path/to/your-footage - auto edit.json" --output "/path/to/revised edit.mp4"
```

You can remove an entire shot by deleting its entry. Keep shots in chronological order. If you change its duration, the `centers` keyframe times must fit within the new length. For an original wide shot, set `crop_fraction` to `1` and `centers` to `[[0, 0.5, 0.5]]`.

If two people climb at once, identify yourself with a point on your torso. For example, `--subject 0:12,0.65,0.40` selects the person 65% across and 40% down the upright frame at 12 seconds. Use a new `--output` name when repeating an analysis.

To clean the camera audio in a previously exported edit, run the editor with `--mix-existing` and `--denoise`.

```sh
python3 apply_review.py --mix-existing "/path/to/finished-edit.mp4" --denoise --no-music --no-grade
```

This processes the existing soundtrack. If it already includes music, use the version with camera audio and supply the music separately to keep the score intact. Voices from bystanders and noise that overlaps speech can remain audible.

## Local requirements

Use macOS with Python 3.9 or newer, Apple’s Command Line Tools (Swift and C), and FFmpeg and FFprobe. The script can also use those binaries from an installed copy of CapCut. Keep the files in this folder together. Running an edit requires temporary space alongside the output for the retained shots, a working copy of the audio, and the export.

Pose and sound analysis run on the Mac. On macOS 26 with a matching Swift toolchain and an installed Apple speech model, the script also uses the on-device transcript to identify route discussion and reactions. The default language is US English. Set another locale with `--language fr-FR`, for example. When a transcript is unavailable, it uses audible speech and laughter during ground footage. These cues can include bystanders.
