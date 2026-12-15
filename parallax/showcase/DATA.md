# Parallax showcase: data contract

The public site (parallax.team2102.org) does no processing. `scripts/publish_showcase.py`
runs on the machine that has the replays, builds the files below and writes them to
object storage (an S3 bucket in production, a local folder in development). The site
server (`showcase/app.py`) only reads them. Nothing on the site accepts uploads.

All keys are relative to the storage root.

```
site/index.json                              every published event + site totals
site/field/<year>.jpg                        top-down field image for that season
site/events/<event>/event.json               one event: matches, team table, leaders, maps
site/events/<event>/teams/<team>.json        one team at one event
site/events/<event>/matches/<match_key>.json one match: lineup, phases, robot paths, shots
site/teams/<team>.json                       one team across every published event
media/<event>/<match_key>/hud.mp4            replay video (H.264, faststart), optional
media/<event>/<match_key>/thumb.jpg          its poster frame, optional
media/<event>/teams/<team>/photo<N>.jpg      robot photos (square crops of the broadcast), optional
media/<event>/teams/<team>/clip_<kind>.mp4   highlight clips, with clip_<kind>.jpg posters, optional
```

The server maps them to URLs:

```
GET /data/<path>    ->  site/<path>     (JSON and the field image; cached, ETag)
GET /media/<path>   ->  media/<path>    (local: file with Range; S3: 302 to a presigned URL)
GET /download/events/<event>/matches/<match_key>.json
                    ->  site/events/<event>/matches/<match_key>.json, as an attachment
GET /download/events/<event>.json
                    ->  the whole event in one file (see "Downloads")
```

So the frontend fetches `/data/index.json`, `/data/events/2026cur/event.json`,
`/data/events/2026cur/matches/2026cur_qm8.json`, and plays
`/media/2026cur/2026cur_qm8/hud.mp4`.

Every JSON file carries `"schema"` and `"version": 1`. Numbers are rounded (positions
2 decimals, rates 2-3). A missing value is `null`, never 0. Field positions are WPILib
metres (`x` 0..16.541 from the blue wall toward red, `y` 0..8.069) unless a block says
`"perspective": "alliance"` (own wall at x = 0, both alliances folded onto one half).

## site/index.json

```jsonc
{
  "schema": "parallax.showcase.index", "version": 1,
  "generated_at": "2026-12-07T01:00:00+00:00",
  "totals": {"events": 1, "matches": 136, "teams": 74, "videos": 4,
             "robot_hours_tracked": 26.1,     // tracked robot-seconds (named or not) / 3600
             // "teams" = distinct team numbers over all published events
             "shots_counted": 81234},         // null when no event has shooting data
  "reel_youtube_key": "ZpAQoMeAiNk",          // or null; set with --reel-youtube
  "home_match": {"event_key": "2026cur", "match_key": "2026cur_f1m1"},  // or null; set with --home-match, kept across publishes
  "events": [
    {"event_key": "2026cur", "name": "Curie Division", "year": 2026,
     "city": "Houston, TX", "start_date": "2026-04-29", "end_date": "2026-05-02",  // null if unknown
     "n_matches": 136, "n_teams": 74, "n_videos": 4,
     "published_at": "2026-12-07T01:00:00+00:00",
     "featured_match": "2026cur_f1m1"}       // a match that has a video, or null
  ]
}
```

`events` is newest `start_date` first (then `published_at`). Publishing one event
rewrites only that event's entry and the totals. The home page plays `home_match`,
and falls back to the first event's `featured_match` when it is null or its event is gone.

## site/events/<event>/event.json

```jsonc
{
  "schema": "parallax.showcase.event", "version": 1,
  "event_key": "2026cur", "name": "Curie Division", "year": 2026,
  "city": null, "start_date": null, "end_date": null,
  "generated_at": "...",
  "field": {"image": "field/2026.jpg", "image_size": [1951, 792],
            "field_top_left_px": [262.0, 47.5], "field_bottom_right_px": [1689.0, 744.5],
            "field_m": [16.541, 8.069]},
  "stats": {"n_matches": 136, "n_teams": 74, "n_videos": 4,
            "robot_hours_tracked": 26.1,
            "labelled_frac": 0.71,           // share of on-field robot time with a team number
            "shots_counted": 81234},
  "matches": [                               // play order: qm, then playoff levels
    {"match_key": "2026cur_qm8", "label": "Qual 8", "comp_level": "qm",   // "Playoff 11", "Final 1"
     "set_number": 1, "match_number": 8,
     "red": [6497, 2724, 2637], "blue": [3128, 6773, 9066],
     "youtube_key": "Pialfz0joK8",           // the source broadcast, or null
     "video": "2026cur/2026cur_qm8/hud.mp4", // under /media/, or null
     "thumb": "2026cur/2026cur_qm8/thumb.jpg",
     "labelled_frac": 0.74}
  ],
  "teams": [                                 // sorted by team_number
    {"team_number": 254, "n_matches": 14,
     "coverage": 0.74,                       // tracked share of match time
     "avg_speed_mps": 1.21, "max_sustained_mps": 3.3, "moving_frac": 0.58,
     "cycles_per_min": 2.3,
     "opp_side_frac": 0.03,
     "points_per_match": 266.0, "shots_per_match": 210.5,
     "peak_fire_rate_bps": 37.0, "role_profile": "scorer",
     "intake_balls_per_match": 181.0,
     "low_data": false,
     "archetype": {                          // 2026 only; null when the team has no data
       "height_class": "trench",             // "trench" | "bump" | null (undecided)
       "height_in": 22.7,                    // measured from the video, approximate; null if not measured
       "height_range_in": null,              // [low, high] when the scale for tall robots rests on an estimate
       "crossings": 132, "trench_crossings": 57, "bump_crossings": 69,   // barrier crossings; null if none seen
       "shooter": "drum",                    // "drum" | "turret" (any single-file shooter) | null (not clear)
       "side_by_side_rel": 2.08}}            // balls flying side by side, x the event's typical robot
  ],
  "leaders": [                               // one board per stat that exists for the season
    {"key": "peak_fire_rate_bps", "title": "Peak fire rate", "unit": "balls/s",
     "blurb": "Most balls launched inside one second, reached at least five times.",
     "top": [{"team_number": 254, "value": 37.0}]}        // top 8, low_data teams left out
  ],
  "maps": {                                  // event-wide, alliance perspective; null pre-2026
    "perspective": "alliance",
    "grid": {"cell_m": 0.5, "nx": 34, "ny": 17},
    "shoot_cells": [[ix, iy, value]],        // sparse; value = share of the max cell, 0..1
    "pass_cells": [[ix, iy, value]]
  },
  "archetypes": {                            // counts over teams[]; null when the metric did not run
    "height_class": {"trench": 63, "bump": 10, "unknown": 1},
    "shooter": {"drum": 22, "turret": 10, "unclear": 42},
    "trench_clearance_in": 22.25,
    "heights_measured": true,                // false: classes come from paths only
    "height_estimate": {"team_number": 3128, "inches": 29.0}   // the estimate behind the ranges, or null
  }
}
```

Archetypes come from the tracking alone: `height_class` from which way a robot
crosses between zones (under the trench or over the bump) and, when it rarely
crosses, from its measured height; `shooter` from whether its balls fly side by
side. `shooter` is null whenever the pattern is not clear, which is about half the
teams. Scout labels and pit-scouting answers are never published.
`publish_showcase.py <event> --archetypes-only` refreshes just these fields on an
event that is already published (event.json and the team files; no match files,
videos or renders).

Boards, in this order when the data exists: `points_per_match` ("HUB points per
match", pts), `peak_fire_rate_bps`, `avg_speed_mps` ("Average speed", m/s),
`cycles_per_min` ("Cycles per minute"), `opp_side_frac` ("Time on the opponent's
side", %), `intake_balls_per_match` ("Fuel collected per match", balls).
Values are in the team row's own units: `opp_side_frac` is a 0..1 fraction (show it
as %). A board exists only when its metric ran for the event and has a value.
Analysed matches only: a match the pipeline could not clock is left out of
`matches` (and of every count).

## site/events/<event>/teams/<team>.json

```jsonc
{
  "schema": "parallax.showcase.team", "version": 1,
  "event_key": "2026cur", "team_number": 254, "generated_at": "...",
  "summary": { /* the same row as event.json teams[] */ },
  "ranks": {"points_per_match": 1, "peak_fire_rate_bps": 1, "avg_speed_mps": 12,
            "cycles_per_min": 9, "opp_side_frac": 61, "intake_balls_per_match": 4},  // of n_ranked
                                             // rank 1 = highest; null = low data / no value
  "n_ranked": 74,
  "matches": [                               // play order
    {"match_key": "2026cur_qm8", "label": "Qual 8", "alliance": "red", "station": 1,
     "tracked_s": 126.1, "avg_speed_mps": 1.3, "cycles": 5, "opp_side_s": 2.1,
     "points": 135.1, "shots": 128, "has_video": true}
  ],
  "auto": {                                  // null when the team has no auto path
    "perspective": "alliance",
    "clusters": [{"id": 0, "n": 6}],         // repeated routines, biggest first
    "paths": [{"match_key": "2026cur_qm8", "label": "Qual 8", "cluster": 0,   // cluster null = one-off
               "points": [[t, x, y]]}]       // t = seconds since auto start
  },
  "heat": {                                  // null pre-2026
    "perspective": "alliance",
    "grid": {"cell_m": 0.5, "nx": 34, "ny": 17},
    "buckets": {"auto": [[ix, iy, value]], "transition": [], "active": [], "inactive": [],
                "endgame": []}
  },                                         // value = seconds; sparse
  "shooting": {                              // null when no shooting data
    "perspective": "alliance",
    "grid": {"cell_m": 0.5, "nx": 34, "ny": 17},
    "hub_pos": [4.62, 4.03],
    "shoot_cells": [[ix, iy, value]], "pass_cells": [[ix, iy, value]],   // value = share of the max cell
    "dist_bins_m": [0, 1, 2, 3, 4, 5, 6, 7],  // lower edge of each bin (m); the last bin is open-ended
    "shoot_dist_hist": [0, 3, 40, 51, 9, 1, 0, 0]
  },
  "facts": [                                 // what the tracking says about the robot, one sentence each;
                                             // [] when nothing is known. Show label + text as given
    {"key": "build", "label": "Build",       // build | shooter | scoring | fire_rate | range | intake |
                                             // driving | cycles | far_side | auto | best_match
     "text": "A low robot: 57 of its 132 barrier crossings went under the trench, and it measures about 22 in tall."}
  ],
  "photos": [                                // two to five, one per view of the robot; [] when fewer than two are usable
    {"url": "2026cur/teams/254/photo1.jpg?v=3f2a9c01be",   // under /media/, versioned like every media ref
     "width": 480, "height": 480,
     "match_key": "2026cur_qm8", "label": "Qual 8", "alliance": "red",   // bumper colour in that match
     "frame": 4296,                          // source-video frame the crop was cut from
     "camera": "main"}                       // main | corner_left | corner_right; missing = main
  ],
  "highlights": [                            // [] when no moment had the robot on screen; at most 3,
                                             // each 15 s at most (9 s as built)
    {"kind": "volley",                       // volley | pass | sprint | crossing | auto
     "title": "Biggest volley",
     "caption": "21 balls shot in 3 s from 2.6 m out. Qual 8.",
     "match_key": "2026cur_qm8", "label": "Qual 8",
     "url": "2026cur/teams/254/clip_volley.mp4?v=8ed1808f52",
     "poster": "2026cur/teams/254/clip_volley.jpg?v=61d5ffd5f0",      // or null
     "width": 960, "height": 540, "fps": 30.0, "duration_s": 5.33,
     "start_frame": 9366, "end_frame": 9684,                         // source-video frames
     "stats": {"balls": 21, "duration_s": 3.0, "distance_m": 2.6},   // what the caption was written from
     "rank": 2, "ranked": 74}                // where the team's best of this kind ranks among the event's
                                             // teams that have one; null when the clip is not that best
  ]
}
```

### Facts, photos and highlights

All three come from the tracking and the broadcast video alone
(`scripts/showcase_teams.py`); scout labels, pit answers, measured-height tables and
partner data are never read. A team file written before these existed has none of
the three keys: treat a missing key as `[]`.

`facts` are written from the numbers in the same team file, so the text and the
stats on the page cannot disagree. They are rewritten on every publish.

`photos` are 480 px square crops of the broadcast around one of the tracker's
robot boxes, two to five per team, one per view. The broadcast is a composite:
a high main camera on top and low corner cameras underneath. The views are the
main camera with the robot in the left, middle and right third of the picture
(the camera looks at a different side of the robot in each; two main-camera
photos are also at least 18% of the picture's width apart) and each corner
camera (side-on, at field level). `camera` says which. An event without
tracked corner cameras gives at most three.

A frame is used only where the slot's label came from a digit read with a high
score, no other robot box was within a few pixels and the robot was slow. No
photo is taken within 1.5 s of the box leaping or changing shape between two
analysed frames, since a box that does that was parked on something else
(field equipment, usually) on one side of the leap. A corner frame is skipped
when its crop would take in a broadcast overlay. Each view gives its best frame
(largest and sharpest). A stock person detector (COCO weights) looks at every
candidate's crop: a frame with a person in front of the robot, typically a
referee at the near wall, is a last resort, as is a frame far worse than the
camera's best and a second frame of the same view; those are used only when
the team would otherwise have fewer than two photos. On an interlaced
broadcast a moving robot tears into comb teeth: such frames rank low, and one
that is still picked is cut from a single field. A wrong label can still put a
neighbour in a photo, and a pole or rail can still stand in front of the robot.

`highlights` are 30 fps clips with a fixed crop and no audio, cut from the
broadcast. The robot's tracker box is drawn as white corner brackets with its
number; `volley` and `pass` clips also draw the balls the ball tracker credited to
the team (gold = shot, pale blue = pass). `kind` is: `volley` / `pass` the volley
with the most balls counted, `sprint` the fastest two seconds of driving,
`crossing` a barrier crossing in the lane that names the build (`stats.lane` is
`trench` or `bump`), `auto` the start of the most-used auto routine. A moment is
used only when the robot's box is on screen for most of it and the label does not
hop to another robot inside it. A team gets its three most notable kinds, one clip
each: the kind that is its main job first (`volley`, or `pass` for a feeder), then
the kinds in which its best moment ranks highest among the event's teams. `rank` /
`ranked` give that rank; the caption states it for the top ten (not for `auto`). `stats` by kind: volley/pass `balls`,
`duration_s`, `distance_m`; sprint `speed_mps`, `distance_m`, `duration_s`;
crossing `lane`, `duration_s`; auto `routine_n`, `autos`, `clip_s`.

`publish_showcase.py <event> --teams-only` builds photos and highlights for an
event that is already published (team files and `media/<event>/teams/` only; no
match file, HUD video or render). A full publish keeps the photos and highlights a
team file already has; `--team-media` rebuilds them in the same run. Re-run
`--teams-only` after an event is re-analysed.

## site/teams/<team>.json

One team across every published event, for the "Across events" part of its page.
Rewritten for every team at the end of every publish (and after `--unpublish`), from
the event and team files in storage.

```jsonc
{
  "schema": "parallax.showcase.team_index", "version": 1,
  "team_number": 254, "generated_at": "...",
  "events": [                                // oldest start_date first; one entry even for a single event
    {"event_key": "2026cascmp", "name": "...", "year": 2026,
     "start_date": "2026-04-09", "end_date": "2026-04-12",
     "summary": { /* the same row as that event's teams[] */ },
     "ranks": {"points_per_match": 1}, "n_ranked": 60,      // as in that event's team file
     "matches": [{"match_key": "2026cascmp_qm10", "label": "Qual 10", "points": 155.7, "shots": 156,
                  "avg_speed_mps": 0.9, "cycles": 3, "tracked_s": 88.0}]}   // play order
  ],
  "notes": ["Read as a multi-ball (drum-style) shooter at both events."]
                                             // how the build / shooter read across events; [] with one event
}
```

Numbers are per event and are not adjusted for how much of each broadcast could be
tracked: show `summary.coverage` next to any comparison.

## site/events/<event>/matches/<match_key>.json

```jsonc
{
  "schema": "parallax.showcase.match", "version": 1,
  "event_key": "2026cur", "match_key": "2026cur_qm8", "label": "Qual 8", "generated_at": "...",
  "alliances": {"red": [6497, 2724, 2637], "blue": [3128, 6773, 9066]},
  "source": {"fps": 60.0, "youtube_key": "Pialfz0joK8",
             "youtube_start_s": 6},          // where the match starts in the broadcast upload
  "video": {                                 // null when no replay video is published
    "url": "2026cur/2026cur_qm8/hud.mp4", "thumb": "2026cur/2026cur_qm8/thumb.jpg",
    "fps": 10.0, "n_frames": 1707, "duration_s": 170.7, "width": 1280, "height": 714,
    "step": 6,                               // source frames per video frame inside a run
    "sync": [[0, 270], [412, 2766]],         // [video frame index, source frame] at each run start
    "replay_id": "2f462fcc-...",             // the replay the video was cut from (publisher bookkeeping)
    "rendered_at": "2026-12-06T17:02:11"     // when that replay's HUD was rendered (local time, no
                                             // zone). The publisher re-renders a HUD whose inputs
                                             // changed before publishing it, so this is normally the
                                             // latest render (an operator can opt out with
                                             // --no-rerender, which keeps an older video, warned)
  },
  "phases": [                                // source-video frames, in time order: auto, between,
                                             // teleop, and teleop's sub-phases (transition, shift1-4,
                                             // endgame) which carry "within": "teleop"
    {"phase": "auto", "start_frame": 373, "end_frame": 1575},
    {"phase": "transition", "start_frame": 1815, "end_frame": 2415, "within": "teleop"},
    {"phase": "shift1", "start_frame": 2415, "end_frame": 3945, "within": "teleop"}
  ],
  "frame_range": [270, 10530],               // first and last analysed source frame
  "labelled_frac": 0.74,
  "robots": [
    {"team_number": 6497, "alliance": "red", "station": 1,
     "seen_s": 126.1, "confirmed_share": 0.70,
     "frame": [750, 756, 762],               // source frames, ascending
     "x": [13.52, 13.50, 13.47], "y": [6.78, 6.78, 6.77],   // absolute WPILib metres
     "segments": [[0, 190], [191, 220]]}     // index ranges with no tracking gap inside
  ],
  "shots": [                                 // null when the season (or this match) has no
                                             // shooting data; [] when it has data but no volleys
    {"team_number": 6497,                    // null when the tracker never named that robot "alliance": "red", "kind": "shot",   // "shot" | "pass"
     "start_frame": 6315, "end_frame": 6480, "balls": 14,
     "pos": [13.47, 6.77], "target": [12.0, 4.03]}
  ]
}
```

### Lining the field map up with the replay video

The replay video has one frame per analysed frame, and the analysis sometimes skips
source frames, so video time is not a straight line in source time. For video time
`T`: `i = floor(T * video.fps)`; take the last `sync` entry `[i0, f0]` with `i0 <= i`;
the source frame is `f0 + (i - i0) * video.step`. A robot is drawn at that source
frame by interpolating inside its `segments`; between segments it is not drawn.
Without a video the same `frame` axis drives a scrubber at `source.fps`.

### Shots

One entry per shooting or passing volley the floor-fuel analysis found. `pos` is
the robot's mean position during the volley and `target` the point it aimed at
(absolute metres). `balls` is what ball tracking counted leaving the robot; it is
often 0 for short volleys it could not follow, and null when not measured. A
volley the analysis tied only to a tracker slot is credited to the team labelled
on that slot during the volley (or within 3 s of it), else `team_number` is null.

## Media

`hud.mp4` is the pipeline's HUD replay re-encoded for the web: H.264 high, 720 px
tall by default, `+faststart`, no audio, the original frame rate (so `sync` holds).
`thumb.jpg` is the replay's own thumbnail, 640 px wide.

Every media reference in the JSON (match `video.url`/`video.thumb`, event
`matches[].video`/`thumb`, explainer `base.url`/`base.poster` and
`media.url`/`poster`/`a`/`b`) carries a content version:
`2026cur/2026cur_qm8/hud.mp4?v=3f2a9c01be` (the first 10 hex digits of the file's
MD5). Treat a reference as opaque: append it to `/media/` as given, and never
parse its extension or put anything after it. The server ignores the query when
it picks the object. A request carrying `v` is answered with
`Cache-Control: public, max-age=31536000, immutable`; one without it gets
`public, max-age=300`. A republish that changes the bytes changes the URL, so a
cached copy is never stale. `/data/` references (explainer `data`) are not
versioned; they use the short cache and ETag.

## Downloads

The site offers the same published files as downloads; nothing in them is new.

`/download/events/<event>/matches/<match_key>.json` is the match file exactly as
`/data/` serves it, sent as `parallax_<match_key>.json`.

`/download/events/<event>.json` (sent as `parallax_<event>.json`) is assembled by
the server on request from the published files of that event:

```jsonc
{
  "schema": "parallax.showcase.event_export", "version": 1,
  "event_key": "2026cur",
  "contract": "https://github.com/Paradox2102/frc-vision-scorer/blob/main/showcase/DATA.md",
  "event":   { /* site/events/<event>/event.json */ },
  "teams":   [ /* site/events/<event>/teams/<team>.json, in event.teams[] order */ ],
  "matches": [ /* site/events/<event>/matches/<match_key>.json, in event.matches[] order */ ]
}
```

Team files carry their `facts`, `photos` and `highlights` (media references, not
the media). The team and match lists come from `event.json` itself; a listed file that is
missing is left out rather than failing the export. The wrapper carries no export
time, so the file (and its ETag) only changes when the event is republished; it is
cached for the same 60 s as `/data/`. Media references inside (`video.url`,
`thumb`, ...) are the same relative, versioned `/media/` references described
under "Media"; prefix them with the site origin + `/media/` to fetch them.

## What is never published

Events named on the command line are the only ones written. Simulated events made
with a partner team's simulator (`2026manta*`, `2026sonar*`) are refused unless
`--allow-partner-sim` is given.

## Explainer scenes (interactive overlays)

The "How it works" page mixes blog-style text with the graphics from the demo
reel, as scenes the reader can operate: turn overlays on and off, fade them, raise
a confidence threshold, blend between two calibration solves, wipe between the
camera picture and a derived picture. `scripts/showcase_explainer.py` builds them
from the reel's caches (no models are run) and writes:

```
site/explainer/manifest.json          the scenes, in page order
site/explainer/<name>.json            vector layer data, shared by one or more scenes
media/explainer/<file>                clips (H.264, faststart, no audio) and stills
```

The page works without them: a section whose scene is missing from the manifest
(or a manifest that 404s) falls back to its static picture.

### site/explainer/manifest.json

```jsonc
{
  "schema": "parallax.showcase.explainer", "version": 1,
  "generated_at": "...",
  "match": {"event_key": "2026cur", "match_key": "2026cur_f1m1", "label": "Final 1"},
  "scenes": [ /* scene objects, see below */ ]
}
```

Every scene has `"id"`, `"section"` (which part of the page it belongs to; one of
`calibration`, `detection`, `masks`, `depth`, `identity`, `fuel`; a section may
have more than one scene, shown in manifest order), `"title"`, `"caption"` (one or
two plain sentences, written by the exporter from what the data shows) and `"kind"`.

### kind "layers": vector overlays drawn in the browser

```jsonc
{
  "id": "detection", "section": "detection", "kind": "layers",
  "title": "What the detectors see", "caption": "...",
  "base": {"type": "video", "url": "explainer/main_59_103.mp4",   // under /media/
           "poster": "explainer/main_59_103.jpg",
           "width": 1280, "height": 482, "fps": 30.0, "n_frames": 1320,
           "source_frame0": 3864, "source_step": 2.0},   // source frame of video frame i = frame0 + i*step
  // or {"type": "image", "url": "explainer/calibration.jpg", "width": 1920, "height": 723,
  //     "source_frame": 4320}
  "data": "explainer/f1m1_layers.json",                  // under /data/
  "layers": [                                            // draw order, bottom first
    {"key": "robots", "title": "Robots", "colour": "#ffd166", "on": true},
    {"key": "bumpers", "title": "Bumpers", "colour": "alliance", "on": true},
    {"key": "fuel", "title": "Fuel in flight", "colour": "#f4f1bb", "on": false}
  ],
  "controls": [
    {"type": "opacity", "layer": "masks", "label": "Mask opacity", "value": 0.55},
    {"type": "threshold", "layers": ["robots", "bumpers"], "label": "Minimum confidence",
     "min": 0.35, "max": 1.0, "step": 0.01, "value": 0.35},
    {"type": "blend", "layer": "wireframe", "label": "Tags used",
     "from": "read4", "to": "all18", "value": 0}
  ]
}
```

Every layer gets its own on/off switch from `layers[]`; `controls[]` adds sliders.
`colour` is a CSS colour, or `"alliance"` (the item's own `"r"` / `"b"` picks the
site's red or blue).

### site/explainer/<name>.json (layer data)

```jsonc
{
  "schema": "parallax.showcase.layers", "version": 1,
  "coord_size": [1920, 723],            // every coordinate below is in this pixel space;
                                        // scale to the base media's drawn size
  "frames": [3864, 3868, 3872],         // source frame of each sample, ascending
  "layers": {
    "robots":  {"type": "boxes", "samples": [ [[x0, y0, x1, y1, conf, colour, label]] ]},
    "tags":    {"type": "quads", "samples": [ [[x1, y1, x2, y2, x3, y3, x4, y4, label]] ]},
    "masks":   {"type": "polys", "samples": [ [{"c": "b", "label": "6800", "p": [x, y, x, y]}] ]},
    "wireframe": {"type": "lines", "sets": [
        {"id": "read4", "title": "4 tags the detector decoded", "note": "19.2 px mean error",
         "lines": [[x, y, x, y]]},      // polylines
        {"id": "all18", "title": "All 18 tags, 14 located by template", "note": "0.6 px",
         "lines": [[x, y, x, y]]}]}     // same lines, same point counts as the other set
  }
}
```

* `samples[k]` belongs to `frames[k]`. At source frame `f` draw the last sample with
  `frames[k] <= f` (hold; do not interpolate), and nothing before `frames[0]`. A
  per-frame layer on an image base uses the sample at the image's `source_frame`.
* `boxes` items: `conf` is 0..1 or null (a `threshold` control hides items below it;
  null always shows), `colour` is `"r"`, `"b"` or null, `label` is a short string or null.
* `quads` items: four corners in drawing order, then a label or null.
* `polys` items: `c` as above, `label` or null, `p` a closed polygon.
* `lines` layers are not per frame. A `blend` control moves every point linearly from
  set `from` to set `to` (`value` 0..1) and shows the nearer set's `title` and `note`.

### kind "compare": two aligned pictures

```jsonc
{
  "id": "depth", "section": "depth", "kind": "compare",
  "title": "Camera to depth", "caption": "...",
  "mode": "wipe",                        // "wipe": a draggable divider; "fade": an opacity slider
  "labels": ["Camera", "Depth"],
  "media": {"type": "video", "url": "explainer/depth_stack.mp4", "poster": "explainer/depth_stack.jpg",
            "layout": "stacked",         // one file, picture A on top of picture B, same size each
            "width": 1280, "height": 482,          // of ONE picture; the file is height*2 tall
            "fps": 30.0, "n_frames": 300}
  // or {"type": "image", "a": "explainer/x_a.jpg", "b": "explainer/x_b.jpg", "width": .., "height": ..}
}
```

Stacking both pictures in one file keeps them frame-exact: the page draws the two
halves to a canvas and never has to sync two players.

## Accuracy numbers (site/accuracy.json)

Every accuracy figure on the "How it works" page, in prose or in a chart, is read
from this one file, so the text and the graphics cannot disagree and a pipeline
change is one command to refresh: `scripts/showcase_accuracy.py` (its docstring
has every definition and the replay-selection rule). The page draws its charts
from these numbers in the browser; it ships no pre-rendered chart images of them.
A figure that is `null` here is left out of the page, never guessed.

```
site/accuracy.json                     GET /data/accuracy.json
site/accuracy/<file>.png|jpg           GET /data/accuracy/<file>   (maps that are rendered offline)
```

```jsonc
{
  "schema": "parallax.showcase.accuracy", "version": 1,
  "generated_at": "...",
  "pipeline": {"commit": "c8af9521",   // newest main commit at/before the newest GT replay (replays record none)
               "as_of": "2026-12-05",  // newest ground-truth replay used
               "since": "2026-12-01"}, // replays made on/after this count as the current pipeline
  "ground_truth": {                    // pipeline vs hand-tracked matches (scripts/score_ground_truth.py)
    "n_matches": 4, "n_robots": 23, "n_events": 4, "n_seasons": 2,
    "runs_per_match": 2,               // newest N distinct default-config replays of each match, averaged
    "match_radius_m": 1.0, "grid_s": 0.25,
    "mean": {"tracked": 0.903, "right_team": 0.734, "no_team": 0.159, "wrong_team": 0.0103,
             "missed": 0.097, "misid_s": 8.41,          // misid_s: seconds a robot carried another team's name, per match
             "pos_err_med_m": 0.261, "pos_err_p90_m": 0.561},   // pooled over every matched sample of every run
    "matches": [
      {"match_key": "2026cur_qm8", "label": "Curie Qual 8", "year": 2026, "robots": 5,
       "replays": ["2f462fcc", "da282393"], "replay_dates": ["2026-12-05", "2026-12-04"],
       "score_shift_m": [0.0, 0.35],   // 0.35 = made before the output push existed, push applied when scoring
       "tracked": 0.864, "right_team": 0.654, "no_team": 0.196, "wrong_team": 0.0144, "missed": 0.136,
       "misid_s": 11.1, "pos_err_med_m": 0.305, "pos_err_p90_m": 0.649,
       "spread": {"right_team": [0.644, 0.663], "tracked": [0.862, 0.867],
                  "wrong_team": [0.012, 0.017]}}   // min, max over the runs
    ],
    "previous": {                      // the mid-November default runs, re-scored with today's scorer + push
      "as_of": "2026-11-18", "replay_dates": {"first": "2026-11-16", "last": "2026-11-18"},
      "note": "The mid-November default-config runs, re-scored with the current scorer ...",
      "mean": {"tracked": 0.888, "right_team": 0.766, "no_team": 0.114, "wrong_team": 0.0081,
               "missed": 0.112, "misid_s": 6.65, "pos_err_med_m": 0.286, "pos_err_p90_m": 0.588},
      "matches": {"2026cur_qm8": {"tracked": 0.839, "right_team": 0.687, "no_team": 0.142,
                                  "wrong_team": 0.0094, "missed": 0.161, "misid_s": 7.25,
                                  "pos_err_med_m": 0.327, "pos_err_p90_m": 0.656,
                                  "replays": ["9b8bbb8f", "485037fd"],
                                  "replay_dates": ["2026-11-17", "2026-11-18"]}},
      "blog": {"tracked": 0.86, "right_team": 0.75, "wrong_team": 0.011}}   // as published (older scorer); reference only
  },
  "runtime": {"gpu": "RTX 3090", "per_match_min": [14, 28], "median_min": 21.8,   // or null
              "n_runs": 8, "as_of": "2026-12-05",
              "source": "processing_sec of the ground-truth runs above"},
  "push_effect": {"push_m": 0.35, "n_samples": 23200,   // GT position error on the current runs, or null
                  "without": {"pos_err_med_m": 0.325, "pos_err_p90_m": 0.681},
                  "with": {"pos_err_med_m": 0.261, "pos_err_p90_m": 0.561}},
  "missed_where": {"n_samples": 25634, "n_missed": 2434,   // where the GT misses are, or null
                   "near_alliance_walls": {"within_m": 3.5, "share_of_time": 0.497, "share_of_misses": 0.635},
                   "corners": {"within_m": [3.5, 2.5], "share_of_time": 0.262, "share_of_misses": 0.48}},
  "events": [                          // whole events run straight from video, no manual fixes
    {"event_key": "2026cur", "name": "Curie Division", "year": 2026,
     "n_scheduled": 139, "n_processed": 138, "n_scored": 136,
     "tracked": 0.87, "named": 0.79,   // mean over replays: slot-frames with a position / of those, with a team
     "replay_dates": {"first": "2026-11-15", "last": "2026-12-05"},
     "n_current_pipeline": 19,         // chosen replays made on or after pipeline.since
     "current_pipeline": {"tracked": 0.91, "named": 0.83},     // the same two shares over only those, or null (< 5)
     "wrong_team_audit": {"rate": 0.011, "n_items": 4413, "judge_coverage": 0.24,   // or null
                          "as_of": "2026-11-16",
                          "audited": {"first": "2026-11-16", "last": "2026-11-16"},          // when the audits ran
                          "audited_replays": {"first": "2026-11-15", "last": "2026-11-16"},  // when those replays were made
                          "n_replays_audited": 136, "n_replays_still_current": 113},
     "runtime": {"median_min": 7.8, "gpu": null, "total_h": 18.5, "n_replays": 136,   // every chosen replay; or null
                 "current_pipeline_median_min": 26.9},                                // or null (< 5)
     "lost": [{"match_key": "2026cur_qm37", "why": "broadcast from a robot's onboard camera"}]}
  ],
  "blind_spots": [                     // share of robot time unseen, by camera-visibility tier
    {"event_key": "2026cur", "n_matches": 120, "as_of": "2026-12-05",
     "replay_dates": {"first": "2026-11-15", "last": "2026-12-05"},
     "tiers": {"main": 0.20, "corner_only": 0.63, "none": 0.66}, "unseen_overall": 0.26,
     "image": "accuracy/blindspots_2026cur.png",
     "previous": {"as_of": "2026-11-17", "n_matches": 120,      // the blog's figure, or absent
                  "tiers": {"main": 0.21, "corner_only": 0.65, "none": 0.68}, "unseen_overall": 0.27}}
  ],
  "notes": ["plain sentences about anything a reader should know, e.g. a number that could not be recomputed"]
}
```

`tracked + missed = 1` and `right_team + no_team + wrong_team = tracked` for the
ground-truth rows, current and previous (shares of the time a robot was visible
to at least one camera; `tracked` is pooled over the match's robots, so the
partition is exact). The blog's published 86 / 75 / 1.1 used an older scorer
setting and are not comparable; `previous.mean` is the like-for-like baseline.
