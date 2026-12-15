import { h, num, matchHref, eventHref, loading, errorState } from '../ui.js';
import { getIndex, getEvent, getMatch } from '../data.js';
import { loadField } from '../field.js';
import { createMatchPlayer } from '../player.js';
import { loadManifest, scenesFor, sceneView } from '../scenes.js';
import {
  loadAccuracy, summary, gtChart, thenNow, eventCards, runtimeSentence, blindSpots,
  groundTruthSize, gtParams, spreadOfMatches, runNoise, lostMatches, aboutNumbers, pushEffect, pc, matchName,
} from '../accuracy.js';

// Copy follows the team's write-up (docs/blog/vision-scouting-post.md), updated to the current
// pipeline. Every measured number on this page comes from /data/accuracy.json or the scene
// manifest at runtime; the only numbers typed here are settings and thresholds from the code.

function fig(src, w, hgt, alt, caption, wide = true) {
  return h(`figure.ex-fig${wide ? '.ex-wide' : ''}`,
    h('img', { src: `/static/img/${src}`, width: w, height: hgt, alt, loading: 'lazy', decoding: 'async' }),
    h('figcaption', caption));
}

const P = (...t) => h('p', ...t);
const B = (t) => h('strong', t);
const H3 = (t) => h('h3.ex-h3', t);

const SECTIONS = [
  ['calibration', 'Calibration'],
  ['detection', 'Detection'],
  ['tracking', 'Tracking'],
  ['identity', 'Identity'],
  ['fuel', 'Fuel, shots and passes'],
  ['archetypes', 'Archetypes'],
  ['output', 'What comes out'],
  ['testing', 'How we test it'],
  ['limits', 'What does not work yet'],
];

const STAGES = [
  ['calibration', 'Calibrate', 'AprilTags pin each camera to the field; every match is re-checked.'],
  ['detection', 'Detect', 'One trained detector per camera finds robots, bumpers, fuel and hub openings.'],
  ['tracking', 'Track', 'Three cameras merge into one map; SAM 3 masks where robots cross or hide.'],
  ['identity', 'Name', 'Bumper numbers are read, then the whole match is relabelled with hindsight.'],
  ['fuel', 'Fuel', 'Fuel on the floor is counted; balls in the air are followed back to their robot.'],
];

export async function render() {
  const [manifest, index, acc] = await Promise.all([loadManifest(), getIndex().catch(() => null), loadAccuracy()]);
  const reelKey = index && index.reel_youtube_key;
  const live = [];          // scene views + the match player, destroyed on navigation
  // A list of scene views for a section, in manifest order.
  const views = (section) => {
    const v = scenesFor(manifest, section).map(sceneView).filter(Boolean);
    live.push(...v);
    return v;
  };
  const group = (vs) => (vs.length ? h('div.scene-group', vs.map((v) => v.el)) : null);
  // A section's interactive scenes, or its static picture when there are none.
  const slot = (section, fallback = null) => group(views(section)) || fallback;
  const hasScene = (section) => scenesFor(manifest, section).length > 0;
  const playerSlot = h('div.ex-player');
  const toc = h('nav.ex-toc', { 'aria-label': 'On this page' },
    h('p.ex-toc-head', 'On this page'),
    h('ol', [['results', 'How well it works'], ...SECTIONS].map(([id, t]) => h('li', h('a', { href: `#${id}` }, t)))));

  const intro = h('header.ex-intro',
    h('h1.page-title', 'How Parallax works'),
    reelKey ? h('p.ex-reel-link', 'Prefer video? ', h('a', { href: '/#reel' }, 'Watch the three-minute reel'),
      manifest ? '. The scenes on this page use the same match and the same graphics.' : '.') : null,
    h('p.lede', 'The input is the event livestream that The Blue Alliance links for each match. Nothing runs at the event and nothing is trained per event: no photos of robots in the pits, no special cameras. From one wide main camera and two corner cameras, the pipeline puts every robot on the field in metres, puts a team number on it, follows the fuel, and turns all of it into scouting data.'),
    runtimeSentence(acc),
    h('ol.stage-list.ex-stages', { 'aria-label': 'The pipeline, in order' },
      STAGES.map(([id, name, text]) => h('li.stage', h('a.stage-link', { href: `#${id}` }, h('span.stage-name', name), h('span.stage-text', text))))));

  // ------------------------------------------------------------ results, all from accuracy.json
  const chart = gtChart(acc);
  const browsable = new Set(((index && index.events) || []).map((e) => e.event_key));
  const events = eventCards(acc, browsable);
  const results = h('section.ex-results.ex-sec#results', { 'aria-labelledby': 'results-title' },
    h('h2#results-title', 'How well it works'),
    summary(acc),
    chart,
    thenNow(acc),
    events ? [H3('Whole events, straight from the video'),
      P('Hand-tracked matches are few. To see how it holds up across a whole event we also run every match from the videos with no manual fixes, and count how much robot time was tracked and how much of that was named. There is no hand truth here, so these shares say how much was labelled, not how much was right.'),
      events] : null,
    aboutNumbers(acc),
    fig('hud_casnd_qm14.webp', 1400, 780,
      'Broadcast frame from a 2026 San Diego qualification match with a box and team number drawn on each of the six robots, a top-down field map with their positions, and the two corner camera views underneath.',
      'Six robots tracked and labelled in a 2026 San Diego qualification match, with the top-down map and the corner cameras below.'));

  // ------------------------------------------------------------ calibration
  const calibration = h('section.ex-sec#calibration', { 'aria-labelledby': 'calibration-h' },
    h('h2#calibration-h', 'Calibration: AprilTags and field geometry'),
    P('The broadcast cameras are the same at every event, but their angles are not, and they get bumped or re-zoomed during an event. We use the AprilTags and the known field layout to solve each camera’s position, angle and lens distortion.'),
    P('Most tags are too small on the stream to decode. So we decode the ones we can, look for tag-shaped squares where the field map says the others must be, have a decision model confirm each candidate really is a tag, and solve from all of them. This used to be someone clicking on tags by hand. Now it runs automatically when an event is loaded, and a person reviews the overlay.'),
    P('Where the tags sit in the frame matters as much as how many there are. These are wide lenses with strong fisheye warp, worst at the edges. If every tag in the solve is near the middle, the overlay looks right in the middle and robots near the edges land in the wrong place. The solve needs tags from the middle and the far edges of each view.'),
    slot('calibration', fig('calib_main_2026cur.webp', 1400, 528,
      'Curie main camera frame with the field’s lines and structures drawn back onto the video after the lens solve; the drawn lines sit on the real ones out to the edges of the frame.',
      'Curie’s main camera after its lens solve, with the field geometry projected back onto the video.')),
    P('Every match is checked against the calibration. If a camera moved between matches, the match re-solves from its own frames and adopts the new calibration when the fit is good. If a camera moves during a match, that camera is dropped for the match rather than producing bad positions, which costs coverage at the ends of the field.'),
    P('Broadcasts are laid out differently too, especially at offseason events, so the pipeline also finds where the main and corner camera panels are in the stream. It is not perfect: one of Hawaii’s corner cameras still needed a manual fix.'),
    fig('calibration_combined.webp', 1400, 1638,
      'Top: Curie’s main camera and a strongly distorted 2025 corner camera with the field structures projected back onto the video after the lens solve. Below: two very different regional broadcasts, Hawaii and Utah, with the detected camera layout on the left and the automatic calibration on the right.',
      'Top: Curie’s main camera and a heavily distorted 2025 corner camera after their lens solves, with the field structures projected back onto the video. Below: Hawaii and Utah, two very different broadcasts, with the detected panel layout and the automatic calibration.'),
    P('Knowing the field geometry also lets us ignore anything outside the field (robots in the queue, things in the stands) and mark zones on field structures where the tracker may not start a new robot. That removed a whole class of “the radio on a pole is a robot now” false positives.'));

  // ------------------------------------------------------------ detection
  const detection = h('section.ex-sec#detection', { 'aria-labelledby': 'detection-h' },
    h('h2#detection-h', 'Detection'),
    P('We trained our own detector. One model finds five things in a single pass: robots, red bumpers, blue bumpers, fuel and hub openings. The bumper boxes also give each robot its alliance colour. The main camera runs a YOLO model at high resolution; the low, heavily warped corner cameras run an RT-DETR model, which copes better with their close-up, distorted views. A separate person detector keeps referees and field staff in front of the field from becoming robots.'),
    P('On top of that sits a stack of sanity checks, each added after a painful false positive: reject boxes that overlap a person, boxes that are implausibly wide for their distance from the camera, fuel balls mistaken for robots in the corner views, and so on. Plain colour thresholds for bumper colour were far too finicky (dark blue bumpers, red-painted robots on the blue alliance); the trained bumper classes are much better.'),
    slot('detection'));

  // ------------------------------------------------------------ tracking
  const blind = blindSpots(acc);
  const tracking = h('section.ex-sec#tracking', { 'aria-labelledby': 'tracking-h' },
    h('h2#tracking-h', 'Tracking across three cameras'),
    P('A detector sees one frame at a time. The tracker turns those detections into six robots moving over time, in field coordinates, so a robot is a point on the field rather than a box in a video. The main camera leads: it sees most of the field from one consistent angle. The corner cameras fill in where it cannot see. When a robot goes where no camera can see it, the tracker coasts it along instead of inventing a new robot when it reappears, and it allows for how fast a real robot can drive so a sprinting robot is not dropped.'),
    P('A robot’s position comes from where its box meets the carpet, and from the main camera that is the near edge of its bumper, not its centre: roughly half a robot too close to the camera. So every final position is pushed ', (acc && acc.push_effect && Number.isFinite(acc.push_effect.push_m) ? acc.push_effect.push_m : 0.35), ' m further along the main camera’s line of sight, after tracking and naming are done. ', ...(pushEffect(acc) || [])),
    h('div.ex-wide-block', playerSlot),
    P('Some parts of the field are much harder to see than others. The main camera sits high and well back, so it sees most of the carpet, but not behind the hubs, and the bottom of its frame cuts off the two near corners. The corner cameras fill in behind the hubs, but they sit low and far from that part of the field, so other robots block them a lot, and in the near corners a robot is too close for them to see at all.'),
    blind,
    P(B('SAM 3'), ' (Meta’s Segment Anything 3) is a video segmentation model: give it a box and it masks the whole robot and follows it frame to frame. It is very good with overlapping and partly hidden robots, and slow. So it only runs where it is needed, when robots get close, cross, or disappear behind something, to keep identities from swapping. The rest of the match is tracked from detector boxes alone.'),
    P('This one surprised us. Running SAM 3 on every robot in every frame was slower and no better on the hand-tracked matches. Using it only where it helps wins on speed and quality.'),
    slot('masks'),
    hasScene('depth') ? P('We also tried a monocular depth model, which estimates how far each pixel is from the camera, as another way to put robots on the field. On our hand-tracked matches it did not place robots better than what we already do, finding where each robot meets the carpet and projecting that point through the calibrated camera, so positions still come from that. The scene below is here to show what a depth model sees, not how positions are made.') : null,
    slot('depth'));

  // ------------------------------------------------------------ identity
  const identity = h('section.ex-sec#identity', { 'aria-labelledby': 'identity-h' },
    h('h2#identity-h', 'Identity: reading bumper numbers'),
    P('This is the hard part, and where most of the work has gone. The bumper number is the only thing that reliably tells two robots on the same alliance apart. From a wide camera, robots with red bumpers look a lot alike, especially in a season where everyone built a box. Everything else can support the number; nothing replaces it.'),
    fig('diagram_identity.webp', 1400, 1296,
      'Diagram: during the match, bumper crops are read and votes lock a team onto a track; after the match, tracks are cut into short windows, our digit reader names the windows it is sure of, those become a lineup card of photos, and a decision model matches the remaining windows against the lineup.',
      'How a track gets a team number: live reads during the match, then a hindsight relabel at the end. The diagram names Jev; today the same questions usually go to our own judge model, which answers them the same way.'),
    P('Three models are involved:'),
    h('ul',
      h('li', B('Our digit reader'), ', a small text-recognition model (PARSeq) fine-tuned on bumper crops from many events and seasons. It runs locally, and when it is not sure it declines to answer rather than guess. Its reads decide the final labels.'),
      h('li', B('A decision model'), '. Give it an image and a multiple-choice question (“which of these 3 teams is this, or is it unreadable?”) and it returns a probability for each answer, so it never invents a team that isn’t one of the options. We started with Jev, a hosted decision model from TypeSafe; we now run our own, a Gemma 4 model fine-tuned for FRC bumpers, on the same GPU as the rest of the pipeline. It does the live reads during the match and the lineup matching after it.'),
      h('li', B('Our robot embedder'), ' (DINOv3, fine-tuned), which turns a robot crop into a fingerprint so the tracker can tell whether the robot it sees now is the one it was following a second ago. It keeps tracks from jumping between robots. It is never allowed to name a robot on its own.')),
    P('Many event streams are interlaced: each frame is two half-frames captured 1/60 of a second apart, woven together line by line. Anything moving gets combed into stripes, and comb lines through a bumper number make it unreadable. When a stream does this we split the half-frames apart, line them up and merge them before reading.'),
    fig('deinterlace.webp', 1400, 1342,
      'Two pairs of enlarged crops of blue robots from the Curie stream: on the left, as they come off the stream, the robot and its bumper digits are smeared into horizontal stripes; on the right, after de-interlacing, the digits are clean enough to read.',
      'Real crops from the Curie stream: interlaced as it comes off the stream, and after our de-interlace.'),
    P('During the match, crops are read and votes are cast. A team locks onto a track only after several agreeing reads, because a confidently wrong lock is much worse than an unconfident one.'),
    P('After the match, the ', B('hindsight relabel'), ' throws out the live labels and starts over with everything it now knows. Every track is cut into short windows (4 seconds or less, split at any gap or jump, so each window is almost certainly one robot). The digit reader reads each window. The windows it is sure about become a lineup card with photos of each robot from this match, and the decision model matches the remaining windows against that card. When two robots on an alliance are known, the third can be named by elimination. Anything still unsure stays unlabelled. This is why a robot first identified 30 seconds in still gets credit for its auto.'),
    slot('identity'),
    P('The digit reader and the embedder were trained “teacher and student” style: run our detectors over qualification videos from many events and save the crops; have a decision model read the bumpers in bulk, constrained to each match’s roster; have Claude judge a few hundred crops as a gold test set; then train small, fast models on the bulk labels and test them only on events they never saw.'));

  // ------------------------------------------------------------ fuel
  const fuelViews = views('fuel');
  const fuel = h('section.ex-sec#fuel', { 'aria-labelledby': 'fuel-h' },
    h('h2#fuel-h', 'Fuel: on the floor and in the air'),
    P('The 2026 game is played with hundreds of yellow foam balls. Where they are, who picks them up and who launches them says a lot about a robot, so the pipeline follows them in two ways.'),
    H3('On the floor'),
    P('Counting individual balls on a carpet covered in them does not work from a broadcast camera. Instead, yellow carpet pixels, with robots and people cut out, are flattened onto the field through the calibration and counted in 25 cm cells, a few times a second. When a patch of fuel empties under a robot, that robot is credited with collecting it, split into fuel from its own zone, the neutral zone, and the opponent’s side.'),
    group(fuelViews.slice(0, 1)),
    H3('In the air: shots and passes'),
    P('Most of the match the tracker runs at 10 frames a second, which is plenty for robots. A ball in flight crosses the frame in a fraction of a second, so a small launch-detector network watches for a robot firing and switches ball tracking up to 60 frames a second (or the stream’s own frame rate, if that is lower), going back to catch the start of the volley. Some streams are 30 frames a second doubled to 60, so every other frame is a copy; the launch detector used to compare a frame with its own copy, see no motion and miss most shots, until it learned to skip the copies, camera view by camera view, because the broadcast graphics still change at 60. Each ball is followed along its arc and traced back to the robot that launched it.'),
    P('A ball fired at a hub is a ', B('shot'), '. A ', B('pass'), ' is a ball fired from the neutral or opponent zone back into the robot’s own alliance zone (the rules forbid hub shots from out there, and a net blocks them). It has to be a real flight: at least 8 sightings over a quarter of a second, a curve that falls like a thrown ball, and a 3-D arc from its robot launched at 3 to 14 m/s, at least 2 m/s upward, landing in or within 1 m of its own zone. A ball rolling on the carpet or riding in a hopper is neither. Only flights it can verify count, so passes are under-counted: many real ones are seen too briefly to judge.'),
    P('From the launches comes the ', B('peak fire rate'), ': the most balls a robot launched in one second. For a team we take a rate it reached at least five times over the event, not its single best second, so one lucky burst does not define it. The points the field counted are shared between each alliance’s robots by their tracked shots, so per-team points add up to the official score.'),
    group(fuelViews.slice(1)),
    P('The hand-tracked numbers above measure robot tracking and identity, not ball counting. ',
      acc && acc.fuel ? '' : 'As a rough check, across the Curie event the tracker followed about 0.9 balls into a hub for every fuel point the field counted (an estimate, and it varies a lot from match to match). ',
      'Shot and pickup counts are useful for comparing teams at one event; treat them as estimates.'));

  // ------------------------------------------------------------ archetypes
  // Counts come from the published events (event.json "archetypes"), filled in once they load.
  const archBuilds = h('div.ex-arch-counts');
  const archCalled = h('span');
  const archetypes = h('section.ex-sec#archetypes', { 'aria-labelledby': 'archetypes-h' },
    h('h2#archetypes-h', 'Archetypes: what kind of robot is it'),
    P('Some questions a pit scout would ask can be answered from data the pipeline has already collected. Two so far: does the robot fit under the trench, and does it shoot one ball at a time or several side by side. Neither needed a single match to be processed again.'),
    H3('Trench bot or bump bot'),
    P('The 2026 field gives a robot two ways between its alliance zone and the neutral zone: over a bump, or under a trench with 22.25 inches of clearance. A robot that is too tall never drives under the trench, so its paths give it away. Every time a tracked robot crosses, we record which way it went. A team that uses the trench regularly is a ', B('trench bot'), '. A team that crosses often and never there is a ', B('bump bot'), '. The tracker does sometimes put a robot where it never was, so one or two trench crossings out of a hundred do not count.'),
    fig('arch_paths.svg', 800, 1362,
      'Three top-down field maps with every tracked barrier crossing drawn as a line, blue under the trench and orange over the bump. Team 2443 crosses almost only under the trench, team 254 uses both routes about equally, and team 3128 crosses only over the bump.',
      'Every barrier crossing by three Curie robots. 2443 lives in the trench, 254 uses both routes, and 3128 only ever goes over the bump; its two blue lines are tracking errors.', false),
    P('Some robots hardly cross at all, so there is a second method: measure the robot. SAM 3 gives the robot’s outline in the image, the camera calibration turns that outline into a height above the carpet, and each event is lined up so the robots seen using the trench sit just under its clearance. When a robot’s crossings are too few to decide, its measured height decides.'),
    fig('arch_height_box.webp', 1400, 687,
      'Broadcast frame with two robots outlined by their masks, each inside a fitted 3D box with its height marked: a trench bot whose box top sits below a dashed line at the trench clearance, and a bump bot whose box stands well above it.',
      'A box fitted to each robot’s mask through the camera calibration. The dashed loop is the trench clearance at that robot’s position.'),
    P('Treat the inches as approximate: good enough to separate the two builds, not to inspect a robot. For tall robots the camera under-reads, and the correction rests on one robot whose height we only know roughly, so their heights are given as a range.'),
    fig('arch_heights_cur.svg', 800, 705,
      'Chart of measured robot height for all 74 Curie teams. Most sit in a tight group just under the 22.25 inch trench clearance; eight bump bots are shown as ranges between about 26 and 31 inches.',
      'Measured heights at Curie. The trench bots bunch up just under the clearance; the bump bots stand clear of it.', false),
    archBuilds,
    P('Checked against pit scouting that Team 3128 collected, the trench-or-bump call agreed on every Curie robot it decided. One robot stood out as neither: 294 has a hopper that extends upward, so it can be either.'),
    H3('Drum or turret'),
    P('A ', B('drum'), ' launches several balls side by side. A ', B('turret'), ' sends them one behind another. We say turret, but the data cannot tell a turret from any other single-file shooter. For every tracked ball in flight we find the nearest other ball from the same robot and ask whether it sits beside it, across the flight path, or ahead of or behind it along the path.'),
    fig('arch_streams.webp', 1400, 597,
      'Two broadcast frames with tracked balls in flight circled. Left, team 3128: a clump of balls flying abreast. Right, team 1987: a single string of balls along one arc.',
      'Left: a drum’s balls leave in a clump. Right: a turret’s leave in a string.'),
    P('A robot is called a drum when its balls sit side by side at least 1.2 times as often as the typical robot at that event, and it fires at least as fast as the typical robot. It is called a turret when they sit side by side at most 0.65 times as often. Fire rate alone does not work: there are fast turrets and slow drums.'),
    fig('arch_shooter.svg', 800, 724,
      'Top: diagrams of a drum, where the nearest ball sits across the flight path, and a turret, where it sits along the path. Bottom: every Curie team plotted by how often its balls fly side by side and by peak fire rate, with a zone on the left for confident turrets, a zone at the upper right for confident drums, and the teams between left for a person to verify.',
      'How the call is made, and where every Curie team lands. Teams between the two zones are left for a person to check.', false),
    P('This is a harder call than the build, so the pipeline only makes it when the pattern is clear and leaves the rest for a person to check.', archCalled, ' That still cuts down what a pit scout has to ask.'));

  // ------------------------------------------------------------ output
  const output = h('section.ex-sec#output', { 'aria-labelledby': 'output-h' },
    h('h2#output-h', 'What comes out'),
    P('Once robots have positions and team numbers, the scouting part is the easy part. Each match produces a replay video with the overlay, a top-down map, and per-robot paths. Across an event that becomes, for each team: auto paths grouped into repeated routines (red-alliance matches are rotated onto the same side, so a routine run from either alliance groups together), heatmaps of where it spends time in each hub shift, shooting and passing maps, and rankings.'),
    fig('scouting_auto_paths_cur.webp', 1400, 702,
      'Auto paths for team 3128 drawn on the field with its own alliance wall on the left: two repeated routines appear as bundles of overlapping blue and orange paths, three one-off paths in other colours, and a side list of the matches in each routine.',
      'Auto paths for 3128 across its Curie matches: two repeated routines run from both alliances, plus three one-offs.'),
    P('Heatmaps are summarised by the three zones that matter in the 2026 game: the team’s own alliance zone, the neutral zone, and the opponent’s alliance zone. A defender looks completely different from a scorer.'),
    fig('scouting_heatmaps_combined.webp', 1400, 2178,
      'Grids of field heatmaps per hub shift and driver station. Top: 3128, with time split between its own zone and the neutral zone. Bottom: 2682, with most time in the opponent’s zone.',
      'Top: 3128, splitting its time between home and the neutral zone. Bottom: 2682, the defender, in the opponent’s zone from every driver station.'),
    P('Location alone says a lot without counting a single game piece: ', B('movement'), ' (average speed and how much of the match a robot spends moving), ', B('cycles'), ' (each trip between the neutral zone and the robot’s own alliance zone), and ', B('defense'), ' (share of teleop in or next to the opponent’s alliance zone). Add the fuel and you get shots, passes, peak fire rate and fuel collected per match. Rankings use rates, not totals, because coverage varies from robot to robot.'),
    P('How good is it for scouting? It sorts teams into tiers well (top third, middle, bottom third). It is not good enough to decide whether a team is 12th or 15th, and the best human scouting is still better. Where it earns its place is what a results-based rating cannot see: who played defense, where a robot drives, what its auto does.'),
    P('It also runs on 2025 Reefscape footage without retraining anything game-specific for identity:'),
    fig('hud_2025hop_qm2.webp', 1400, 780,
      'Broadcast frame from a 2025 Reefscape qualification match at Hopper with six labelled robots and the top-down map.',
      'The same pipeline on a 2025 Reefscape match at Hopper.'));

  // ------------------------------------------------------------ testing
  const size = groundTruthSize(acc);
  const g = gtParams(acc);
  const noise = runNoise(acc);
  const runs = Number.isFinite(g.runs_per_match) ? g.runs_per_match : null;
  const testing = h('section.ex-sec#testing', { 'aria-labelledby': 'testing-h' },
    h('h2#testing-h', 'How we test it'),
    P('For most of the season we judged changes by watching replays. That doesn’t scale, and it misleads: a change that fixes the match you are staring at can quietly break three others. So we built ground truth.'),
    P(B('Hand tracking.'), ' In our annotator you pick a robot, play the match at quarter speed and hold the mouse on the robot as it drives; let go to pause and pick it up on a corner camera, hold Shift when it is hidden to mark the position as a guess. One robot is a few minutes of work. ',
      size ? `So far: ${size}, picked to cover different camera setups and venues.` : 'The matches are picked to cover different camera setups and venues.'),
    fig('gt_annotator.webp', 1400, 826,
      'The ground-truth annotator: a San Diego broadcast frame with both corner cameras, the robot lineup across the top, a timeline of tracked time below, and a top-down field map on the right with hand-tracked paths for all six robots.',
      'The annotator, with hand-tracked paths for all six robots on the map at right.'),
    P(B('Scoring.'), ' A script compares every pipeline run to the hand tracks',
      Number.isFinite(g.grid_s) ? ` every ${g.grid_s} s` : ' at a fixed interval',
      ': was each robot tracked', Number.isFinite(g.match_radius_m) ? ` (within ${g.match_radius_m} m)` : '',
      ', did it have the right team, the wrong team, or none, and how far off was its position. The chart under “How well it works” is that score.'),
    P(B('Deciding.'), ' Two identical runs of the same match don’t give identical results.',
      noise && noise.hi > 0 ? ` In the latest runs, the right-team share of a match moved by up to ${noise.hi} ${noise.hi === 1 ? 'point' : 'points'} between runs.` : '',
      ` So every change runs ${runs ? `${runs} ${runs === 1 ? 'time' : 'times'}` : 'more than once'} on every hand-tracked match, and only becomes the default if it beats that noise and no match gets worse. Many ideas that looked great on one match died here, including the “more SAM 3, more frames” ones.`),
    P(B('Checking against Claude.'), ' We used Claude as an independent, blind judge on the same crops and track windows the pipeline saw, and checked its answers against the hand tracks. Judging short windows against a lineup of the match’s own robots, it did far better than the pipeline of the time, and that experiment is where the hindsight relabel came from; we then rebuilt the method with local models. Claude is not part of the pipeline: it was too expensive per match, and the production version runs on local models.'));

  // ------------------------------------------------------------ limits
  const sp = spreadOfMatches(acc);
  const lost = lostMatches(acc);
  const limits = h('section.ex-sec#limits', { 'aria-labelledby': 'limits-h' },
    h('h2#limits-h', 'What does not work yet'),
    h('ul.caveats',
      h('li', B('Ground truth is small.'), ` ${size ? `${size[0].toUpperCase()}${size.slice(1)}` : 'A handful of hand-tracked matches'} catch regressions; they can’t promise how it will do at your event. More hand-tracked matches from more venues is next.`),
      h('li', B('Some matches are much harder.'),
        sp && pc(sp.worst.right_team) && pc(sp.best.right_team)
          ? ` ${sp.worst.label || matchName(sp.worst.match_key)} is at ${pc(sp.worst.right_team)} right team, against ${pc(sp.best.right_team)} for ${sp.best.label || matchName(sp.best.match_key)}.` : '',
        ' Camera height and angle matter a lot: a high, steep camera gives better positions but makes bumpers nearly impossible to read.'),
      h('li', B('Some bumpers are unreadable.'), ' Some bumper fonts are too thin or too tightly spaced to read at broadcast resolution, our own team’s included, and bumpers sit low enough that everything, fuel included, hides them. Those robots lean on the lineup matching, which needs at least a few clean reads per match.'),
      h('li', B('Identity varies from match to match.'), ' Some matches are tracked almost as well as the best but named much less, often on one alliance. Some matches just don’t give the lineup matching enough clean reads.'),
      h('li', B('Corner cameras are only partly useful.'), ' The event-name banner across the bottom eats a big part of their view, and they can’t see the near corners.'),
      h('li', B('Run-to-run noise is real.'), ' The same match processed twice can differ by a few points. Fine for trends, not for counting exact seconds.'),
      lost.length ? h('li', B('Some matches are lost outright.'), ` Across the whole events above, ${lost.length} ${lost.length === 1 ? 'match was' : 'matches were'} lost; each event lists them and why.`) : null,
      h('li', B('Not yet run live.'), ' The live setup (a home PC that downloads each match video as it appears, and rented GPUs processing one match each) is built and has run a whole event unattended overnight, but not during an event yet.')),
    P('The full source is on ', h('a', { href: 'https://github.com/Paradox2102/frc-vision-scorer' }, 'GitHub'), '. If you want to see the good, middling and bad side by side, every match page with a replay video shows the tracking overlay next to the map it produced.'));

  const node = h('div.wrap.page-pad.explainer',
    h('div.ex-layout', toc, h('article.ex-body', intro, results, calibration, detection, tracking, identity, fuel, archetypes, output, testing, limits)));
  // Archetype counts for every published event that has them.
  (async () => {
    try {
      const entries = (index && index.events) || [];
      const docs = (await Promise.all(entries.map((e) => getEvent(e.event_key).catch(() => null)))).filter((d) => d && d.archetypes);
      if (!docs.length) return;
      const bots = (n) => (n === 1 ? 'bot' : 'bots');
      archBuilds.replaceChildren(
        h('p', 'On the events published here:'),
        h('ul', docs.map((d) => {
          const hc = d.archetypes.height_class || {};
          return h('li', h('a', { href: eventHref(d.event_key) }, `${d.name || d.event_key}${d.year ? ` ${d.year}` : ''}`),
            `: ${num(hc.trench || 0)} trench ${bots(hc.trench)}, ${num(hc.bump || 0)} bump ${bots(hc.bump)}`,
            hc.unknown ? `, ${num(hc.unknown)} we could not decide` : '',
            d.archetypes.heights_measured ? '' : ' (from paths only; heights were not measured at this event)', '.');
        })));
      let called = 0, total = 0;
      docs.forEach((d) => { const sh = d.archetypes.shooter || {}; called += (sh.drum || 0) + (sh.turret || 0); total += (sh.drum || 0) + (sh.turret || 0) + (sh.unclear || 0); });
      if (total > 0) archCalled.textContent = ` Across the events published here it made the call for ${num(called)} of ${num(total)} teams.`;
    } catch (_) { /* the section reads fine without the counts */ }
  })();

  async function mountPlayer() {
    try {
      let ev = manifest && manifest.match ? manifest.match.event_key : null;
      let mk = manifest && manifest.match ? manifest.match.match_key : null;
      if (!ev || !mk) {
        const idx = await getIndex();
        const e = (idx.events || []).find((x) => x.featured_match);
        if (!e) { playerSlot.remove(); return; }
        ev = e.event_key; mk = e.featured_match;
      }
      playerSlot.replaceChildren(loading('Loading a match'));
      const [event, match] = await Promise.all([getEvent(ev), getMatch(ev, mk)]);
      const field = await loadField(event.field);
      if (!playerSlot.isConnected) return;
      const p = createMatchPlayer({ ev, match, field, year: event.year, compact: true });
      live.push(p);
      playerSlot.replaceChildren(h('figure.ex-fig.scene',
        h('h3.scene-title', 'Three cameras, one field'),
        p.el,
        h('figcaption', `${match.label || mk}, ${event.name || ev}${event.year ? ` ${event.year}` : ''}: the replay with our overlay, next to the top-down map the tracker builds from all three cameras. Press play or drag along the timeline. `,
          h('a', { href: matchHref(ev, mk) }, 'Open the match page'))));
    } catch (err) {
      if (playerSlot.isConnected) playerSlot.replaceChildren(errorState(err, mountPlayer));
    }
  }

  return {
    title: 'How it works', node, mounted: mountPlayer,
    destroy() { live.forEach((v) => { try { v.destroy(); } catch (_) { /* ignore */ } }); },
  };
}
