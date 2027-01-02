# Instructions for agents

## The aim

The robot is to become a continuous evolutionary experiment: it is to live on a bench power supply (no battery wear),
watched by the agent, which closes the loop on its own: runs brains on the real robot, compares what it did with the
model (captures, IMU, an overhead camera), refits the model, evolves on in simulation (the home PC's GPU) and, where the
model is not enough, on the robot itself. The goal (the wiki's Goals and plan) is an artificial animal that lives in a
room on its own (the target is a rat, an insect the step on the way): it looks after itself (charge, heat), makes the room its territory (explores, remembers, forms
habits), adapts when the room changes, and reacts to the living. It is measured by how many days it lives without
help, by the tests of change (the wiki's Experiments) and by whether an observer reads it as an animal. We use the
best brains that current research and the available computing power allow.

## The task now and how to tell progress

A summary of [task-and-progress.md](https://github.com/yaskovdev/adaptive-hexapod-brain-architecture/blob/master/task-and-progress.md)
(Russian; the owner's, it wins where they differ; change both together). It governs what to run next.

- Task: the robot is born in a flat in MuJoCo at 15 to 30 % charge (of the capacity down to the threshold where it
  stops walking, "empty"), finds the mats (not all seen at first) and rests on them, avoids walls, furniture and
  chair legs. The battery is the robot's measured one (treading about 40 min, walking forward 1.35 times treading,
  lying 0.11 of it), full from empty in about 3 h net lying on a mat (lying's drain already in). Charge flows only
  while the robot physically lies belly down on a mat: its centre within 15 cm of the mat's while the task is in
  simulation (the real Ø250 mm mat's is about 3 cm, later). Energy over the capacity is offspring. A fall is death.
- Mats: one rule in training and test flats, as a person would lay them: a mat per 20 m² of rooms (balconies out),
  rounded up, at least 2; anywhere on the floor the robot can stand on; 1.5 m apart and out of each other's direct
  sight; no floor the robot can reach farther than 8 m of way from one (a rule of geometry, not of energy: from the
  lowest start, 15 %, the robot walks forward about 4 min, at the battery's end about 45 m, and the oracle checks that
  it suffices). A chair may stand between. The rule is the judge's. Stock and refill are the task's own, set once
  before the baseline (one mat is not enough even lying, a full one empties in about an hour lying on it, two are
  enough for a brain that knows where they are) and pinned. Mats do not move, appear or vanish.
- Fixed: physics, the robot's firmware, gait, sensors and their measured noise. Only the brain changes. Learn
  anywhere (the flat world too); only MuJoCo judges, the sensors by the flat world's rules from MuJoCo's pose,
  contacts only MuJoCo's (all the task's obstacles, chair legs too, are in MuJoCo), closeness is not a contact. Of
  its charge the brain knows what the robot does: the battery's voltage (a noisy estimate of the charge) and a mat
  contact signal; not whether a mat is full. Its heading counts from the start, not in the flat's frame. The judged
  brain sees only the robot's sensors; more (mats, true pose, map) is for ceiling analysis only.
- First the task is solved in simulation only, and the judge is soft on all not yet measured on the robot (the
  assumptions below); tightening them towards the robot is a change of the judge by the owner's decision.
- Measure: one number, net energy over a life in batteries: the charge at the end (at death, at its moment) less the
  charge at the start, plus offspring, less the prices of touches and blows, fixed on 1.01.2027. Death (battery empty
  or a fall) ends the life with no price of its own; deaths are bounded by the rules (the ratchet's tolerance, none in
  the screen and "solved"). A run cut by a machine fault is no death: it is rerun with the same seed.
  - The speed of a touch: the normal part of the relative velocity of the parts that touch (a leg, the body, the arm
    and the obstacle) just before contact, not the body centre's speed.
  - A blow: a start of touching at 0.05 m/s or more towards the obstacle, counted if at least 1 s has passed since
    the last counted blow on the same obstacle (weak touches do not extend the window: blow, light touch 0.6 s later,
    blow 1.2 s after the first = two blows). Different obstacles count apart.
  - A start of touching costs min(v / 0.05 m/s, 1) battery, smoothly, but pays only what it costs over the earlier
    starts on the same obstacle, each start's memory fading linearly to 0 over 1 s from that start even if contact
    never broke. A blow thus costs 1 battery whatever its speed, a touch at 0.025 m/s 0.5.
  - A second of contact awake costs twice the drain of walking forward at full speed in the same world (about 0.0011
    battery a second with the measured battery), on top of that drain.
  - Prices may change freely in training, never in the judge.
- Flats: two sets, both furnished alike (wardrobes, sofas and beds, tables and chairs on legs; furniture stays put a
  life, chairs drawn anew each arena): training (`worlds/flat.json`, `worlds/train`) and test (`worlds/test`, other
  floor plans), never trained, tuned or filmed on, run only for a verdict, each attempt recorded (after three failed,
  the owner decides). Decisions (the ratchet) only on the training flats. Validation: the training flats' arenas from
  seed 3000000, only measured (no training, tuning or films), for the progress chart and control checks; every
  measurement there (screen, week, control) on new seeds, none repeated. Films and failure analysis on the training
  arenas. Against `still` and `lie`.
- Seeds: different in every flat and world, pairs within a flat and world. Training below 2000000, the ratchet's
  comparisons 2000000 to 2999999 (unseen by training), validation from 3000000; check seeds' provenance before a
  verdict and keep a register of those used.
- The ratchet, one acceptance rule: before the run one basis is written down of three, and the change is accepted only
  by it: the measure grew (the 95 % lower bound of the paired difference above 0), fewer deaths (the upper bound of the
  paired difference of the death share below 0) or fewer blows a day (its upper bound below 0). In each case nothing
  worse beyond the tolerances over all flats and worlds together (cells weighted equally, for blows the mean of the
  cells' rates): deaths at most +1 percentage point, blows a day at most +0.2, the measure at most −0.2 battery a life,
  time lived at most −1 % of the life (the 95 % bounds). Deaths by an exact interval that does not collapse at zero
  discordant pairs; blows by a bootstrap over pairs of lives within cells (blows come in runs) and also a permutation
  test swapping within pairs on the same equally weighted difference (exact with rare blows; a pooled Poisson test over
  all cells is no veto: with unequal time lived it tests another difference). In no flat and world the measure
  significantly lower, and in cells that have passed the screen deaths not significantly higher, with Holm's correction
  over cells. An early death must not pay: the gain by the basis (measure or blows) must hold when, in pairs where the
  change dies earlier, the best system is cut at that death's time; deaths are compared over the full life. A change
  against a cell that blocks the week may prove itself in that cell by what blocks it (the measure or deaths; blows only
  overall in the screen); so may a change against a cell that failed the week, by the failed condition (measure, deaths
  or blows) at the life's length where it failed. The basis is written before the run; tolerances over all cells.
  Whether the blocker moved is for the next screen on new validation seeds. Too little data to check the tolerances:
  undetermined, not accepted. The tolerances are set in advance; changing them is changing the judge.
- The number of pairs is set before the run by the smallest effect worth having: at least 2.8 SE and the whole
  rule's power (tolerances and Holm included) about 80 %, simulated on the pilot's data (exp465, old prices: SD of a
  paired difference about 1.84 a 2 h life, 0.3 needs about 300 pairs, 0.1 about 2650), rare deaths and runs of blows
  the pilot may have missed included. The pilot only picks the variant and the size; then brain, basis and pairs are
  frozen and the decision is taken on new pairs only, no topping up. More pairs than the machine time allows: no run
  (put the change off or find a bigger one). If a tolerance, not the effect, sets the size, do not repeat a similar
  pilot: the owner chooses.
- Every 5 accepted changes the best system is compared, on new ratchet arenas (not validation), with the one 5
  changes back, on 2 h lives and, if some changes were against slow errors, on their life's length; no difference
  above the noise: review those changes and run no new judged runs until the owner decides. The tolerances are
  checked summed against the system 5 changes back too; beyond them, do not promote without the owner.
- Lives: 2 h to iterate (an experiment with a change: minutes to a couple of hours on pc1 and pc2). A change against
  a slow error (e.g. pose drift, killing only from the second day, exp240) is compared paired at the life's length
  where it shows (written in advance) on new training arenas. A change to accumulated state (odometry, memory, pose)
  also gets a short paired long run, its length, budget and stopping signal written before; at the signal one
  bounded paired recheck, and if it does not settle it, the owner decides.
- The week (16 arenas a flat and world; on the 20 training flats about two days of pc1 and pc2, exp465) runs rarely,
  by steps. The screen, on 2 h lives on validation: in every flat and world the measure's 95 % lower bound above 0 and
  no death; blows a day pooled over all cells (all blows over all time lived) at most 1. If the screen fails only by
  the measure in a cell and a paired long run on training seeds shows the start's deficit pays back (the brain, having
  learnt the flat, gains more), one week on validation is allowed, its budget written in advance. Lives a cell set
  before the first screen so a system at the goal passes all cells with a reasonable chance, never changed after; an
  unchanged version is not screened again. If no size gives such a system a fair chance on both measure and deaths,
  the owner sets the screen's death threshold ("solved" stays deathless). Then a week on validation; if "solved" holds
  there, a verdict attempt on the test. A failed week is run again only for a system that fixed the failed condition
  and showed it paired on new training arenas at the life's length where it showed; if the cause cannot be reproduced
  there within the written budget, one confirming week of the same system on new validation seeds.
- Solved: on the test flats over a week, in every flat and world apart, each with all its 16 arenas as whole weeks on
  one pinned judge: no death; the measure's 95 % lower bound above 0; blows a day at most 1 by both one-sided 95 %
  bounds, the exact Poisson bound over the cell's lives together (0 blows in 16 weeks gives about 0.027 a day) and a
  percentile bootstrap over the cell's weeks (10000 resamples, seed pinned in the judge). Blows gathered in few arenas
  are written down and analysed. Each verdict attempt on its own reserved, disjoint set of test seeds; a new attempt
  only for a system with a fix confirmed off the test. Never declared on 2 h lives. Then the real robot under the
  owner's eye.
- The judge is pinned below; changing it starts a new baseline (the best system measured again before any
  comparison).
- Before the first cycle: the task is shown solvable on the pinned judge: an oracle, a brain of its own that knows the
  map and the mats (not a teacher with a hint), meets "solved" over a week in MuJoCo on the training flats with the
  same bounds, and passes the 2 h screen on separate training seeds. Fewer than 16 weeks a cell in two days of pc1 and
  pc2 is a pilot, so written. The oracle that knows the mats proves only reachability; a second oracle, knowing the
  map and its pose but not the mats, checks the first search: from the lowest start's charge (15 %; 10 % till the
  owner, 2.01, when it did not reach a mat on flat 5) it reaches its first charge on the screen's starts, or the owner
  decides (start charge, number of mats). If it fails, first why: energy, passage with the robot's size or following
  the route; a poor oracle planner is the agent's to fix within the oracle's budget (2 days of pc1 and pc2, the owner,
  2.01). The stage ends with a full pass or the owner's decision; short of energy or passage, the owner decides.
- Each cycle starts with the best system's failures by cause, each priced in the measure's units. Work only on the
  largest, or on what blocks a cell or condition from the next step even if cheaper on average (analysed on that
  cell's training arenas). The measure's items (blows, touches, deaths) are accounts, not causes: a cause is the
  earliest decision of the brain that could have been fixed, from a random sample of lives and the dearest, with an
  "unclear" bin, and is declared largest only by an oracle that fixes it alone. A training world serves a cause only
  if it reproduces it (checked paired against MuJoCo). Before improving a component, swap in a perfect one; if what
  the change would be accepted by barely grows, leave it; if each alone gives little and the full oracle much, measure
  their joint ceiling and try them as one change.
- Before the run write how far the change moves its basis, in its units, and what to expect of the tolerances; no
  explanation, no run. A change is judged only on the whole system; single scenes are diagnosis. One change at a time.
  A diagnostic run only with its decision and budget (lives and hours) written; the budget is the bottleneck's, over
  all sessions, not reset by a change of method. Before measuring a change, check cheaply that it fires where it
  should and, on a random sample of full training lives, how often it changes the action in time and what that could
  return; if even the optimistic estimate is below the smallest effect worth having, no judged run.
- The owner's overall term covers everything (preparation, the oracle, every series); restarting a series does not
  extend it. The series starts from the pinned baseline, with the owner's limit, milestone and checkpoint (below); the
  paired comparison with the series' start is reserved in advance. At the interim check a confirmed shift against the
  series' start below the minimum written for that date (the pace at which the milestone is reachable in time) stops
  everything until the owner decides, however many changes were accepted. Preparation runs in its own limit:
  calibrations lacking the owner's data run on a temporary model with explicit parameters (the assumptions below) unless
  he calls them blocking. Ideas off the largest cause go to issues. An experiment tells hypotheses apart (Platt).
  Literature first: a standard part gets a standard method; search inside a component is an optimizer's job (RL,
  evolution); the gap to the robot by randomising the world and teacher → pupil.
- Track it on the wiki's Measure page: a row a change measured by the ratchet (expected, actual with its interval,
  accepted, rejected or undetermined); at its top the series' state (the pinned version, the limit and checkpoints,
  the budgets left with a log of their spending by the bottleneck: hypothesis, hours, the decision it changed; the next
  allowed action), where a new session carries on. Also: the best system's measure on validation over time (verdict
  attempts marked), its failures by cause in the measure, the share of changes accepted, whether predictions held.
- Stuck: 5 changes in a row measured and not accepted (diagnosis not counted; a spent diagnosis budget without a
  decision counts), or a day without a change measured (from the pinned baseline): change the approach (the
  literature or an optimizer instead of another patch), redo the failure breakdown, move to the next cause if the
  largest cannot be singled out or its ceiling is small, and tell the owner. A spent bottleneck budget: no new runs on
  it without the owner.
- From experiment 465 on each entry has **Cause.** (the failure cause it attacks and its share) and **Measure.**
  (the measure before, expected and, when done, after), checked by `spider.wiki_check`.
- Where the rest of this file differs (robot sessions, films, busy hardware, experiments for ideas), this section
  wins: the real robot and films serve the measure's cycle, not the other way round.

### The series' limit (the owner, 1.01.2027)

90 days for everything (the judge, the oracle, the baseline and the series), from 1.01.2027 22:43 to 1.04.2027, pc1
and pc2 whole. At each checkpoint a paired comparison with the baseline (its machine time reserved in advance) and a
report to the owner; a checkpoint not met: stop until the owner decides.

- 8.01: the judge, the oracle and the baseline pinned (preparation at most 7 days).
- 17.01: at least one accepted change, the measure significantly above the baseline.
- 31.01: continue or stop: the measure grows in steps above the noise, and at least one cell that failed the
  baseline's screen passes it; the report forecasts the screen and the week from the pace of accepted changes and
  the ceilings of the causes left.
- 1.03: the screen passed in every cell, the weeks begun.
- 1.04: solved in simulation, or a final report: what is in the way and how much more it needs.

A short status to the owner once a day and at any block: what is closed, what blocks, what is needed from him, what
is done until he answers.

The agent runs the series on its own, woken by a schedule, and its context is compacted often, so what it is doing
lives in the wiki, not in its memory: on every waking, read the Plan page (items running and next) and Measure's
series state, check the queues of pc1 and pc2 (`ssh pcN 'wsl -d Ubuntu-22.04 --cd ~ -- bash -lc "~/spider-status"'`),
gather what finished into the wiki and start the next Plan item so that neither machine idles. Write a run's
command, machine and output folder into its Plan row when it starts, so that another waking can pick it up.

### Assumptions of the soft judge (the owner, item 61 of his addendum, 1.01-2.01)

The task is first solved in simulation only; all not yet measured on the robot is soft, as in today's world. These are
assumptions, not blockers; tightening one is a change of the judge by the owner's decision.

- The mat: the robot's centre within 15 cm of the mat's charges (the real Ø250 mm mat allows about 3 cm; exp244).
- Contact: reliable, no flicker or bounce; the contact signal is "lying within the tolerance", whatever the mat's stock
  (whether the real rings give a signal on an empty mat is not known).
- Lying down and getting up: a script with the measured duration and drain, not physics; no fall during it, and
  lying is not a fall (the owner, 2.01). Charge flows while the belly is down within the tolerance.
- No frame or command delay; heading and odometry as in today's judge (the heading error of an episode constant, no
  re-measured gyro bias on standing up).
- Commands to motion as in today's MuJoCo (the flat world's speeds, no slowing on a low battery, 0.173 m/s measured);
  the teacher's camera pan kept (the real client drops it).
- Furniture, overhangs (table tops, seats), the arm's collision size and the mat's visibility as today; the home's
  bathroom threshold passable as by default.
- The battery's voltage: the true charge plus a normal error of 0.0106 a reading, each reading apart (runs/battery1,
  pooled over walking and lying), linear in the charge, no sag under load.
- The battery's scale: the measured 40 min of treading in place (2388 treading-seconds of runs/battery1, down to
  10.4 V at rest), not the client's 11.1 V stop, which under load trips with about a third of the battery left (the
  owner, 2.01). Where the robot stops (the client's threshold) is for later.
- The simulation-to-robot interface audit (item 58) is put off; this list stands for it.

### The judge

Pinned on 1.01.2027; a change here is a new baseline.

- Body: six legs in MuJoCo, gait `gaits/omni5.npz`, `spider.body3d teacher` (`pc/teacher.sh legs`); the sensors by
  the flat world's rules from MuJoCo's pose.
- World: the honest world, `TAGS=mdg0.02f4h0.01w0.00001b0.02ln4_0.08k4u9i0.45p1_10t2.2_0_0.3S`, nominal and robust,
  score's settings (`SCORE` and `JUDGE` in `pc/teacher_flags.sh`) with the prices above: the measured battery
  (`SPIDER_BATTERY=0.07,0.35,0.20,0.11`, `--life 2388`: 40 min of treading in place from full,
  runs/battery1; a touching second 0.0011), `--charge 10800 --net-charge` (the charge net of lying's drain),
  `--start-charge 0.15 0.3`, scripted lying `SPIDER_LYING=1.7,1.5,0.63` (down 1.7 s, up 1.5 s, at standing's drain),
  a fall ends the life (`stats["end_cause"]`), one mat tolerance for charge and contact; touches priced and blows
  counted by `forage2d.Contacts` on every physics step, each part of the body and obstacle (geom) apart, the speed
  the part's at the contact's point into it just before the step (`body3d.Body._substep`, `stats["paid"]`);
  mats `--charger-area 20 --foods 2` rounded up, `SPIDER_MAT_COVER=8` (`spider/flat.py`:
  drawn one by one, each anywhere `flat.MAT_CLEAR`, 0.31 m, clear of the posts, reachable, 1.5 m or more from and out
  of sight of the others (a straight line of any length between centres; walls, closed doors and boxed furniture hide,
  tables on legs and chairs do not), and the final flat, chairs in place, with no floor farther than 8 m of way from a
  mat (the way omni5's width, `flat.WAY_HALF_WIDTH` 0.235 m a side; an arena that cannot keep the rule is drawn again
  and never accepted with a warning); each mat holding `--reserve 0.218`, at the start 0.3 to 1.0 of it, and refilling
  from empty in `--refill 6790 6790` s; an emptied mat gives no charge till half full again but is seen and lain on as
  before, the brain told its belly is on a mat, not whether it charges (`SPIDER_STOCK_UNSEEN`). The parts of one
  object (a table's top and legs, a chair's four legs) are one obstacle for the blows; slanted outline walls are turned
  boxes in MuJoCo.
- The brain sees only the robot's sensors (`SPIDER_SENSORS_ONLY`): no truth, score so far or mats known from the
  start, so an oracle's flag (`--know-chargers`, `--know-walls`, `--clean-map`, `--know-relight`, `--frontier-renew`)
  fails, and ceiling analysis runs without it. A mat seen is anonymous to it (the honest world's mat filter,
  `SPIDER_MAT_SLAM`, finds which one it is; under `SPIDER_STOCK_UNSEEN` the dark mats are not told apart), its normal
  the line of the noisy bearing told, none when none is seen. Its battery is the voltage's reading
  (`SPIDER_VOLTAGE_NOISE=0.0106`, the sd of a reading: runs/battery1's 0.019 V over 1.83 V from full to empty);
  whether a mat gives charge it tells by the voltage's history alone (`memory_map.EnergyFlow`: a 150 s block's mean
  rising less than 0.0024, below 0.97), the contact being only the belly on a mat. A stall on six legs as in the flat
  world (`Body.velocity` the gait's free walk, for `SPIDER_STALL`); odometry as before (item 61). The brain runs in
  the judge's process, with only the observation to read.
- Flats and arenas: the training flats home and `worlds/train/1` to `19` (10 to 19 from ten other buildings, b36b525,
  added 2.01 before the baseline: the test's narrow doors and slanted walls were unseen in training), 40 cells with
  the two worlds, weighted equally (`pc/teacher.sh` `:all`, `pc/cells.sh`), the week 16 arenas each; flat 16's utility
  room, behind a door 0.58 m wide, is out of reach (its widest line 0.19 m from the posts, the way takes 0.235), so no
  mat, start or way goes there. Seeds by use, flat and world from `spider.seeds` (`cell_seed`, `pc/teacher.sh` legs'
  `SEEDS=ratchet|validation`, a test flat `FLAT=test` in the ratchet's range): training below 2000000 (every training draw below `seeds.TRAIN_END`), the
  ratchet's from 2000000, validation from 3000000, each cell its own 10000; test flats `worlds/test` (`FLAT=test`).
- Lives: 7200 s to iterate, 604800 s for the verdict.
- The ratchet's rule: `python -m spider.ratchet BEST.tsv CHANGE.tsv --basis measure|deaths|blows [--cell F:W]
  [--screened F:W,...]` on six legs' rows, every bound one-sided 95 % (the deaths' tolerance then needs at least 268
  pairs), the blows' bootstrap and permutation seed pinned (`ratchet.SEED`). It refuses rows of mixed config,
  commit or world, seeds out of its range or arenas not the same on both sides; where the change died earlier, its
  gain must hold also against the best system cut at that time from its journal (undetermined without one).
- Each life writes its journal (`--journal DIR`, `forage2d.run`'s `journal`): a line every `forage2d.JOURNAL` s
  and at each blow, lying down, rising and the end, with energy, measure, the contacts' price paid, the blows' count
  and lying; its last measure is the life's. A week runs without the flat-world double (`--no-flat`, `pc/teacher.sh` at `LEN=604800`).
- The report: `python -m spider.legs_report ROWS...` refuses an incomplete or mixed set (a missing cell or arena,
  a repeated or training seed, mixed config or commit, uncommitted code) unless `--partial`; the verdict a cell
  needs no death, the measure's lower bound above 0 and blows a day at most 1 by both Poisson's exact bound and a
  bootstrap over weeks; the screening (validation, 2 h) every cell's lower bound above 0 with no death and the pooled
  blows a day at most 1. Each look at the test is appended to `runs/test-uses.tsv`.
- `still` and `lie` in MuJoCo: `IDLE=still|lie pc/teacher.sh legs` (`body3d teacher --idle`) on the same arenas.
  On six legs `still` treads in place and drifts into the furniture (tens to hundreds of blows on half the arenas of
  2000100 on), so `lie` is the do-nothing line to beat.
- The first oracle (the ceiling, never judged): `body3d teacher oracle-legs` (`oracle.LegsOracle`) knows the flat,
  the mats, which give charge and its true pose (not the odometry's, which drifts metres pushing a chair's leg).
- Machines: only pc1 and pc2 (they match to the last bit); the Mac differs in the last bit of a sine, and the
  chairs' traps grow that into other lives.
- Code: 1c72bbb (`forage2d.Blows`: a blow the start of a contact at 0.05 m/s or more along its normal, contacts
  less than 1 s apart one blow, at most one a chain, the first hard start; `forage2d.TOUCH` times
  `forage2d.walking_drain` a second touching awake; every post of the flat outside its boxes solid in MuJoCo, no
  margin on six legs; `spider.legs_report`'s verdict only on lives of 604800 s, by the 95 % intervals). c8498ed
  (the world above: battery, charge, start, mats; the posts jutting out of a box solid too; the blows a day pooled,
  the verdict's by Poisson's exact bound, no death and all 16 arenas a cell; validation apart; exp466).

## Priorities

Prefer a walking skeleton over polishing one layer: get every layer working together in its simplest form (the wiki's
Goals and plan; issue #5), then improve the layer that limits it most. The simulation leads and the robot follows: build
the skeleton in the model first and see how far the best brains can take the robot there; the robot runs what the model
shows to be interesting, or what the model needs from it to go on, and closes the gap between the two step by step.
Running dull behaviour on the robot is as dull as it sounds.

Beyond the current stage (above: one fixed kind of flat, mats that stay put), the model's worlds need not be as plain
as the room: several levels, ramps and stairs, varied obstacles, other actors
(prey, rivals, a "person"), an environment that changes, and worlds that grow harder as the brains get better (open-
ended, as in POET, arXiv:1901.01753, and OMNI-EPIC, arXiv:2405.15568). Building such a world for real is worth it only
when the model cannot go on without what the real world would tell it, or when a result in the model is so good that we
want to see it for real.

Keeping the hardware (the Mac, the PC) busy is not a goal in itself: the goal is to move toward the aim as fast as
possible, and every run should answer a question that decides the next step (no filler runs). Idle hardware is a
symptom: either we know what to do and forgot to share the work out between the machines, or we don't know what to do
next. Then compare the aim with where we are: have we reached it, and if not, what next.

Every experiment compares against doing nothing: a robot that stands still (`planner2d score` prints it as `still`).
A behaviour that does not beat standing does not pay, and evolution will find standing instead (experiments 12–13
lost runs to this: a store as long as the episode made waiting the optimum).

New goals go into the world, not into the score (the wiki's Lessons, 29): the judge stays energy kept and deaths, and a
behaviour is wanted by making the world pay for it (plates that move or run dry, doors that close), not by a reward
of its own for novelty, metres or surprise. The means may be hand-made (a teacher's rule), the judge may not; what
energy cannot pay within a life is measured apart (blinded films), not rewarded.

An experiment (a change on the largest cause, or a diagnosis with its decision and budget) is written into the wiki's
Experiments (Question, Why, Setup and Expected with checkable numbers, marked planned) before it runs, and completed
when it has run; an idea off the largest cause becomes an issue (label `experiment`). When it is done it gets Actual, opening with a verdict
against Expected (met, partly or not, and where it differs), and Lessons.

The wiki's Plan page lists what is being done now, one line an item (an experiment, a tool, a robot session). When an
item ends, its result is applied or dropped (a bug found, or the item no longer relevant), it moves to the page's log
with one line saying why, and the plan is updated: items added or removed. A waiting item may be changed freely; a
running or closed one does not change its meaning: to change one, close it as replaced and open a new item with the
next free number, each pointing to the other. Keep the page current whenever an item starts or ends; it is where the
user sees the plan.

Before planning the next experiments, look through the open issues (`gh issue list`): ideas parked there are easily
forgotten, and one may now be the best next step. Read the wiki's Lessons page (the project's lessons so far: add one
there when it holds beyond a single experiment), the Lessons of the recent experiments in the wiki's Experiments
and the prioritised list in Goals-and-plan ("Methods to try"); update that list when an experiment settles one of its
items. Look also at recent research on the question (arXiv, e.g. open-ended learning, curricula, intrinsic motivation,
recurrent memory), and note what it suggests in Goals-and-plan ("Methods to try", the one place for the literature, each
method with its links and what we found when we tried it) and in the experiment's Why: a method someone has shown to
work beats one we invent.

Films serve the failure analysis, on training arenas only (never validation or test) (`spider.film2d`; for planner2d brains in the dock world
`python -m spider.planner2d film BRAIN ARENA GIF`, with the plates and blows, and with score's `--episodes` (and
`--first`) the episode score ran, as alone an arena draws other noise; in 3D, on six legs in MuJoCo, a teacher in a
flat with `python -m spider.body3d teacher [--follow] <planner2d film's arguments, its GIF an MP4>` (`pc/teacher.sh
legs` runs it on many arenas, a TSV row each), a brain in the dock world with
`python -m spider.forage BRAIN gaits/omni5.npz ARENA OUT.mp4 --speed 20 --size 720 480 --distance 4.9 --elevation -70`,
made a GIF with ffmpeg's `palettegen`/`paletteuse`, which keeps the plates' yellow; a GIF in `films/` shown in the wiki
with a caption), failures included, a good arena and the typical failures: the user reads behaviour from films, not
numbers, and ideas come from watching (the wanderer's did).

## Choosing methods

Evolution is not a goal in itself, and no method is ruled out: use whatever works best, and compare where in doubt.
Gradient descent suits what has a right answer to learn from (the servo model, a predictor of the future, distilling
brains into one); evolution suits behaviour judged only by its outcome over a walk; reinforcement learning (e.g. PPO in
massively parallel simulation, the state of the art for legged walking) is a full peer of both, not only a fallback.

Before solving a problem, or a part of one, check whether it has been solved already: a library (as GTSAM for a pose
graph), a known model (as a sonar's inverse sensor model), a tool (as `evo` for trajectory errors) or a paper with the
idea. Take what fits, port what cannot be a dependency (the simulation's hot loop is numba), and write our own only
where nothing fits, saying why in the experiment's Why or the issue. Note what was found in Goals-and-plan ("Methods to
try").

## Tests

`PYTHONPATH=. .venv/bin/python -m pytest tests -q` (about four minutes; `tests/test_brains.py`) pins the behaviour of a
flat reflex and the oracle to the last digit, checks every agent and flag runs, that the compiled reflex matches the
torch one, that the reflex's map follows its path and that `--camera-near` changes what the camera puts in the maps.
Run it before committing a change to `spider/` and on each machine before launching runs there (a stale numba cache
changes the pinned numbers). Pair only runs made on machines that match: pc1 and pc2 match to the last bit, but the
Mac (arm64) differs from them in the last bit of a sine, which a chaotic arena can grow into another episode (the
wiki's exp98 and exp101). Add a test when fixing a bug that one would have caught; when a behaviour change is meant,
pin the new numbers in the same commit. A bug found in passing is fixed at once, or, if the fix is big, becomes an
issue (label `bug`); either way, the wiki notes which results it spoiled.

## Computing

Long runs go through a pueue queue on the Mac, pc1 and pc2 (the wiki's Computing-on-PCs): `pc/submit.sh HOST ...`
queues one, `pc/status.sh` shows the queues, `pc/pull.sh HOST...` brings a PC to the Mac's HEAD (push it first), and
`pc/gate.py` starts a run only when its threads and memory fit. Give every run the threads it really takes; MuJoCo,
numba and torch start a thread per core unless `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` and `--threads` say otherwise
(a full-life MuJoCo check once ran 55 threads a worker and had to be stopped, exp239). A PC with no work and nobody at
it sleeps after 30 minutes (`pc/awake.ps1`), and ssh wakes it (`pc/wake.sh`, about 15 s): work outside pueue that uses
under 2 cores and 60 W of GPU needs `%USERPROFILE%\spider\awake.hold` to keep the PC awake.

## Documentation and GitHub

The README is the shop window: what the project is, the highlights with their pictures, the gaits to use and how to run
it. Details and every experiment with its numbers go to the wiki (clone
`https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain.wiki.git`, one Markdown file per page, `Home.md` lists
them); a result worth showing also gets a line in the README's highlights. GitHub shows only the first 512,000 bytes of
a wiki page: when Experiments nears that, move its oldest 50 to a page of their own (as `Experiments-51-to-100`; two of
25, as `Experiments-126-to-150`, when 50 would near it too) and repoint the links, the issues' comments' too. Before
pushing the wiki, `python -m spider.wiki_check WIKI --issues` finds a page near that, a link that no longer resolves (as
when a heading gains its verdict) and, among the lines not pushed yet, one longer than 120 characters (but an image's or
a table's row or a line of one word, as a long link) or a wrapped line that GitHub would show as a list item, a quote or
a heading, and a Plan row against the Plan's rules (a number reused or lost, a status out of place, an expN or #N that
is not there). Anything worth coming back to becomes an issue (labels `experiment`, `hardware`, `walking-skeleton`).

## Time on the robot

Prepare it as a session: the steps in `robot/session.py`, checked first against the model with `robot/sim_robot.py`
(`--sim`), copied with `robot/deploy.sh`, summed up with `robot/session_report.py` (wiki, Robot sessions).

## Looking after the robot

The servos (Hiwonder LX-224HV, 11.1 V bus servos; replacements are sold singly, but only the HV model fits) wear out,
and a long experiment can overheat them. During any experiment longer than a few walks:

- Read the temperature and voltage of every servo between runs (the SDK in
  `/usr/local/lib/python3.11/dist-packages/common-1.0-py3.11.egg/common/ros_robot_controller_sdk.py`, e.g.
  `bus_servo_read_temp`), log them with the run, and pause while any servo is hot (well before its over-temperature
  protection trips, about 85 °C), with the servos released (`walk_brain.py` lies down after a walk).
- Watch the supply voltage (`robot/shutdown.py`'s `battery`); on the battery, stop at 11.1 V.
- Prefer smooth brains (`--smooth`): jerky commands wear the gears and draw current spikes.
- Note a servo whose tracking error or temperature keeps growing compared with the others: it is wearing out.

## The stand

Improve the stand when it becomes the bottleneck, not before. So far:

- The overhead camera is an iPhone (Continuity Camera, locked) on a tripod high above the floor the robot walks on,
  its widest lens (Apple's 0.5x): 1920 × 1440 at about 24 fps; from about 1.3 m it sees about 3.5 × 2.7 m of floor.
  Record with `robot/overhead_rec.swift` (CAMERA iPhone). An AprilTag (tag36h11, id 1, 64 mm) on the claw gives the
  body's true heading in each frame (the wiki's Robot sessions). The webcams (a Logitech Brio 305, a Canyon CNS-CWC5)
  are no longer used: the iPhone's picture is better.
- A bench power supply (OWON SPE3103, issue #2, the wiki's Power-supply) is bought but not connected yet: the robot
  still runs on its battery.

## Filming walks

Bring the robot back to the start yourself between filmed walks instead of asking the user: find where it is and which
way it faces in a frame from the overhead camera, walk it back with a learned brain (more tests on the real robot do no
harm: omni2 can go any way and turn), then fine-tune its place with the stock gait (`robot/walk_sdk.py`) or a few short
commands. Ask the user only when it is stuck, has fallen or is out of the frame.
