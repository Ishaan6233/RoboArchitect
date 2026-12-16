from __future__ import annotations

import sys
from typing import Mapping

from roboarchitect.harness.motion import make_controller
from roboarchitect.inputs import CODE_ROOT, Setup

from auxiliary.common import MODELS


REVISION_PROMPT = (
    "You are a robotics engineer. Your job is to improve one Python program, `harness.py`, which is the robot's control agent: every step of an episode it receives what the robot can see and returns the numbers that move the robot. An episode is one attempt at one task, from reset until the robot succeeds or runs out of steps.\n"
    '\n'
    'Several frozen models are available to `harness.py`. One is a robot policy, trained to turn a camera picture plus a task sentence into robot motion; the others see or read. You cannot change any of them and you must not train or fine-tune anything. How you use them, and whether you use them at all, is yours to decide: the numbers you return can come from a model, from arithmetic you wrote, or from any mixture.\n'
    '\n'
    'Everything between the observation arriving and the action leaving is yours to change.\n'
    '\n'
    '\n'
    '<<AIM>>\n'
    '\n'
    'How much you change is your call -- one line or a rewrite. Write a short note of what you changed and why into `../workspace/CHANGES.md`: what you saw in the recordings, what you concluded, and what you did about it. Finish by saying the same thing in your last message.\n'
    '\n'
    '## Runtime harness: ground, predict, correct and verify\n'
    'Develop a harness around the frozen robot policy that preserves its competent behavior and recovers failures through observation-grounded checks and code corrections. There is no separate learned or ready-made manipulation-skill library and no supplied high-level GRASP or PLACE controller. A grasp-pose proposal model, where available, does not execute a grasp. Write any needed corrective control routines yourself within harness.py using the actual observations, ActionChunks and available geometry and motion helpers; do not train additional policies or assume hidden controllers. The required flow in act is observation -> scene/entities and current goal -> available policy proposal and corrective alternatives -> predicted effects -> selected action prefix -> fresh observation -> verification and belief updates. You choose the data structures and function names. These mechanisms must affect control decisions and goal tracking, not merely produce records.\n'
    '\n'
    "Our harness serves instructions and instances discovered at runtime. Derive goals, required quantities, relations and dependencies from the current instruction; do not introduce per-task programs, a benchmark-task router or object-specific controller parameters. Ground and check the policy action that can actually execute, pass it through when supported, and use bounded sensing or a code correction when evidence justifies it. The policy and corrections share the same scene estimates and outcome checks. Use only this setup's actual interfaces; do not assume a supplied joint-space planner, robot model or hidden policy continuation.\n\nKeep semantic identity, geometric location and physical attachment as separate claims. At a consequential interaction, bind the active instruction role to an observed instance using relevant semantic evidence as well as geometry. Proximity to the policy trajectory, an available grasp, a shared destination or being the first unfilled goal does not establish that an entity belongs to the requested object set. An unlabelled component may be tracked geometrically but remains semantically unbound; do not silently give it the next requested name. Unknown identity alone does not prove that the policy is wrong. Use bounded sensing, reobservation or an action justified by the available evidence; do not certify an unknown identity or wait indefinitely for a label. Resolve membership in the requested instance set before it justifies a corrective pickup or a completed goal. Respect quantities and dependencies; when the instruction permits either order, another unresolved goal is a valid choice, not a wrong-object error just because it was listed later.\n\nCheck task correctness separately from mechanical feasibility. A smooth, collision-free approach to a confirmed wrong object or a release at the wrong destination is a task contradiction even without a jam. Check the actual available policy prefix and observed interaction against the current source, destination, relation and dependencies. Allow legitimate intermediate motions and detours; neither moving closer nor moving farther alone decides task correctness.\n"
    '\n'
    '1. Objects as 3D entities. Purpose: let policy checks and corrective control use measured shape, pose and contact geometry across layouts and viewpoints. An entity contains supported 3D points or a compact geometric model, position and extent, observable local axes or orientation, relevant contact parts, and an episode-local identity. Keep its coordinate frame, units, source cameras/steps, uncertainty and observed, predicted or unknown state. A single centre or a record named entity is insufficient. Contact targets, grasp width and clearance, and placement reference points must be computed from these entities and robot geometry.\n'
    '\n'
    "Where calibrated depth exists, transform valid depth from the available views into a common frame, checking registration and each camera's optical convention. Separate supported robot geometry, support surfaces and other obstacles. Fit support geometry where observable; removing a plane must not erase a required contact surface. Keep obstacles outside the instruction's named entities: an unnamed object can block a gripper or payload. Robot removal requires a supported mask or calibrated robot geometry, not deletion of everything near the hand. Use supplied camera poses, checking their consistency before estimating replacements. If needed robot or sensing interfaces are absent, state the narrower supported scope; do not invent metric geometry, joint state or calibration.\n"
    '\n'
    'Associate perception candidates with object-supported depth and retain competing identities where evidence disagrees. Test mask boundaries and depth discontinuities: a correctly selected pixel can become a background estimate after neighborhood averaging. Flag unreliable boundary samples and the resulting uncertainty; discarding them does not certify free space. Preserve small objects and thin obstacles when sampling. A mask measures only visible surfaces. Add connected scene points to an entity only with supported instance association and visibility checks; never absorb points that the source camera sees outside its mask. Geometry can reject an inconsistent candidate but cannot prove semantic identity. Avoid silently replacing supported evidence with a conflicting fallback; unresolved candidates require bounded reobservation or an explicitly uncertain decision.\n'
    '\n'
    'Maintain object permanence as a belief with provenance. A missed detection alone does not delete an entity, and keeping an old estimate does not make it a fresh observation. A camera seeing beyond the expected visible surface is evidence against it. Refresh associations and geometry when observations support motion or a changed view. Represent a held entity by a hand-to-object transform whose predicted motion is conditional on attachment; do not label a rigidly propagated cloud as observed. Resolve required distinct instances explicitly and invalidate dependent goals when their supports change.\n'
    '\n'
    '2. Scene-dependent choices. Purpose: choose whether to follow the policy, sense again or apply a correction from current geometry and goals, rather than fixed development-scene choices. Implement an internal BEST(options, continuation, cost) operation or its equivalent. Each option names the goal, entity arguments, geometric parameters, expected observable effect and available continuation. Generate a bounded set of relevant alternatives from measured geometry and model proposals. For code corrections, supply the continuation through the subgoal taken over and preview it on a copy of the scene and supported robot state, advancing the copy after each imagined motion. For the policy, evaluate only its actually available prefix and a calibrated short-horizon effect prediction; do not invent the rest of its plan or declare its eventual success from that prefix.\n'
    '\n'
    "Use look-ahead to compare the code corrections. Compare a correction with the policy over a common validated horizon or supported postcondition, keeping unknown policy outcomes explicit. Do not score one policy action as a cheaper complete solution than a full correction, or equate a predicted corrective subgoal with the policy's unobserved future task completion.\n"
    '\n'
    'Reject a continuation when a supported check finds no valid path, a gripper opening misfit, a swept-volume collision or an unsatisfied destination constraint. Include the held payload and changes of orientation and closure in applicable checks; intended contact needs a phase-specific contact region. Record coverage and unsupported checks: a workspace bound or gripper-level check does not establish inverse kinematics, self-collision or whole-arm clearance. If a travel-height, workspace or budget bound prevents clearance, reject or revise the continuation; clipping a colliding waypoint into bounds is not a solution. Rank the remaining options by declared goal progress, uncertainty and remaining cost, with explicit tie handling, and retain alternatives as fallbacks. Execute a bounded prefix, observe again, and invalidate the choice when its supports change.\n\nChoose travel limits, phase budgets and retry conditions from supported reachability, scene geometry, observed progress and the episode budget where it is actually exposed. If no horizon or remaining-budget interface is supplied, use a declared, bounded operational budget calibrated on permitted training cases; do not invent a horizon field or assume one development horizon applies everywhere. Calibrated robot limits remain constraints; a single short-distance bound or fixed number of attempts must not substitute for testing whether the instruction-bound target and continuation are reachable. A short corrective prefix can be one part of a longer observed-and-replanned recovery. On failure, distinguish missing evidence, an inadequate candidate set, true infeasibility and exhausted time, and change the supported alternative when new evidence warrants it.\n'
    '\n'
    "If no option is supported, distinguish inconsistent grounding from missing geometry, limited planning and budget exhaustion. Re-ground with another candidate only when the evidence warrants it, with bounded attempts. A task being feasible does not prove the current planner can find a plan; a feasible plan does not prove the selected object's identity. Unknown space is not certified free space.\n"
    '\n'
    "3. Shared prediction and execution logic. Purpose: make a proposed code correction and the command actually returned use the same geometry and control construction. Implement reusable control routines for the evidenced failure modes inside this one file; their inputs are runtime goals, entities and robot readings. These routines are ordinary code you write, not calls to an assumed manipulation-skill library. Each declares its prerequisites, candidate parameters, conditional geometric effect, expected measurements and bounded recovery options. If taking over a grasp, derive an applicable contact pose, opening and approach from observed geometry or available grasp proposals and implement the motion, closure and retention checks. If taking over placement, compute a hand target from the held object's reference point and current hand-to-object transform, then implement release and verification. Other corrections use supported motion and contact conditions; do not force all goals into grasp-carry-release or build unrelated controllers.\n"
    '\n'
    'Use the same motion construction and constraint routines in preview and execution: identical targets, frames, transforms, action conversion, limits and controller settings. Preview operates on isolated copies, returns the proposed prefix and conditional state changes, and must not move the robot, advance the live policy stream, change controller history or write episode memory. Helpers may mutate their own state, so read them and isolate that state during preview. Reuse the selected construction for the returned ActionChunk. Changes to observations, parameters, policy output or refresh state require a new check. Matching command prefixes is necessary but does not certify physical effects: calibrate the short-horizon effect predictor against observed pose changes, measure its errors and retain uncertainty near contact.\n'
    '\n'
    'The imagined world is geometric and kinematic. A hypothesized attached object may move with the hand and a released object may be predicted to reach support, but contact, friction, slips, settling and articulated dynamics remain unsupported unless measured. Articulated paths need observation-supported geometry rather than a typed task recipe. Use a motion planner only where its required robot model, state and interfaces are available; otherwise implement and validate the supported geometric/controller scope. That limitation does not excuse ignoring observable gripper or payload obstacles.\n'
    '\n'
    'Inspect the policy behavior that can actually execute. Use an exact prefix only if the API exposes it; a separately sampled continuation does not describe the live stream. Otherwise check the available action with a calibrated short-horizon predictor and state what remains unknown. A prefix with no relevant transition is not proof of failure, and a valid detour or intermediate contact need not approach the final target directly. Intervene on supported contradictions and measure false interventions. Before the first corrective action, define the failed task transition and the measured condition that would resolve it. If the failure is a wrong-object or missed pickup, resolving it requires acquiring and retaining the correct instruction-bound instance; an open approach is an intermediate step. If the failure is a wrong delivery, resolving it requires the correct object at the instruction-derived destination relation, with release and outcome checks where applicable. Derive controllers and targets from the runtime entities and relation; do not assume a supplied manipulation skill. Narrow assistance is allowed, but label it as assistance and do not redefine the failed transition as merely reaching a nearby waypoint. Define hand-back readiness from measured robot/object state and test it on matched training challenge rollouts, including separate confirmation cases, where the policy actually completes the remaining transition. Bounded exploratory hand-backs are allowed during training to test this hypothesis; until supported by repeated cases, label the condition unvalidated and never count hand-back itself as successful recovery. If the same hand-back condition repeatedly fails, revise that condition or continue supported corrective control through the failed transition instead of repeating the same approach. Keep bounded fallback behavior when identity, geometry or control is unsupported. Before hand-back, refresh stale policy state where supported, recheck the replacement prefix and monitor later completion. Report intermediate progress separately from native final task success. Follow the policy-call continuity rule below throughout takeover.\n'
    '\n'
    '4. Depth-based outcome verification. Purpose: test whether execution produced the predicted physical change while distinguishing visible contradiction from lack of visibility. Define the instruction-derived postcondition and predicted post-action geometry before acting. After a consequential action, after each grasp and before each placement, compare that tracked geometry with fresh observations before relying on it. Do not replace the prediction with a new detection and then verify the detection against itself; refresh disputed identity separately.\n'
    '\n'
    'Project supported predicted points into each calibrated current view. Compare positive camera-axis depth d_pred with valid observed depth d_obs using a tolerance calibrated on permitted training measurements. Agreement within tolerance supports the surface. d_obs farther than d_pred plus tolerance contradicts an expected visible surface: the camera sees beyond it. A nearer surface occludes that point, leaving it unknown. Invalid depth, points outside the image or behind the camera, insufficient support and unresolved view conflicts also leave the relevant claim unknown. Keep the comparison tolerance in axial-depth units; a Euclidean-range residual changes with viewing angle. Aggregate entity-level evidence and visible coverage across views; one agreeing point or unknown evidence cannot verify an object or goal.\n'
    '\n'
    "For grasp retention, combine evidence at the object's old and predicted carried locations with calibrated finger readings and observed object motion relative to the hand. Source disappearance under hand occlusion or a closure command alone does not establish attachment. Before each placement, re-estimate the in-hand pose from the carried geometry and fresh depth so slips and rotations change the object-to-hand transform and the hand target. Use a bounded search over geometry-supported pose alternatives, such as pivots or translations along calibrated gripper axes, scoring agreement, contradiction and visible coverage. A contradicted estimate must be reconsidered; a supported estimate should change only with stronger measured evidence. An all-occluded search has no verified winner. Keep unresolved pose uncertainty and use bounded sensing or a supported alternative instead of asserting a precise placement pose.\n"
    '\n'
    "After release, verify the object's observed footprint, support or containment and instruction-derived destination relation; a hand over a target or a hypothetical gravity drop does not establish placement. Depth agreement supports surface geometry, not semantic identity, attachment, articulation or settling by itself. Combine the evidence relevant to each postcondition. A contradicted outcome reopens its goal and dependent goals and triggers bounded recovery. Unknown stays unknown while the controller chooses bounded sensing or supported action; do not stall indefinitely or mark uncertainty as success. Where depth is unavailable, use the available evidence and report depth verification unsupported. Internal verdicts never replace native task evaluation.\n"
    '\n'
    '5. Record the same computations that control the robot. Use tools.record(event_type, status, detail, result=...) at meaningful boundaries and belief changes; status is one of started, ok, optional_error, infrastructure_error, triggered or skipped. Link entity, goal, choice and verification identifiers and observation steps. Grounding records carry provenance, compact geometry and uncertainty. Decision records include every considered option, its continuation, predicted state/effect, feasibility, checked and unsupported constraints, cost, rejection reason and chosen prefix. Verification records include predicted versus observed measurements, coverage, verdict, in-hand pose-search evidence where relevant, and belief/goal updates. The action trace records the returned action; check that it matches the chosen prefix. Keep results compact and within EVENT_RESULT_MAX_* in roboarchitect/harness/api.py; do not dump unbounded clouds or repeat the scene every step. Logging a label does not establish the mechanism ran.\n'
    '\n'
    '## Offline qualification of the harness mechanisms\n'
    'Develop and test the implementation reached through act. First inspect recordings and group failures as software errors, perception/association, planning, command/execution mismatch, grasp retention, or incomplete goals/hand-back. Trace the first failed transition through the scene, options, selected commands and verification. Change the shared mechanism that explains the evidence and test a stated hypothesis; repeated detection improvements without completion require a different diagnosis. Use failures to prioritize development while retaining successful cases and valid policy behavior in regression checks.\n'
    '\n'
    'Fix adversarial cases and expected behavior before editing, using permitted training data and independent labels. For entities, test equal centres with changed shape/orientation, background around a small object, thin obstacles, wrong or absent instances, missed detections and consistent camera-frame changes. For choices, block a route with an unnamed obstacle while another remains available, and include an option with a feasible first motion but an infeasible later motion. Check the executed continuation or refusal, not just a changed target label. Candidate order must not change non-tied costs and rankings. Include valid detours that should pass.\n\nInclude behavioral counterexamples reached through act: an unrequested object close to the hand while requested objects share one destination; a smooth policy approach to a confirmed wrong instance; a correct-instance approach followed by an empty or partial grasp; a retained correct instance approaching the wrong destination; and a feasible goal that needs a different route or more than the first local correction. Include an ordinary valid detour that should pass. Specify the expected identity, transition and final outcome before changing code. Include controls with unknown identity and multiple valid goal orders so an overly strict label or ordering rule cannot pass by stopping competent behavior. Test physical failures through the available live evaluation interfaces; if an interface or run is missing, report that gap instead of substituting an invented simulator API or a synthetic success. Use independent offline training labels for scoring, never as runtime harness inputs. Physical scene changes must be valid and preserve the native task goal.\n'
    '\n'
    'For shared logic, snapshot nested entity arrays, controller history, exposed policy state and memory around preview. Test state preservation and prefix equality under applicable clipping, rotation, refresh and observation changes. Separately test a stall or partial execution to reveal wrong physical predictions. For depth, include both optical conventions, oblique and image-edge projections, invalid depth, partial support, conflicting views and hand occlusion. Include an object that slips or rotates in the hand: the placement hand target must compensate for the observed object reference pose. Validate the tests with deliberately faulty variants: centroid-only geometry, fixed choices, live preview mutation, commands treated as effects, hand-centred placement despite object slip, and occlusion treated as success. Observation tests and mutation checks do not by themselves prove recovery.\n'
    '\n'
    'In CHANGES.md, link implementation paths and supporting episodes/steps to each changed mechanism. Report exercised coverage, independent grounding errors and usable coverage, false interventions, physical prediction errors, verified subgoal completion and paired final task outcomes on matched clean and challenge cases. Count missing and errored cases, report denominators and run-to-run variation, and distinguish unsupported interfaces from unexercised code. Final episode success does not label every intermediate condition. Repeated answers sharing a source are correlated evidence, and repeated runs of one scene are not additional independent scenes. Demonstrate that relevant scene changes affect decisions while consistent coordinate-frame changes preserve them. Schema-valid traces, unused branches and imagined successful states are not closed-loop evidence.\n'
    '\n'
    "Treat as an assumption anything this episode's instruction, observations or setup facts do not establish. Derive thresholds from permitted training evidence and calibration from the setup and actual APIs. Reserve independent training cases or perturbation seeds for confirmation rather than tuning on the confirmation result. Never use held-out outcomes or external experiment results to select revisions, and never feed offline privileged scoring labels into the runtime harness. Implement shared mechanisms over runtime goals and observed instances, with no task lookup tables or task-specific controller recipes.\n"
    '\n'
    '## The one file that runs, and where everything else goes\n'
    '`harness.py` in your current directory is the whole robot agent, and it is the only file that runs. Edit it in place. Keep the agent in that one file only.\n'
    '\n'
    'Keep `create_harness()`, the `HARNESS_CONFIG` dict and the `act(request, tools)` signature. `HARNESS_CONFIG` keeps its two lists, and no name may be in both. A name in `required_capabilities` is loaded every time. A name in `optional_capabilities` is loaded only when your file mentions it. A name in neither is never loaded and calling it fails. `"vla"` is the robot policy and follows the same rule, so move it to `optional_capabilities` if you stop calling it.\n'
    '\n'
    'Everything else you produce -- notes, analysis scripts, plots, extracted data, rendered pictures -- goes in `../workspace/`. That folder is yours, put scratch files there rather than in `/tmp`.\n'
    '\n'
    '<<ACROSS_EPISODES>>\n'
    '\n'
    '\n'
    '## The interface (read `harness.py` first)\n'
    "`act(request, tools)` is called once per step and must return exactly one `ActionChunk`. Its `spec` must be this setup's own action spec. Its `start_step` must equal `request.observation.step_index`. Its values must obey this setup's limits, which the last section lists. The class is defined in `roboarchitect/protocol/action.py`.\n"
    '\n'
    '`request.observation` is everything the robot can see this step:\n'
    '  - `.instruction` -- the task sentence, word for word as the task gives it.\n'
    '  - `.cameras` -- a mapping from camera name to a camera picture.\n'
    "  - `.proprioception` -- the robot's own readings, typically its gripper pose and how open the gripper is. Which entries exist depends on the setup. Look one up by name with `.by_name(...)`, or read `.vectors`, where each entry has a `.spec` describing what its numbers mean and `.values` holding them.\n"
    '  - `.step_index` -- which step of the episode this is.\n'
    'There is nothing else in it. No object positions, no goal, no score.\n'
    '\n'
    "Each camera has `.rgb` (uint8, height x width x 3). Where this setup has depth sensing it also has `.depth_m` (float32, height x width, in metres, one value per colour pixel), `.depth_valid`, `.intrinsics` (3x3) and `.camera_to_world` (4x4). Those four together let you turn a pixel into a point in the robot's own coordinates.\n"
    '\n'
    'The exact definitions are in `roboarchitect/harness/api.py` (the request and result types), `roboarchitect/harness/tools.py` (the `tools` object) and `roboarchitect/protocol/observation.py` (the observation). Read them rather than guessing.\n'
    '\n'
    '\n'
    '## The models you can call\n'
    'Every call goes through the `tools` object. `roboarchitect/harness/tools.py` is the implementation and `roboarchitect/harness/api.py` holds every request and result type, with the exact fields and the checks each one applies. Read both before writing a call.\n'
    '\n'
    '- `tools.vla(...)` -- the robot policy. You can build the whole agent around it, use it on some steps only, or never call it at all. Three of its arguments are worth knowing about before you read the file:\n'
    '  - `instruction=` is the sentence the policy is given. The policy service feeds it to the model only on a step where it actually runs the model, so changing the text on any other step does nothing until then. See `refresh` next, and read `policies/` for the service this setup uses.\n'
    "  - `refresh=True` throws away whatever the policy service had left over and makes it run the model again on this step's picture. The service runs the model once, gets several future actions back, and hands them out one per step; that is why a new instruction can sit unused for several steps. A refresh is a change in behaviour, not just a recomputation: anything the discarded actions were carrying is gone with them.\n"
    "  - `context=` is a tuple of strings sent to the policy service. It is ignored unless the last section says this setup's policy reads it.\n"
    '  - If you want the policy to know something, it has to be in the instruction text or in the observation.\n'
    '\n'
    '- `tools.vision(...)` -- a text model that can see pictures. Describe a scene, compare two views, judge whether something is done.\n'
    '\n'
    '- `tools.language(...)` -- a text model. It cannot see pictures.\n'
    '\n'
    '- `tools.detect(...)` -- an object detector. Give it a picture and words; it returns boxes with labels and scores.\n'
    '\n'
    '- `tools.point(...)` -- a pointer. Give it a picture and an instruction; it returns pixel coordinates.\n'
    '\n'
    '- `tools.segment(...)` -- a segmenter. Give it a picture and at least one box or point; it returns outlines.\n'
    '\n'
    'Check with `tools.has("detection")` and so on before calling; the last section lists which models are available here. Calling one that is not running raises `ToolUnavailableError`, and so does a call that fails for any other reason, such as a timeout or a malformed request. Any exception that escapes `act` ends that episode and it counts as a failure, so guard your calls.\n'
    '\n'
    "`tools.record(event_type, status, detail, capability, result)` writes a line into this episode's recording. Every model call is recorded for you, answer included, so you do not have to log those yourself -- use `record` for your own decisions: what you concluded, what you chose to do, and why.\n"
    '\n'
    '\n'
    '## Two ready-made modules you can import\n'
    'Your harness runs with this project on its import path, so `from roboarchitect...` works. numpy and PIL are available; no simulator package and no PyYAML are, so `benchmarks` and `policies` will not import. Two modules are there for you to use, and both are plain arithmetic with no hidden state.\n'
    '\n'
    "- `roboarchitect.harness.geometry` -- turns a pixel into a point in the robot's own coordinates, and back. Call `has_3d(camera)` first: it is False where this setup has no depth. Then `depth_at`, `pixel_to_world`, `world_to_pixel`, `point_cloud`. `pixel_to_world` returns `None` rather than raising when there is no usable depth at that pixel, so check the result. The module already accounts for which way up this setup stores its picture.\n"
    '\n'
    "- `roboarchitect.harness.motion` -- ready-made movement commands you can return instead of a model's answer. `make_controller(spec)` gives you `move_to`, `nudge`, `hold` and `set_gripper`; each returns a float32 array of action numbers for one step, which you wrap in an `ActionChunk` yourself. `make_controller` returns `None` where the action layout is not one it can drive, so check for that; the last section says whether it can drive this setup. On a setup whose action is a change from the current pose these commands leave the wrist rotation alone; on a setup whose action is a target pose they reuse the rotation from the last chunk you passed to `controller.note(chunk)`.\n"
    '\n'
    "These commands are a convenience, not a limit. You may also compute the action numbers yourself and return them, as long as the chunk carries this setup's own spec and its values obey this setup's limits.\n"
    'Read both modules before using them.\n'
    '\n'
    '\n'
    '## If you call the policy, call it on every step\n'
    'The policy service remembers which step it last produced an action for and refuses a request that jumps ahead, with `policy_act: previous action is not observed as executed`. Do not try to remove that check.\n'
    '\n'
    'So there are exactly two shapes that work: call `tools.vla` on every step, and on any step return something else instead of its action if you want to -- or never call it at all for the whole episode. Mixing the two, by calling it, skipping some steps and calling it again, fails every episode. Throwing away an action you asked for costs only the time it took to compute.\n'
    '\n'
    'None of this applies to the other models. You can call or skip those freely, on any step.\n'
    '\n'
    '\n'
    '## The recordings are your evidence\n'
    '`../feedback.json` gives you the folders that hold them.\n'
    '  - `current_harness_recordings` -- the recordings of the `harness.py` you have now, running the whole episode set.\n'
    '  - `stage` -- master (raise success on the training episodes) or generalize (audit assumptions without doing worse).\n'
    '  - `rejected_revision_recordings` -- present only sometimes. It is a change that was already tried and not kept, with its own full recordings in the same shape.\n'
    '\n'
    'Read them yourself with Bash, Grep and Read, and analyse them with python. Each episode folder holds:\n'
    "  - `trace.jsonl` : line 0 names the task, says whether the episode succeeded and how it ended, and lists every camera with its size and the picture file that holds it. Every later line is one step, with `step`, `instruction` (what the policy was given), `action` (the numbers that were returned), `state` (the robot's own readings that step: gripper pose, and where the setup reports it, how far apart the fingers are), `depth` (per camera: how much of the depth picture was usable, and its smallest, middle and largest distance) and `events`.\n"
    "  - Each event is one thing that happened that step. A model call carries `result`, which holds what that model actually answered -- the detector's boxes with labels and scores, the pointer's pixels, a summary of each mask, the text a text model wrote. Events your harness wrote with `tools.record(...)` appear the same way.\n"
    '  - `camera-<name>.mp4` : every rendered frame of that camera for the whole episode. Pull any step out with ffmpeg, for example `ffmpeg -i camera-main.mp4 -vf "select=eq(n\\\\,63)" -vsync 0 -vframes 1 ../workspace/step63.png`, and then open the PNG as an image. Line 0 of the trace names the file for each camera. These are compressed, so a pixel can be off by a shade.\n'
    '  - `episode.json` : whether that episode succeeded, how many steps it took, and exactly which task, scene and seeds it used.\n'
    '  - `benchmark_metrics.json` : extra measurements for that episode, on the setups that produce any. Many produce none, so do not assume this file exists.\n'
    '\n'
    '\n'
    '## Running the simulator yourself\n'
    'You can re-run any recorded episode in the simulator and look at whatever you like. It reads the task, scene and seeds from `episode.json` and the actions from `trace.jsonl`, so it repeats the episode that was recorded. The last section gives the exact command for this setup.\n'
    '\n'
    '\n'
    '## Rules your harness has to follow\n'
    "- While you work you may read anything you need: the recordings, the simulator source, the policy code. Keep to this project and the paths `paths.json` names; nothing else on this machine is part of your task. But the harness you ship must not read the simulator's own answers while an episode is running -- no live simulator state, no true object or goal positions, no success check, no expert actions. In practice that means none of `_check_success`, `sim.data`, `body_xpos`, `site_xpos`, `geom_xpos`. Do not smuggle the answer into the harness.\n"
    '\n'
    '- Do not write a solution for the particular tasks in these recordings. A general rule names no particular task and no particular object, and would behave the same way on a task you have never seen. A lookup does not: a table keyed by task name or id, a coordinate you read off a recording and typed in, a special case for one episode. In particular, a place you move the gripper to must be worked out from this episode\'s own observation -- from what the camera sees, from depth, from the robot\'s own readings -- and never typed in as a number. A constant offset is a different thing and is fine: `nudge(observation, (0, 0, 0.03))` means "lift three centimetres from wherever the gripper is now", which behaves the same on any task.\n'
    '\n'
    '- Stop only processes you started. To end an evaluation of your own, send SIGTERM to the evaluation process your own command started; it stops the model servers it launched. Model servers and evaluations you did not start belong to the experiment, and stopping them fails the round. A model server writes its logs into the output folder of the run that started it, so check where its logs go before treating it as yours.\n'
    '\n'
    '- Do not change how success is decided or how the result is counted. That is not in your file, and reaching for it will not work.\n'
    '\n'
    '\n'
)


AIM_SLOT = "<<AIM>>"

MASTER_AIM = (
    '## What to aim at\n'
    'Make the robot succeed on more episodes by improving its harness around the frozen policy using the four mechanisms below. Study the current code, setup interfaces and recordings before editing. Identify which scene, policy-checking, corrective-control and verification paths already execute and which are missing. Connect those paths to actual actions and goal updates, then group observed failures by mode and address the largest supported cause with a stated hypothesis. Trace execution and grasp-retention failures through to final goal completion, including in episodes that already succeed.\n'
    '\n'
    'Whatever you change must be a general improvement to the robot agent. It has to keep working on tasks and scenes you have never seen, not just the ones in these recordings.\n'
    '\n'
    'Every revision must keep four mechanisms working and exercised within the setup\'s supported scope: objects as 3D entities, scene-dependent choices checked against those entities, shared prediction and execution logic, and outcome verification using depth where available (items 1, 2, 3 and 4 below). In CHANGES.md, report for each one how many training episodes exercised it, how it affected decisions or goal updates, and its errors measured against independent training evidence. Distinguish unsupported interfaces from an implementation that was never exercised; neither permits a claim of validated behavior.\n'
    '\n'
    'Develop on permitted training cases, comparing versions against the same cases and grouping errors by the first failed transition. Shared control or perception changes require regression coverage across the training tasks, including previously successful episodes; failure-focused diagnosis does not remove that requirement. Confirm reusable findings on separate training cases or perturbation seeds, and report unsuccessful attempts and resource limits. Do not spend repeated attempts on the same explanation without new evidence or claim success from a single favorable rollout.\n'
    '\n'
    'How a revision is kept. The experiment evaluates every revision on all training episodes and compares it with the current harness episode by episode. An unchanged replay keeps the recorded outcome; an episode that changes a call or action continues live from the first difference. Changed episodes receive up to five runs per harness from that step, with fewer when many episodes change. A sign-flip test over episode differences decides. Master keeps a revision with statistically supported improvement. This outcome gate does not independently certify mechanism conformance or challenge-set recovery; report that evidence separately. `rejected_revision_comparison` in ../feedback.json gives counts for the last rejected revision.\n'
)

GENERALIZE_AIM = (
    '## What to aim at: generalize\n'
    'Continue from the Stage-1 harness and audit its assumptions about development scenes and policy competence. First list plausible changes in object pose and layout, camera/view conditions, visibility, execution and grasp retention, and identify the shared scene, predictor, correction or verifier expected to handle each. Test or remove those assumptions using permitted training perturbations. Changes must act through mechanisms shared across tasks; a change serving only one task, scene or initial state is not allowed.\n'
    '\n'
    'In ../workspace/CHANGES.md, identify the assumption or measurement problem, its supporting evidence, the general correction and the counterexamples and regressions checked. An equal-score revision can improve instrumentation or remove an unsupported assumption. Held-out outcomes remain unavailable for development and selection.\n'
    '\n'
    'How a revision is kept. The experiment compares all training episodes with the current harness, replaying unchanged behavior and continuing live from changed calls or actions, with up to five runs per changed episode and fewer when many change. Generalize keeps a revision unless the paired sign-flip test finds harm against the current harness or, cumulatively over accepted changes since Stage 1, against the Stage-1 harness. An unchanged call/action stream has zero measured change. This rule permits instrumentation-only revisions and inconclusive regressions; acceptance does not certify the mechanisms or recovery competence. `rejected_revision_comparison` in ../feedback.json gives counts for the last rejected revision.\n'
    '\n'
    'Ordinary training rollouts may leave detection and recovery untested; exercising them is part of this stage. Before revising, fix a training challenge set and reserve separate training cases or perturbation seeds for confirmation, without using held-out evidence. Include goal-preserving scene changes and bounded policy or observation faults that exercise the identified failure, with a known onset and valid behavior that should pass. An image transformation alone does not establish recovery from a physical layout change. Declare what is perturbed and what remains reliable. For a hand-back test, end the temporary policy fault before return; a permanent fault instead tests controller autonomy. Keep native task success and matched initial-state, policy, memory and budget conditions.\n'
    '\n'
    'Run the current and revised harness on the complete fixed clean and challenge sets. Ensure the changed mechanism actually executes live after the perturbation; identical clean replay does not exercise recovery. Report final completion, paired gains and losses, grounding precision and usable coverage, false interventions, detection latency, observed subgoal completion and post-hand-back failures, plus sensing and control cost. Count missing or errored cases as failures and report them. Confirm a proposed benefit on the reserved training cases without tuning on their results; otherwise label it unconfirmed. A no-op revision, a detection-only improvement or unchanged recovery completion cannot support a recovery-gain claim. These results are evidence, not a selection rule: the experiment keeps a revision only by the rule above, which can admit ties and inconclusive regressions and does not enforce recovery improvement. Do not change success accounting from harness.py.\n\nFor each challenge family, link the reached act path and count attempted corrections, correct-instance acquisition, verified retention, hand-backs, post-hand-back failures and native final completions for both harnesses. Show the first unresolved transition and the observed action when a case fails. A feature description, passed geometry test or preserved clean score is not evidence that the new recovery path completes its task. In CHANGES.md, link the actual machine-readable challenge results and mark missing live coverage unvalidated even if the clean-only selection rule accepts the revision. You control harness.py and permitted workspace tests, not the optimizer or its approval rule; these reports do not enforce an additional acceptance gate.\n'
    '\n'
    "Audit all four mechanisms below, including entity geometry and identity, choices under changed scene constraints, agreement between preview and execution, and depth verdicts under visibility changes. Test their assumptions against independent measurements on training episodes and report where an exercised correction improves verified recovery completion. Logging or more confident labels alone do not establish that benefit.\n"
)

ACROSS_EPISODES_SLOT = "<<ACROSS_EPISODES>>"

ACROSS_EPISODES = 'Python values stored on the harness object may or may not survive into the next episode. Clear anything episode-specific in `reset(session_id)`. The one supported way to carry something from one episode to the next is the memory described under "Memory that carries across episodes" below.'


MEMORY_NOTES = (
    "## Memory that carries across episodes\n"
    "Your harness has a memory that survives from one episode to the next.\n"
    "\n"
    "- `tools.remember(key, value)` stores one value under one name. `key` is a string. `value` may be any mixture of numbers, strings, true/false, null, lists and dictionaries whose keys are strings; an array or an image is not one of those. Storing the same name again replaces what was there.\n"
    "- `tools.recall(key)` returns what was stored under that name, or `None` if nothing was.\n"
    "- `tools.memory_keys()` lists the names in use.\n"
    "- `tools.forget(key)` removes one.\n"
    "\n"
    "All the episodes of one evaluation -- one whole pass over the episode set -- share one memory, and it begins empty: the first episodes fill it and the later ones can use it. Episodes run several at a time, so you cannot count on the order in which they write. Nothing carries over into the next evaluation.\n"
    "\n"
    "The memory is saved as `memory.json` beside the recordings, and `../feedback.json` gives the exact paths under `current_harness_memory` and, where there is one, `rejected_revision_memory`. Read it. The recordings tell you what the robot did; this tells you what it remembered, how many times it was read, and how many of those reads found anything.\n"
    "\n"
    "Whether to use the memory at all, what to put in it, and when to read it are yours to decide. What you store follows the same rule as everything else: it must be worked out from what the robot could see, and it must not be an answer written down for a particular task.\n"
)


def tool_facts(setup: Setup) -> list[str]:
    lines: list[str] = []
    served = sorted(setup.available_tools.items())
    missing = sorted(capability for capability, service in setup.tools if service is None)
    if served:
        lines.append("- Models available on this setup: " + ", ".join(f"{capability} = {MODELS[service].model_id}" for capability, service in served) + ". One is loaded only if `HARNESS_CONFIG` lists it and your file mentions it, so name in a `tools.<name>(...)` call, a `tools.has(\"<name>\")` check or one of its request types every model you intend to use. Check with `tools.has(...)` before calling.")
    if missing:
        lines.append("- Never available here (tools.has(...) is False even if you call it, and calling one raises): " + ", ".join(missing) + ".")
    if "grasp" in setup.available_tools:
        lines.append("- The grasp model: give it a picture, that picture's depth, the camera's lens matrix and pose, the camera's optical convention, and a mask of the object, and it returns ranked six-degree-of-freedom grasp poses in the same coordinates the gripper is reported in -- `tools.grasp(GraspRequest(rgb, depth_m, intrinsics, camera_to_world, optical_convention, mask))` -> `GraspResult(.candidates)`, each `GraspCandidate(.pose_world` 4x4`, .score, .width_m)`. Get the mask from the segmenter. It needs depth, and it was trained for this robot's gripper. A pose is where and how to hold the object; moving there is still your job, and on a setup whose action is a change from the current pose the ready-made movement commands will not turn the wrist, so you would have to write the rotation numbers yourself.")
    return lines


def setup_facts(setup: Setup) -> list[str]:
    lines: list[str] = []
    cameras = setup.environment.cameras
    with_depth = [item for item in cameras if item.has_depth]
    camera_list = ", ".join(f"{item.name} ({item.width}x{item.height})" for item in cameras)
    if with_depth:
        upright = "the BOTTOM" if cameras[0].optical_convention == "opengl_rub" else "the TOP"
        lines.append(f"- Cameras: {camera_list}. Depth is on for: " + ", ".join(item.name for item in with_depth) + f". Those cameras carry .depth_m (metres, one value per colour pixel), .depth_valid, .intrinsics and .camera_to_world. Use roboarchitect.harness.geometry rather than projecting by hand -- here row 0 of the stored picture is {upright} of the scene, and the module already accounts for that.")
    else:
        lines.append(f"- Cameras: {camera_list}. There is no depth here: every camera's .depth_m, .intrinsics and .camera_to_world are None, so anything needing a distance in metres cannot work.")
    lines.append(f"- The robot is a {setup.environment.embodiment}.")
    spec = setup.policy.action_spec
    absolute = "absolute" in spec.channel_semantics
    lines.append(
        f"- The action the policy returns, and the action you must return: {len(spec.channel_names)} numbers -- " + ", ".join(spec.channel_names) + ". "
        + ("They are a target pose, not a change from where the gripper is now. " if absolute else "The movement numbers are a change from where the gripper is now, not a destination. ")
        + f"Rotation is {spec.rotation_representation.replace('_', '-')}. "
        + (f"Every value must be between -1 and +1, and one unit means the matching per-channel scale, here {list(spec.controller_output_scale)}, so the first number at 1.0 commands {spec.controller_output_scale[0]} in its own unit. " if spec.value_encoding == "normalized_controller" else "The values are physical, in the units the channels name, and are not clipped to a range. ")
        + ("For the gripper, +1 is closed and -1 is open. " if spec.gripper_convention in ("closed_positive", "binary_closed_one") else "For the gripper, +1 is open and -1 is closed. " if spec.gripper_convention in ("open_positive", "binary_open_one") else "")
        + f"Exactly {setup.policy.execution_count} action(s) execute per step and a chunk may hold at most {setup.policy.chunk_horizon}."
    )
    eef_frames = sorted(
        {item.reference_frame for item in setup.environment.robot_state if item.quantity == "end_effector_pose"}
    )
    if eef_frames:
        lines.append("- The gripper position in observation.proprioception is given in the " + ("same coordinates as the points geometry.pixel_to_world returns and the targets harness.motion takes, so you can compare them directly." if with_depth else f"'{eef_frames[0]}' frame, which is also the frame harness.motion takes targets in. There is no depth here, so a target has to come from proprioception or from your own reasoning about the scene, not from geometry.pixel_to_world, which returns None."))
    controller = make_controller(spec)
    if controller is None:
        lines.append("- Movement commands: roboarchitect.harness.motion does NOT support this action layout, so make_controller(spec) returns None here. Either use the policy's action or compute every number yourself.")
    else:
        lines.append(f"- Movement commands: roboarchitect.harness.motion can drive this setup. Its layout is named '{controller.layout}'; grep that name in harness/motion.py to see exactly how a move is computed. make_controller(chunk.spec) gives you move_to, nudge, hold and set_gripper. You may return one of those instead of the policy's action on any step, and work every destination out from the observation.")
        if not controller.is_delta:
            note = "- Here the action IS a target pose, not a change, so a movement command has to supply a rotation as well. Call controller.note(chunk) with the policy's own chunk each step and it will reuse that rotation."
            if setup.environment.benchmark == "simpler":
                note += f" Do not rely on the rotation the controller works out from the gripper pose here: this setup labels its rotation numbers '{spec.rotation_representation}', but the controller underneath reads those three numbers as a rotation VECTOR."
            lines.append(note)
    if setup.policy.server == "xvla":
        lines.append("- This setup's policy reads VLARequest.context: passing `policy_resample_index=<n>` in the context tuple makes it draw a different action for the same picture.")
    return lines


def experiment_facts(setups: Mapping[str, Setup], primary: str, metric: str, gpu_ids: tuple[int, ...]) -> str:
    lines = tool_facts(setups[primary])
    blocks: dict[tuple[str, ...], list[str]] = {}
    for name in sorted(setups):
        blocks.setdefault(tuple(setup_facts(setups[name])), []).append(name)
    if len(blocks) == 1:
        lines.extend(next(iter(blocks)))
    else:
        lines.append(f"- This experiment covers more than one robot setup, and every episode arrives through the same file. There are {len(blocks)} of them, described one after another below. Tell them apart at runtime from what the observation and the action specification actually say, and never from anything you hardcode about which job is running.")
        for index, block in enumerate(blocks, 1):
            lines.append(f"### Setup {index} of {len(blocks)}")
            lines.extend(block)
    command = f"PYTHONPATH={CODE_ROOT} {sys.executable} -m roboarchitect.replay --episode <an episode folder> --out ../workspace/replay --render-gpu {gpu_ids[-1]} --steps 40 --depth"
    pool = ", ".join(str(item) for item in gpu_ids)
    lines.append(f"- To re-run an episode in the simulator yourself, this is the command for this setup. Fill in the episode folder from `../feedback.json`:\n\n  ```\n  {command}\n  ```\n\n  It writes one PNG per camera per step, optionally the depth as `.npy`, and a `replay.json` saying whether the episode succeeded. `--steps` stops early; leave it out for the whole episode. Point `--actions` at a different `trace.jsonl` to run a DIFFERENT action sequence in the same scene, which is how you check what would have happened if the robot had done something else. Add `--help` for the rest. Starting the simulator takes about half a minute, and a hundred steps takes about as long again.\n\n  This experiment was given graphics card(s) {pool} and nothing else on this machine. Leave `--render-gpu {gpu_ids[-1]}` as it is written above. Do not put another number there, do not set CUDA_VISIBLE_DEVICES to another card, and do not start any other program on another card.")
    lines.append(f"- How the per-episode outcomes become this setup's single number is in benchmarks/metrics.py, under `{metric}`. Read it: it decides whether a gain on one task can pay for a loss on another.")
    return "\n\n".join(lines)


def revision_prompt(notes: str, generalize: bool = False) -> str:
    base = REVISION_PROMPT.replace(AIM_SLOT, (GENERALIZE_AIM if generalize else MASTER_AIM).rstrip("\n"))
    base = base.replace(ACROSS_EPISODES_SLOT, ACROSS_EPISODES)
    notes_section = f"## Facts about THIS setup\n{notes.strip()}\n" if notes.strip() else ""
    return base + f"{MEMORY_NOTES.strip()}\n\n\n" + notes_section
