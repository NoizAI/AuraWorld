# Running a training round

A round builds a world, produces and reviews proxy–video pairs, trains a LoRA
and evaluates checkpoints.
Follow the [environment setup](../README.md#environment-setup) before starting.
Use a [standalone batch](#standalone-proxy-batches) if you only need proxies.

## How the stages connect

[World building](../aura/workflows/world/) packages the approved scene.
[Proxy production](../aura/workflows/proxy/) plans actions and renders motion guides.
[Pilot runs](../aura/workflows/pilot/) and [full rounds](../aura/workflows/rounds/)
use the same [handoff](../aura/workflows/handoff.py) to send checked proxies and
references to [video production](../aura/workflows/video/). Rounds pass accepted
pairs to [training and evaluation](../aura/training/).

## Models and credentials

Edit [providers.json](../configs/providers.json). Each `key_env` entry names
an environment variable. If the keys are already exported, skip this step.
Otherwise, create an ignored credentials file from the repository root.

```bash
(umask 077; cp -n configs/env.sh .env.local)
# Set the keys in .env.local before loading it.
source .env.local
```

| Component | Settings |
| --- | --- |
| Codex CLI | Set `codex.model` and export `CODEX_API_KEY` for isolated agent sessions. |
| Reference images | Set `image.base_url`, `image.model` and `IMAGE_API_KEY` for an OpenAI-compatible image service. Even with a scene photo, new subjects without saved references, extra views and repairs can require image calls. |
| MiniMax-H3 | `video.model_dir` defaults to `models/h3` and `video.processor` to `models/processor`. Change them only if you store the files elsewhere. |

Run `aw doctor --agents` to check the local agent setup. You can build
the world and inspect initial proxies before installing the video weights.
If the image service is overloaded, the batch keeps its plan and completed
references. Resume with `advance` after the service recovers. Each new request
counts against the budget. An uncertain request blocks automatic retries.

## Video generation and training

Follow the [MiniMax-H3 setup](../README.md#minimax-h3-and-gpus) before a full
training round. The downloader and the harness use the same provider paths.
If you suspect a missing or corrupted file, `aw doctor --verify-weights` compares
the local files with the [recorded checksums](../aura/assets/configs/h3-lock.json).

## Configure a round

Edit [round.json](../configs/round.json) before creation. Each round saves a
copy of those settings. Use `aw round create sample --image photo.jpg --config FILE`
to run a separate configuration.

- **Data volume.** Set `design.train` and `design.test` for training pairs and
  evaluation proxies. Adjust `proxy_production.environment` and `design.ratios`
  for your scene.
- **Decisions.** Set `automation.preview`, `automation.pilot` or `automation.select`
  to `manual` to review proxy samples, pilot videos or checkpoint rankings.
  All three default to `auto`. Scene approval is a separate step.

Under `resources`, assign only the GPU IDs allocated to you on this machine.
The lists start empty. Without video GPUs the round pauses before rendering
the first pilot videos.

| Schedule | `video_gpus` | `training_gpus` | `evaluation_gpus` |
| --- | --- | --- | --- |
| One GPU | `[0]` | `[0]` | `[]` |
| Four GPUs, evaluate after training | `[0, 1, 2, 3]` | `[0, 1, 2, 3]` | `[]` |
| Four GPUs, evaluate during training | `[0, 1, 2, 3]` | `[0, 1, 2]` | `[3]` |

Video workers generate different clips in parallel. Once production finishes,
the training GPUs cache the dataset and train one LoRA together. With
`evaluation_gpus: []`, those GPUs render held-out tasks for each saved
checkpoint after training. A nonempty list starts evaluation as checkpoints
become available, so it cannot overlap with `training_gpus`. The reviewer
scores the generated videos for checkpoint selection.

## Review the scene

Run `aw round advance sample`. In an interactive terminal, `advance` reports
the stage and elapsed time on stderr about every 30 seconds. It keeps agent
messages out of the progress display and returns the final status as JSON on
stdout. Check `aw round status sample` in another terminal at any time.

1. **Background motion.** Use the world ID shown in `waiting`. To leave
   the background still, save the following as `output/npc.json`. Set
   `actor` to your operator ID and `evidence` to your decision.

   ```json
   {"mode":"none","actor":"your-name","evidence":"No dynamic characters."}
   ```

   To animate only one subject, identify it by location and describe the
   motion. All other subjects stay still. To let the builder identify
   existing subjects, use `"actors":"discover_existing"` instead of a list.

   ```json
   {
     "mode": "dynamic",
     "actors": [{"id": "background_animal", "description": "The animal on the left walks a few steps."}],
     "actor": "your-name",
     "evidence": "Only the animal on the left should move."
   }
   ```

   ```bash
   aw world configure-npcs sample-world --npc-request output/npc.json
   aw round advance sample
   ```

2. **Inspect the reconstruction.** Run `aw report serve` in another terminal.
   Open <http://127.0.0.1:18760>, select the scene and choose
   **Interactive preview and reference**. Review the geometry and camera
   alignment, download your feedback and run the `aw world decide` command
   shown in the viewer. To open just this review, use `aw world serve sample-world`.
3. **Resume.** Run `aw round advance sample` after each decision. Use
   `aw round status sample` to inspect progress and `aw round report sample`
   to refresh its report. The scene overview groups the available results
   across rounds. Opening a report never starts a job or approves a decision.

## Production and checkpoint selection

Both rounds use the same rule for proxy detail. Keep the smallest motion
that shows who acts, what changes and where the action ends. Reference
images supply appearance.

| Shot requirement | How AuraWorld handles it |
| --- | --- |
| Camera travel | Sample a path and check visibility and route diversity. |
| Walking, turning or a simple reach | The planner specifies a path, facing and hand cues. The compiler animates a six-part person. |
| A specific contact, transfer or new movement | Reuse compatible controls or ask Proxy Builder to write motion code. Add only the joints needed to show the action and keep the required contacts. |
| A missing shared surface or control | Ask Scene Builder to update the world and verify the change before resuming the shot. |

A new identity can use existing motion. For custom motion, Proxy Builder
inspects its preview and stops once the shot meets the goal and passes the
checks. Repairs address a specific failed check or visible mismatch.

The planner groups related shots by motion family. One builder develops
a first example, then the others can adapt its code in parallel. Each shot
gets its own preview and checks. After production checks pass, AuraWorld
saves programs in `output/action-library/` for later batches in the same
scene and split. Training and evaluation examples stay separate. New
batches skip recipes with an unknown split or an unavailable source batch.

Round one prepares up to 10 training proxies and the evaluation set before
the pilot videos. Once the pilot passes, it overlaps batches of
`design.batch_size` (32 by default) with video production. AuraWorld checks
for duplicate motions and routes and fills shortfalls within budget. The
default pool uses two Proxy Builder workers per video GPU, capped at eight,
or four without GPUs. Set `proxy_production.proxy_builder.workers` to override
it. Use `resources.proxy_workers` for CPU rendering.

By default, Proxy Builder can make two calls per case and render two
previews per call. Adjust `max_calls_per_case` and `max_drafts_per_call`
under `proxy_production.proxy_builder` in `configs/round.json`. Reaching
a limit never counts as passing the checks.

AuraWorld evaluates checkpoints on held-out tasks. The default configuration
allows two rounds. If the base model wins the first round, AuraWorld pauses
at `SELECT`. Review the ranking and follow the instructions in `waiting` to
choose a fully evaluated LoRA if you want to continue. Resume with
`aw round advance sample` using the **original** round ID, even during later
rounds. With an adapter, the next round varies
up to 30 low-scoring examples below 85 (route A) and adds new complex tasks
(route B). Both routes share the builder pool. Adjust `continuation.augmentation`
and `continuation.complex_count` to control the mix. Use `outputs.continuation`
in the first round's status to find the next round ID.

## Standalone proxy batches

Use a scene package or the approved revision's scene directory to produce
proxies outside training. Hybrid planning and [four builders](../aura/assets/configs/proxy-builder.json)
are the defaults. Set `--proxy-builder-workers` to change the builder limit.

```bash
aw proxy-batch create clips --scene PATH_TO_SCENE --standalone --count 10 \
  --environment indoor --execution-mode pipeline --actor NAME --evidence "Approved ten proxies"
aw proxy-batch advance clips
```

`--standalone` skips follow-up batches. Pipeline mode overlaps compilation
and rendering for independent cases while keeping shared timelines in order.

Run `aw proxy-batch remember-actions BATCH` to save eligible actions for
reuse. New batches check geometry, framing and diversity again when adapting
an action to a different camera.

## Standalone commands

The files in [configs/standalone](../configs/standalone) apply only when
passed explicitly. A normal round handles these steps automatically.

| Command | Configuration |
| --- | --- |
| `aw controller create NAME --spec FILE` | [controller.json](../configs/standalone/controller.json) lists runs and local GPU slots. |
| `aw dataset assemble --spec FILE` | [dataset.json](../configs/standalone/dataset.json) mixes approved exports with an earlier dataset. |
| `aw train prepare --config FILE` | [training.json](../configs/standalone/training.json) sets the dataset and LoRA parameters. Pass `--gpus` to `cache`, `start` and `resume`. |
