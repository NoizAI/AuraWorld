<div align="center">

# AuraWorld: An Agent Harness for Self-Evolving Code to World

Yaqi Zhao<sup>1</sup>, Zeyue Tian<sup>1,2,‡</sup>, Lin Wang<sup>2</sup>, Mingzhe Zheng<sup>1</sup>, Mengtian Li<sup>3</sup>, Weijia Chen<sup>2</sup>, Ziyu Wan, Qifeng Chen<sup>1,†</sup>, Hongyu Liu<sup>1,2,†</sup>

<sup>1</sup>The Hong Kong University of Science and Technology · <sup>2</sup>Noiz AI · <sup>3</sup>Shanghai Film Academy, Shanghai University

<sup>‡</sup>Project lead · <sup>†</sup>Corresponding authors

[![arXiv:2612.26709](https://img.shields.io/badge/arXiv-2612.26709-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2612.26709)
[![Project Page](https://img.shields.io/badge/Project_Page-AuraWorld-6f42c1?logo=githubpages&logoColor=white)](https://auraworld-project.github.io/)
[![GitHub](https://img.shields.io/badge/GitHub-AuraWorld-181717?logo=github&logoColor=white)](https://github.com/NoizAI/AuraWorld)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-AuraWorld-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/NoizAI/AuraWorld)

</div>

## News

- **[2026-12-17]** 🎉 We’re releasing the AuraWorld paper, code, and four world-specific LoRA checkpoints.

## Demo





https://github.com/user-attachments/assets/cd659ec0-7e7f-438d-a404-ae8efae960ca





## Key Contributions

- **A self-improving loop for world generation.** Agents build each world and train its video renderer on examples they generate and verify. The renderer’s mistakes guide what the agents generate next.
- **An Agent Harness for Code World Models.** Starting from a single image, AuraWorld coordinates scene construction, proxy and video generation, LoRA training, and checkpoint evaluation across rounds.
- **Top scores across three worlds.** All three evaluators ranked AuraWorld first overall on both the full test set and the camera motion subset.

## Method

![AuraWorld pipeline](assets/method.png)

**Overview of our pipeline.**

**(a)** The Scene Builder constructs an executable world from the reference image. The
Planner specifies tasks, and the Proxy Builder realizes their controls in collaboration with
the Scene Builder, which supplies missing scene capabilities under harness checks.

**(b)** The Reviewer and Proposer guide candidate regeneration by repairing generation
conditions.

**(c)** New and earlier accepted examples train a world-specific LoRA adapter on a frozen
backbone. From the second round onward, LoRA training is initialized from the previous
round’s selected adapter. Evaluation on a held-out validation set selects the adapter for
next-round production, while failure targeting and harder tasks guide new proxy
construction.

## Environment Setup

### Install AuraWorld

On Ubuntu or Debian with Git and Conda installed, run the following commands.
The setup script creates a Python 3.10 environment and installs the `aw` CLI.

```bash
git clone https://github.com/NoizAI/AuraWorld.git
cd AuraWorld
sudo apt-get install -y bubblewrap ffmpeg
./setup-env.sh
source .venv/bin/activate
python -m playwright install --with-deps chromium
```

### Configure the agents

To build a world from a photo, install the [Codex CLI](https://github.com/openai/codex)
and enable user namespaces for Bubblewrap. In [providers.json](configs/providers.json),
set `codex.model`, `image.base_url` and `image.model`. The image service supplies
references for new subjects, additional views and repairs.

Export `CODEX_API_KEY` and `IMAGE_API_KEY` in your shell or use a
[local credentials file](docs/rounds.md#models-and-credentials). Check the setup
without sending model requests.

```bash
aw doctor --agents
```

### MiniMax-H3 and GPUs

You can build a scene and preview proxies on CPU. For video generation and
training, use an NVIDIA GPU with a CUDA 12.8-compatible driver and download
the shared weights once (about 124 GB).

```bash
python scripts/download_models.py
```

The [script](scripts/download_models.py) saves MiniMax-H3 to `models/h3/` and
the Qwen3-VL processor to `models/processor/`. AuraWorld uses these paths by
default. If you already have the files elsewhere, set their paths in
[providers.json](configs/providers.json) and skip the download.

We trained each LoRA on **four NVIDIA H800 GPUs**. To reuse four GPUs across
all stages, set these fields under `resources` in [round.json](configs/round.json)
before creating a round.

| Field | Example | Purpose |
| --- | --- | --- |
| `video_gpus` | `[0, 1, 2, 3]` | Generate training videos in parallel from proxies. |
| `training_gpus` | `[0, 1, 2, 3]` | Train the LoRA on the same GPUs once video production finishes. |
| `evaluation_gpus` | `[]` | Reuse the training GPUs after training to evaluate saved checkpoints. |

To evaluate during training, assign [separate evaluation GPUs](docs/rounds.md#configure-a-round).

## Quick Start

### Build a world from a photo

Try the [sample image](assets/references/open-plan-living-area.png) or use your
own photo. A clear view of the scene without people in the foreground works
best. Visible surfaces help the builder reconstruct the layout for the 3D proxy.

The first round targets **200 accepted training pairs** and **20 evaluation
proxies**. Adjust `design.train`, `design.test` and
`proxy_production.environment` in [round.json](configs/round.json) before starting.

```bash
aw round create sample --image assets/references/open-plan-living-area.png
aw round advance sample
aw round status sample
```

If your photo includes several subjects, you can let one move independently,
such as an animal in the background, while the others stay still. Choose
`none` if nothing should move on its own. Follow the [review steps](docs/rounds.md#review-the-scene)
to record your choice and inspect the reconstruction.

In a second terminal, run `aw report serve` and open <http://127.0.0.1:18760>.
Select your world under **All scenes** to review its 3D preview. Proxies,
videos, training curves and evaluation results appear as they become available.

In a terminal, `advance` shows the current stage and elapsed time. When it
pauses, check `waiting` and rerun `aw round advance sample` after each decision.
Agent and image requests may incur charges.

Without assigned GPUs, the round pauses before video generation. With GPUs,
AuraWorld generates and reviews proxy–video pairs, trains a LoRA and evaluates
checkpoints. The next round uses the selected adapter to target weak actions.

### Explore a trained world

Start [Studio](docs/inference.md) with the ID of a completed round that selected a LoRA.

```bash
aw inference serve demo --round sample-r02
```

Open <http://127.0.0.1:8765> to type an action or record a camera path with WASD.

### Try a pretrained checkpoint

We trained [four MiniMax-H3 LoRAs](https://huggingface.co/NoizAI/AuraWorld), one
for each [reference image](assets/references/). Try Cloud Café on a GPU using the
[included proxy](assets/proxies/cloud-cafe.mp4). The script downloads the LoRA
and any missing shared weights. This example does not call the agents.

```bash
python scripts/download_models.py --lora cloud-cafe
python scripts/render_example.py cloud-cafe
```

The [render script](scripts/render_example.py) saves `output/examples/cloud-cafe.mp4`.

## License

AuraWorld is released under the [MIT License](LICENSE). Third-party components
include [musubi-tuner](https://github.com/kohya-ss/musubi-tuner)
([Apache 2.0](aura/assets/licenses/Apache-2.0.txt)) and [Three.js](aura/proxy/page/vendor/LICENSE.threejs) (MIT).

## 🙏 Acknowledgement

We thank the teams behind [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3),
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct),
[musubi-tuner](https://github.com/kohya-ss/musubi-tuner) and
[Three.js](https://github.com/mrdoob/three.js) for the models and tools that power AuraWorld.

## 📖 Citation

If you use AuraWorld in your research, please cite [our paper](https://arxiv.org/abs/2612.26709).

```bibtex
@misc{zhao2026auraworldagentharnessselfevolving,
  title={AuraWorld: An Agent Harness for Self-Evolving Code to World},
  author={Yaqi Zhao and Zeyue Tian and Lin Wang and Mingzhe Zheng and Mengtian Li and Weijia Chen and Ziyu Wan and Qifeng Chen and Hongyu Liu},
  year={2026},
  eprint={2612.26709},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.26709},
}
```
