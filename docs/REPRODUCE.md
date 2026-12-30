# Reproducing ChrestoMed

[Overview](../README.md) · [One image](#try-an-image) · [Evaluation](#evaluate-the-pinned-checkpoints) · [Training](#rebuild-the-images) · [SkyRun](#running-the-gpu-stages-with-skyrun) · [Release](#prepare-a-release)

Run the commands from the project root. The [configuration](../configs/chrestomed-vl-2b.json)
pins the base model, public dataset, training manifest and hyperparameters.

```bash
git clone https://github.com/akaliutau/chrestomed
cd chrestomed
```

| Goal | What you need |
| --- | --- |
| [Inspect the manifest](#local-setup) | Python 3.12 and the files in this repository. |
| [Try an image](#try-an-image) | A CUDA GPU, one checkpoint and a local research image. |
| [Evaluate existing checkpoints](#evaluate-the-pinned-checkpoints) | Access to [MMBU][mmbu], the checkpoints and one GPU. Only the text judge requires an external grading service. |
| [Train from scratch](#train-and-verify-a-checkpoint) | The public requests, [rebuilt images](#rebuild-the-images) and one GPU. We used an L4 (24 GB) or an A6000 (48 GB). |

## Local setup

Use this environment for data preparation, scoring and release. These checks run without images or weights.

```bash
conda create -n chrestomed-local python=3.12 -y
conda activate chrestomed-local
python -m pip install -r requirements.txt pytest
python -m chrestomed config
python -m chrestomed panel exposure
python -m pytest -q
```

`panel exposure` verifies the [manifest](../data/panel/records.jsonl.gz) and checks
the sampling factors against the [recorded counts](../data/panel/panel.json).
The manifest lists 109,224 training requests and 686 held-out controls. The two
splits share no image hashes or recorded groups within a source. Some sources
lack patient identifiers, so the split cannot guarantee patient separation for every dataset.

## Try an image

**Research use only.** Never use the model for diagnosis or clinical decisions.

On a CUDA machine, create the Transformers environment. Training uses this environment too.
Set `HF_TOKEN` to a read token with access to the checkpoint if it is private.

```bash
conda create -n chrestomed python=3.12 -y
conda activate chrestomed
python -m pip install -r requirements-gpu.txt
```

Save a research image as `image.png` in the repository root. This example asks
[ChrestoMed-470][rev470] for the imaging modality and body part using the
[MMBU metadata prompt](../chrestomed/prompts.py).

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from chrestomed.prompts import conversation

repo = "akaliutau/ChrestoMed-VL-2B-470"
revision = "53a0795287b14e7119463b9b4c85978d7ee21dfa"
processor = AutoProcessor.from_pretrained(repo, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(
    repo, revision=revision, dtype=torch.float16, device_map="cuda"
).eval()

fields = {"modality": None, "body part": None}
messages = conversation({"metadata": fields}, context=True)
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
image = Image.open("image.png").convert("RGB")
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
with torch.inference_mode():
    output = model.generate(**inputs, do_sample=False, max_new_tokens=512)
reply = output[0, inputs["input_ids"].shape[1]:]
print(processor.decode(reply, skip_special_tokens=True))
```

The expected response is a JSON object with `predicted_metadata` and
`perception_rationale`. To try [ChrestoMed-459][rev459], replace both `repo` and
`revision` with the pair in the [evaluation commands](#generate-replies).

## Evaluate the pinned checkpoints

### Stage the public questions

Accept the [MMBU dataset terms][mmbu] and set `HF_TOKEN` to a Hugging Face read token
with access. The public set is gated.

```bash
conda activate chrestomed-local
python -m chrestomed public --out work/public
```

Keep `work/cache` on the scoring machine. It holds the pinned release and reference answers.
If the GPU is on another machine, copy `work/public` there. It contains the images,
questions, task types and requested field names, with answers withheld.
Once the required files are cached, `HF_HUB_OFFLINE=1` allows offline reads.
Use `--cache` to point the local stages at another dataset cache.

### Generate replies

Use a separate vLLM environment on the GPU machine. vLLM needs a C compiler at startup.
Use a token with access to both model repositories if they are private.

```bash
conda create -n chrestomed-vllm python=3.12 -y
conda activate chrestomed-vllm
python -m pip install -r requirements-vllm.txt

python -m chrestomed serve --base --out work/runs/base/vllm
python -m chrestomed serve --repo akaliutau/ChrestoMed-VL-2B-459 \
  --revision 7ad8a0099a31456ac7c705754f00273bb5830ab0 --out work/runs/seed1/hub
python -m chrestomed serve --repo akaliutau/ChrestoMed-VL-2B-470 \
  --revision 53a0795287b14e7119463b9b4c85978d7ee21dfa --out work/runs/seed4/hub
```

Each command writes `public-task.jsonl`, `public-context.jsonl` and a `public.json`
record of the runner, settings, revision and file hashes. For a quick load check, add
`--limit 5` and use a temporary output folder. Scoring requires all 3,107 questions.
Return the reply folders to the scoring machine under the same paths.

### Score the replies

**Local matching** requires no API calls to a judge. `evaluate` accepts a reference
label or a [listed alias](../data/answer_aliases.json), equal integers for counts,
and detection boxes at intersection over union (IoU) ≥ 0.5.

```bash
conda activate chrestomed-local
python -m chrestomed evaluate work/runs/base/vllm --name base-final-local
python -m chrestomed evaluate work/runs/seed1/hub --name seed1-final-local --base work/runs/base/vllm
python -m chrestomed evaluate work/runs/seed4/hub --name seed4-final-local --base work/runs/base/vllm
```

**Judged evaluation** produces the [README results](../README.md#results).
Install the judge client and preview the number and estimated cost of pending requests.

```bash
python -m pip install -r requirements-judge.txt
python -m chrestomed judge work/runs/base/vllm --name base
```

With `--send`, the client sends the question, possible labels, reference answer
and model answer to Claude Sonnet 5. Images, rationales, metadata replies and
identifiers stay local. Set `ANTHROPIC_API_KEY` or authenticate with
[`ant auth login`](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).
The default `--budget` is US$10 per invocation. Grade the base first.

```bash
python -m chrestomed judge work/runs/base/vllm --name base --send
python -m chrestomed judge work/runs/seed1/hub --name seed1 --base base --send
python -m chrestomed judge work/runs/seed4/hub --name seed4 --base base --send
```

For `judge`, `--base` names the **judged report**. For `evaluate`, it points to a
**reply folder**. Reports go to `work/reports/`. The [judge](../chrestomed/judge.py)
checks its prompt against the pinned dataset card before sending requests.
It saves verdicts by prompt hash in `work/judged/grades.jsonl`. Rerun to resume
an interrupted job, or omit `--send` to rescore a complete journal offline.
All 5,981 distinct prompts in our three runs received a verdict.

## Evaluation protocol

On 29 December 2026 we evaluated the three pinned checkpoints offline on an NVIDIA L4
with vLLM 0.35.0, FP16, greedy decoding, the stock chat template and a limit of
4,096 new tokens per reply. Each image gets separate task and metadata conversations.

| Model | Correct / 3,107 | Task (T) | Metadata (C) | Combined (S) | Assigned score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Base][base] | 525 | 16.90% | 26.84% | 0.18885 | — | — |
| [459][rev459] | 1,069 | 34.41% | 75.69% | 0.42663 | Track 2 · 0.07470 | 0.0470–0.1061 |
| [470][rev470] | 1,106 | 35.60% | 75.33% | 0.43544 | Track 3 · 0.47096 | 0.4223–0.5167 |

- **Task accuracy** is the fraction of correct answers. Claude Sonnet 5 grades 2,888 text answers with the [published prompt][judge], low effort and a 512-token limit. A verdict ending in `[RESULT] 1` earns credit. For 219 detection questions, the best pairwise IoU in pixels must reach 0.5.
- **Answer parsing** uses the last JSON object after removing thinking blocks and code fences. Missing answers score zero. The dataset card's alternative `--raw-fallback` grades the raw text if parsing fails. It left the results unchanged.
- **Metadata** uses [local matching](../chrestomed/scoring.py) because the exact metadata grader was unavailable. We average the fraction of matched annotated fields within each question, then average across questions. An `unknown` prediction earns zero.
- **Track scores** follow the [challenge brief][brief]. With T and C expressed as fractions, `S = 0.8T + 0.2C`. Track 2 uses `S × (T − T_base)`. Track 3 uses `S × (4.66B / P)^0.1`, where P is 2,127,532,032 parameters. We assigned the tracks before judging.
- **Intervals** use 10,000 paired bootstrap draws over 490 distinct question wordings. They hold the fitted models and recorded grades fixed. The Track 2 model gained 17.51 percentage points in task accuracy over the base (95% interval 11.66–23.43).

The [README chart](task-accuracy.svg) uses `task` and `intervals_95_by_wording.task`
from `work/reports/<name>-judged.json`. The reports also record parsing failures,
checkpoint details and scores by modality and task family.

### Correct answers by task

| Task | Questions | Qwen | ChrestoMed-459 | ChrestoMed-470 |
| --- | ---: | ---: | ---: | ---: |
| Whole-image classification | 1,807 | 292 | 682 | 700 |
| Classify a boxed region | 353 | 50 | 100 | 97 |
| Classify an outlined region | 521 | 62 | 136 | 149 |
| Counting | 207 | 121 | 109 | 122 |
| Object detection | 219 | 0 | 42 | 38 |

All 6,214 replies from each tuned model parsed. Each model reproduced all three
pairs of examples in its evaluation notes. The base returned three invalid boxes
and three unparsed metadata replies. On these same vLLM outputs the local matcher
counted 271 correct answers for Qwen, 876 for ChrestoMed-459 and 902 for ChrestoMed-470.

## Checkpoint selection

The model cards for [459][rev459] and [470][rev470] report **local selection scores** from earlier
batched Transformers runs with a 512-token limit. The four fits differ only by seed.
We used these public questions to choose sources, sampling and checkpoints.
We excluded public examples from training and removed known copies of the development images.

| Seed | Correct | Metadata | Local Track 3 | Counts / 207 | Boxes / 219 | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 271 | 26.9% | 0.1336 | 121 | 0 | Baseline |
| 1 | 878 | 75.7% | 0.4083 | 111 | 42 | Track 2 |
| 2 | 845 | 75.0% | 0.3976 | 65 | 36 | Passed |
| 3 | 848 | 74.9% | 0.3982 | 82 | 16 | Failed detection check |
| 4 | 899 | 75.4% | 0.4134 | 121 | 37 | Track 3 |
| Four-seed mean | 867.5 | 75.3% | 0.4044 | | | |

Before scoring seeds 3 and 4, we set thresholds of 74.5% metadata accuracy,
24 correct detections, 210 of 219 detection replies in box format and 45% held-control
accuracy. The merged checkpoint also had to reproduce the scored answers.
We ranked passing checkpoints by local Track 3. The paired 95% interval for the
21-hit difference between seeds 4 and 1 includes zero.

**Limitations.** Images were roughly 512 pixels on the long side. Accuracy varied
by modality and seed. Training included no counting questions, and the most frequent
count shifted between `2` and `3`. Some fits returned captions on box questions.
Inspect `answer_types` in the local reports to catch these errors.

## Answer coverage

For this analysis we used the four local Transformers runs above. We grouped the
2,681 classification questions by whether the reference answer or a
[listed alias](../data/answer_aliases.json) occurred among the training labels.

| Label in training | Questions | Weighted accuracy |
| --- | ---: | ---: |
| Present | 1,470 | 44.4% |
| Absent | 1,211 | 1.3% |

Use only `role == "fit"` rows for the label vocabulary. Include whole-image, boxed
and outlined classifications. [Normalize](../chrestomed/scoring.py) each answer and
each comma-separated label. Average the four hits per public question and use the
[modality weights](../chrestomed/evaluate.py) to compute each group's mean.
The weights match the published hidden-set modality proportions. The README rounds
these rates to whole percentages.

## Rebuild the images

Skip this step when evaluating existing checkpoints. The [source guide](DATA.md)
and [source index](../data/sources.json) record versions, terms and splits for
43 training source groups. Some groups are different subsets or preparations of
the same dataset. The source licenses restrict image redistribution.

### Acquire the originals

```bash
conda activate chrestomed-local
python -m chrestomed acquire status
python -m chrestomed acquire guide all
python -m chrestomed acquire fetch all
```

Use the [per-source instructions](../data/acquire/) for gated hosts such as
Kaggle and RadImageNet. Place manual downloads in `work/sources/<source>/` and
rerun `fetch`. Where supported, `--remote` reads just the required byte ranges.
Acquisition checks the SHA-256 of every original and stores it under
`work/originals/<source>/`.

### Prepare and verify

```bash
python -m chrestomed build all --images work/images
python -m chrestomed panel verify --images work/images
```

The [origin tables](../data/origins/) map each image to original files and a
[preparation recipe](../chrestomed/recipes/). Depending on the source, the recipe
decodes, resizes, draws annotations and re-encodes the image. Use the pinned Pillow
wheel for consistent JPEG bytes. The builder writes a file only if its SHA-256
matches the manifest.

Expect **42,244 verified images** across training and controls. To reuse prepared
images from another folder, run `python -m chrestomed panel collect --from /path/to/images --images work/images`
before verification.

## Train and verify a checkpoint

First [stage the public requests](#stage-the-public-questions), [prepare the images](#rebuild-the-images)
and create the [Transformers environment](#try-an-image). On the GPU machine,
make both `work/images` and `work/public` available. For rented compute, see
[SkyRun](#running-the-gpu-stages-with-skyrun).

```bash
conda activate chrestomed
python -m chrestomed fetch
python -m chrestomed predict --base --out work/runs/base/public
python -m chrestomed run --name seed1 --seed 1
python -m chrestomed export single --folder work/runs/seed1/release --out work/runs/seed1/single
```

Use `seed4` and `--seed 4` for Track 3. Use a separate run directory for each seed.
A full training job took about 5.5 hours, followed by roughly an hour for prediction
and packaging. The single-request check took another 4.5–6.5 hours. Add `--single`
to `run` to include that check in the job. Repeating an interrupted fit resumes
from its last checkpoint.

| Stage | What it verifies |
| --- | --- |
| [Fit](../chrestomed/fit.py) | Checks the manifest and images, trains rank-16 language adapters for 13,653 AdamW updates at batch size 8 and evaluates the held-out controls. |
| [Predict](../chrestomed/predict.py) | Generates both public passes without exposing references to the model. |
| [Merge](../chrestomed/export.py) | Compares each FP16 tensor with the base. Only the target language projections may change. |
| [Reload](../chrestomed/cli.py) | Checks that at least 99% of the final answers agree with the scored model on each pass. |
| [Package](../chrestomed/export.py) | Writes safetensors and greedy defaults. The release check rejects custom code and unexpected files. |

Check the release folder in the [vLLM environment](#generate-replies).

```bash
conda activate chrestomed-vllm
python -m chrestomed serve --folder work/runs/seed1/release --out work/runs/seed1/vllm
```

Return the run folders to the local machine. Score the batched replies used for selection.
After evaluating a second seed, compare the reports with `python -m chrestomed evaluate --compare seed1 seed4`.

```bash
conda activate chrestomed-local
python -m chrestomed evaluate work/runs/base/public --name base
python -m chrestomed evaluate work/runs/seed1/public --name seed1 --base work/runs/base/public
```

## Running the GPU stages with SkyRun

[SkyRun](https://github.com/akaliutau/skyrun) uploads the code and manifest and
returns files written under `outputs/`. The launchers for [training](../skyrun.toml)
and [vLLM](../skyrun-vllm.toml) default to Modal and share a persistent cache.
We trained the selected checkpoints on an L4 and an A6000 via Brev. We tested a short
fit and ran the final vLLM checks on Modal L4s. A full fit on different hardware
can produce different weights.

### Private input cache

After preparing both images and public requests, set `CHRESTOMED_CACHE` to your
private dataset repository in `owner/name` format. Use `HF_RW_TOKEN` locally for
the upload and a read-only `HF_TOKEN` for GPU jobs. Keep the cache private for
your own use under the [source terms](DATA.md).

```bash
conda activate chrestomed-local
python -m chrestomed cache push --send
python -m pip install "skyrun[modal]"
modal setup
modal secret create hugging-face HF_TOKEN="$HF_TOKEN" CHRESTOMED_CACHE="$CHRESTOMED_CACHE"
skyrun --dry-run
```

`cache push` creates a private repository and refuses a public target. Omit
`--send` to inspect the plan. On another machine, `python -m chrestomed cache pull`
restores the inputs and verifies their hashes. Use `--public-only` for evaluation.
Both commands accept `--repo owner/name` in place of the environment variable.

### Run the jobs

First check the environment and image download with 20 training updates.

```bash
skyrun --timeout 1800 -- sh -c 'python -m chrestomed cache pull &&
  python -m chrestomed run --name trial --seed 1 --stop-after 20 --out outputs --store /cache/chrestomed'
```

The default training job saves the checkpoint and merged folder under
`/cache/chrestomed/seed1`. The subsequent checks reuse that folder.

```bash
# Train and package seed 1.
skyrun

# Check one request at a time.
skyrun --timeout 28800 -- sh -c 'python -m chrestomed cache pull --public-only &&
  python -m chrestomed export package --folder /cache/chrestomed/seed1/merged --out /tmp/release &&
  python -m chrestomed export single --folder /tmp/release --out outputs/seed1/single'

# Check the default runner.
skyrun --config skyrun-vllm.toml

# Generate the base replies for local comparison and the model card.
skyrun -- sh -c 'python -m chrestomed cache pull --public-only &&
  python -m chrestomed predict --base --out outputs/base/public'
```

For another seed, override the command after `--` and update the name, seed and paths.
To evaluate pinned Hub snapshots, run each [serve command](#generate-replies) under
`skyrun --config skyrun-vllm.toml --`, with the public cache pull first and output
under `outputs/`. The job token needs access to any private model it serves.

Each job returns a separate `runs/<run id>/outputs/` folder. Set the four shell
variables below to the corresponding run IDs before collecting the outputs.

```bash
mkdir -p work/runs
cp -r "runs/$FIT_ID/outputs/seed1" work/runs/
cp -r "runs/$SINGLE_ID/outputs/seed1/single" "runs/$VLLM_ID/outputs/seed1/vllm" work/runs/seed1/
cp -r "runs/$BASE_ID/outputs/base" work/runs/
```

## Prepare a release

Use the [verified run](#train-and-verify-a-checkpoint) and the batched base replies.
Set `TEAM`, `MODEL_NAME` and `MODEL_REPO` to your team name, checkpoint name and
Hugging Face repository (`owner/name`). The example uses seed 1 for Track 2.
For Track 3, change the run directory to `seed4` and pass `--track 3`.

```bash
conda activate chrestomed-local
run=work/runs/seed1
python -m chrestomed release roots "$run/release" --run "$run" --team "$TEAM" --track 2
python -m chrestomed release card "$run/release" --run "$run" --base work/runs/base/public \
  --model-name "$MODEL_NAME" --repo "$MODEL_REPO" --code https://github.com/akaliutau/chrestomed
python -m chrestomed release upload "$run/release" --repo "$MODEL_REPO"
```

The [release command](../chrestomed/release.py) checks the saved replies, writes
`mmbu_eval.yaml`, `MMBU_EVAL.md` and the model card, and copies both licenses.
The upload command above is a dry run. Adding `--send` creates a private model
repository with `HF_RW_TOKEN` and verifies the uploaded commit. The `--public`
option changes the visibility of a new repository.

## Licenses

© 2026 Aliaksei Kaliutau. The code, configuration, manifests, source descriptions,
origin tables, label aliases and fine-tuned weights use [CC BY-NC-SA 4.0](../LICENSE).
Alibaba Cloud's Qwen base weights retain the [Apache 2.0 license](../LICENSE-QWEN).
The [prompt texts](../chrestomed/prompts.py) come from MMBU. Each source retains
its [own terms](DATA.md). This repository distributes neither images nor weights.

[Back to the README](../README.md) · [Back to top](#reproducing-chrestomed)

[mmbu]: https://huggingface.co/datasets/mmbu/mmbu-public
[judge]: https://huggingface.co/datasets/mmbu/mmbu-public#scoring
[brief]: https://akiranishii.github.io/mmbu-challenge/MMBU_challenge_update.pdf
[base]: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203
[rev459]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-459/tree/7ad8a0099a31456ac7c705754f00273bb5830ab0
[rev470]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-470/tree/53a0795287b14e7119463b9b4c85978d7ee21dfa
