# ChrestoMed

ChrestoMed is a data-only fine-tune of a stock vision-language model for the [MMBU](https://huggingface.co/datasets/mmbu/mmbu-public) biomedical image understanding benchmark. The architecture, processor, chat template, prompts and decoding of `Qwen/Qwen3-VL-2B-Instruct` are unchanged. Everything the model gains comes from its training set: labelled images from 43 public datasets, recast into the question forms of the benchmark.

The name comes from *chrestomathy*, a selection of passages compiled to teach a language.

This repository holds the pipeline behind the released checkpoints: the frozen configuration, the training manifest, and one module for each stage from the source datasets to the release folder. It holds no image and no model weight.

**Research use only. The models are not medical devices and must not be used for diagnosis or any clinical decision.**

## Method

1. **Native labels become exam questions.** Each source dataset's own label (class, box or mask) is turned into a request in one of the benchmark's question forms: whole-image classification, classification of a region marked by a box or an outline, detection with a pixel box, and image metadata. The wording is ours; no benchmark question is used.
2. **The model is trained on the turns it is later asked.** Every request is rendered through the organizers' system prompt, output-format text and metadata prompt. The target is one line that names the image, followed by the JSON answer.
3. **Exposure follows the target mix.** Each request is repeated one to four times by imaging modality, so that the share of training slots per modality follows the aggregate modality counts the organizers publish for the private set.
4. **Only low-rank language adapters are trained.** Rank-16 adapters on the attention and MLP projections of the language model, with the vision tower frozen, for one pass over 109,224 requests. The adapters are merged into the base weights, so the released checkpoint has the architecture and the 2,127,532,032 parameters of the base and needs no custom code.

The public MMBU development set is used for evaluation and for choosing between training recipes. No public question, answer, metadata record or image is in the training set.

## Repository layout

| Path | Content |
|---|---|
| `configs/chrestomed-vl-2b.json` | The frozen configuration: base model and revision, panel hash, every training setting, evaluation and release settings |
| `data/panel/records.jsonl.gz` | The training manifest: 109,224 training requests in training order and 686 held-control requests. Each names its prepared image by SHA-256 |
| `data/panel/panel.json` | Receipt of the manifest: counts, exposure factors, the published private modality counts |
| `data/sources.json`, `docs/DATA.md` | The 43 source datasets: where to obtain each one, the version read, its terms and the split used |
| `data/acquire/` | One file per source: the copy that was read (host, identifier, pinned revision), the files needed from it, and the steps you carry out yourself where the host asks for an account or an agreement |
| `data/origins/` | One table per source: for every prepared image, the original items it is built from (SHA-256, size and position inside the source's files) and the name of its preparation |
| `chrestomed/recipes/` | The preparations, one function per kind of prepared image |
| `data/answer_aliases.json` | Label names the local matcher treats as equal |
| `chrestomed/` | The pipeline, one module per stage |
| `skyrun.toml`, `skyrun-vllm.toml` | Launch settings of the GPU stages on rented compute: GPU type, timeout, environment variables, what is uploaded |
| `tests/` | Fast checks that the frozen files agree with each other and with the code |

## Pipeline

Every command reads the frozen configuration. Stages marked GPU were run on one 24 GB or 48 GB GPU.

```bash
git clone https://github.com/akaliutau/chrestomed && cd chrestomed
pip install -r requirements.txt          # local machine
pip install -r requirements-gpu.txt      # GPU machine
```

**1. Images.** The manifest names 42,244 prepared images by SHA-256. A prepared image is the original picture as our preparation stored it: for most sources decoded and written again as a JPEG, in some at a reduced size of at most 512 pixels on the longer side, and for eight sources with a box, an outline or a shaded region from the dataset's annotations drawn on it. [`docs/DATA.md`](docs/DATA.md) lists, for each of the 43 sources, where to obtain it, the version read, the split used, how a manifest row points to its original image, and how the prepared file relates to the original file.

The prepared images are not distributed here, because the source datasets keep their own terms and several forbid passing their images on. The repository holds what is needed to build the same files again from the sources, in two parts.

*Part 1: the originals.* Each source has a fixed folder, `work/sources/<source>/`.

```bash
python -m chrestomed acquire status          # per source: how many original items are present
python -m chrestomed acquire guide all       # per source: the copy that was read, its terms, the files needed and where to put them
python -m chrestomed acquire fetch all       # download what the host allows, then copy out and check every original item
```

`fetch` downloads the needed files from the pinned copy of each source. Where a host asks for an account or an agreement (RadImageNet on Hugging Face, the datasets hosted on Kaggle), `guide` lists the steps you carry out yourself, and a file you place by hand in the source's folder is used as it is. With `--remote`, only the needed parts of large files are read where the host supports ranged reads. Every original item is copied to `work/originals/<source>/` under its SHA-256 and checked against the recorded value, so a changed or wrong file is reported and never used.

*Part 2: the build.*

```bash
python -m chrestomed build all --images work/images
python -m chrestomed panel verify --images work/images
```

`build` applies to each image the preparation recorded for it in `data/origins/`: decode, resize, draw the annotation, encode. A file is written only if its SHA-256 equals its name in the manifest, so the outcome is the exact training image or a reported failure, never a near copy. The bytes of a JPEG depend on the encoder: install the pinned `Pillow` wheel from PyPI, which carries its own JPEG library. `verify` passes only when all 42,244 images are present and unchanged.

*Cache.* A finished image folder can be kept in a private dataset repository and restored from it without the sources. A GPU job on rented compute downloads its inputs from the same repository:

```bash
python -m chrestomed cache push --repo <owner/name> --send     # the images, and the public requests of step 2 once they are staged
python -m chrestomed cache pull --repo <owner/name>            # restores work/images and work/public, every file checked by its hash
```

`push` creates the repository as private and refuses one that is not. It writes with the token in `HF_RW_TOKEN`; `pull` reads with `HF_TOKEN`. The repository can be named once in the environment variable `CHRESTOMED_CACHE` instead of `--repo`. The terms of the sources apply to the cache as they do to the originals: keep it for your own use.

An image folder obtained in another way is checked into place with `panel collect --from <folder> --images work/images`, which finds files by content hash and reports what is missing by source.

**2. Public development set.** Download the pinned release and write its label-free requests. A GPU job receives the question, the task, the requested field names and the image, and no answer:

```bash
python -m chrestomed public --out work/public
```

The dataset is gated: accept its terms on Hugging Face and set `HF_TOKEN` before this step. The download is kept in `work/cache` and is read again by `evaluate` and `release`; with `HF_HUB_OFFLINE=1` those steps need no token, and `--cache <folder>` names another copy.

**3. Fit, generate, merge and package (GPU).** One job trains the adapters, scores the held controls, generates both public passes, merges the adapters into FP16 safetensors, compares every saved tensor with the base, reloads the merged folder and compares its replies with those of the scored model, and packages the release folder:

```bash
python -m chrestomed fetch                                   # the pinned base model, once
python -m chrestomed run --name seed1 --seed 1               # about 5.5 hours of training on one A6000 or L4, then about 1 hour
python -m chrestomed export single --folder work/runs/seed1/release --out work/runs/seed1/single   # 4.5 to 6.5 hours
```

`run --single` appends the one-request check to the same job. The stages can also be run one at a time: `fit`, `predict`, `export merge`, `export package`, `export single`. A run that is interrupted resumes from its last checkpoint.

**4. Default runner (GPU, separate environment).** The packaged folder under vLLM with the settings the release names:

```bash
pip install -r requirements-vllm.txt
python -m chrestomed serve --folder work/runs/seed1/release --out work/runs/seed1/vllm
```

**5. Scores (local machine).** The local matcher needs no judge model:

```bash
python -m chrestomed predict --base --out work/runs/base/public                  # GPU: the untouched base
python -m chrestomed evaluate work/runs/base/public --name base
python -m chrestomed evaluate work/runs/seed1/public --name seed1 --base work/runs/base/public
python -m chrestomed evaluate --compare seed1 seed2
```

**6. Release files (local machine).** The two files the organizers read and the model card are written from the measured records of the checkpoint. Upload is a dry run unless `--send` is given, and private unless `--public` is given:

```bash
python -m chrestomed release roots  work/runs/seed1/release --run work/runs/seed1 --team <team> --track 3
python -m chrestomed release card   work/runs/seed1/release --run work/runs/seed1 --base work/runs/base/public \
       --model-name <model name> --repo <owner/name> --code https://github.com/akaliutau/chrestomed
python -m chrestomed release upload work/runs/seed1/release --repo <owner/name>
```

### Running the GPU stages with SkyRun

The GPU stages are ordinary commands and run on any machine with one 24 GB GPU. `skyrun.toml` and `skyrun-vllm.toml` hold the launch settings we used, for [SkyRun](https://github.com/akaliutau/skyrun): it uploads the project, runs one command on rented compute and downloads what the command wrote. The training settings are not in these files; they stay in `configs/chrestomed-vl-2b.json`.

A job receives only the code and the manifest (43 files, 13 MB). It downloads the images and the public requests itself from your private dataset repository, so push them there once, after steps 1 and 2, and give the job a token that can read the repository:

```bash
python -m chrestomed cache push --repo <owner/name> --send
pip install "skyrun[modal]" && modal setup                                        # once; the files default to Modal
modal secret create hugging-face HF_TOKEN=<token> CHRESTOMED_CACHE=<owner/name>   # what the job reads
skyrun --dry-run                                                                   # prints what would be uploaded and contacts no provider
```

The images do not travel with the code. A job pulls the 45 packed files from the Hub and checks every image in about half a minute, while the same images uploaded as 45,000 single files to a Modal volume were read back at 150 ms each, about two hours before training could start.

```bash
# a trial of 20 updates: checks the download, the images and the environment before the long job (2 minutes)
skyrun --timeout 1800 -- sh -c "python -m chrestomed cache pull && python -m chrestomed run --name trial --seed 1 --stop-after 20 --out outputs --store /cache/chrestomed"

# step 3 for seed 1 (the default command of skyrun.toml): 6.1 hours on one L4
skyrun

# the one-request check on the merged folder of that job: 4.5 to 6.5 hours
skyrun --timeout 28800 -- sh -c "python -m chrestomed cache pull --public-only && python -m chrestomed export package --folder /cache/chrestomed/seed1/merged --out /tmp/release && python -m chrestomed export single --folder /tmp/release --out outputs/seed1/single"

# step 4, the default runner, in its own environment: minutes
skyrun --config skyrun-vllm.toml
```

For another seed give the whole command after `--` with its own `--name` and `--seed`. `--store /cache/chrestomed` keeps the training checkpoint and the merged folder on a volume that outlives the job: the same command started again resumes an interrupted fit, and the two later jobs read the merged folder from there. Each job downloads its files to `runs/<run id>/outputs/`; put them into one run folder for steps 5 and 6:

```bash
mkdir -p work/runs && cp -r runs/<fit run>/outputs/seed1 work/runs/
cp -r runs/<single run>/outputs/seed1/single runs/<vllm run>/outputs/seed1/vllm work/runs/seed1/
```

The released checkpoints were trained with these settings on rented single-GPU instances (one L4, one A6000) reached through SkyRun's `brev` provider, with the images uploaded to the instance together with the code; `skyrun.toml` names the lines to change for such an instance. On Modal the trial above was run and trains at the same speed (1.40 seconds per update on an L4, against 1.38); a complete fit and the later checks have not been run there. A fit is seeded, but two fits of one seed on different hardware are not expected to give identical weights; the table under Scores shows how far fits of different seeds lie apart.

## What is checked along the way

- The manifest and every image are verified by SHA-256 before training.
- Held controls share no image and no patient, slide or video group with the training requests.
- After the merge, every stored tensor is compared with the base: only the adapted language projections may differ, all in FP16, with no added tensor.
- The merged folder must commit the same answers as the scored model.
- The release folder must hold safetensors only, no code, greedy decoding defaults, and exactly the files of the merge.
- The answer type per task family is reported with every score, because a fit can learn to answer one family in the form of another and the total hides it.

## Scores

Local scores on the 3,107 questions of the public development set are written to `work/reports/` by `evaluate`. The local matcher accepts the reference answer or a listed equivalent label name, equal integers for counts and boxes at IoU 0.5. The challenge grades text answers with a judge model that also accepts answers this matcher rejects, so local scores are a lower-bound proxy and not official results. The judged scores of the released checkpoints are in the next section.

Four fits of the frozen configuration were trained; they differ only in the seed.

| Seed | Task hits | Metadata | Local Track 3 | Counting (of 207) | Detection (of 219) | Use |
|---|---:|---:|---:|---:|---:|---|
| 1 | 878 | 75.7% | 0.4083 | 111 | 42 | released, Track 2 |
| 2 | 845 | 75.0% | 0.3976 | 65 | 36 | |
| 3 | 848 | 74.9% | 0.3982 | 82 | 16 | fails the detection check |
| 4 | 899 | 75.4% | 0.4134 | 121 | 37 | released, Track 3 |
| Mean | 867.5 | 75.3% | 0.4044 | | | |
| Untouched base | 271 | 26.9% | 0.1336 | 121 | 0 | |

The released checkpoints were chosen on these public scores by a rule written down before seeds 3 and 4 were scored: a checkpoint is valid with metadata of at least 74.5%, at least 24 detections, at least 210 of the 219 box questions answered in box form, held controls of at least 45% and a merged folder that repeats the scored answers; valid checkpoints are ranked by local Track 3. The two released checkpoints are therefore the best two of four on the set that selected them, and an unselected fit is expected near the mean. Seed 4 and seed 1 differ by 21 hits, and the 95% interval of their paired difference includes zero.

## Judged scores under the published protocol

The card of the public development set states how answers are scored. Boxes are compared with the reference boxes at IoU 0.5. Every other answer is graded by a judge model, `claude-sonnet-5`, with a fixed prompt that receives the label set of the question, the question, the reference answer and the model answer; an answer earns credit when the judge's line ends in `[RESULT] 1`. The `judge` stage applies this to the replies of a checkpoint. `chrestomed/judge.py` quotes the prompt and compares it with the card of the pinned release before any request.

Three points of the protocol are not fixed by the card, and the stage handles them as follows.

- **Committed answer.** The last JSON object of a reply is scored after thinking blocks and code fences are removed, and a reply without one earns nothing, as the submission guide describes. `--raw-fallback` grades the raw reply in that case, as the card describes. Both released checkpoints commit an answer to every question, so the two rules give the same score for them.
- **Metadata.** The judge of the metadata pass is not published. `C` is scored by the local matcher and is a lower bound of the official value.
- **Judge settings.** The card names the model and the prompt. The stage sends the prompt as the only turn, with low effort and room for one line.

The judge receives text only: no image, rationale, metadata reply or question identifier is sent. Grades are kept in `work/judged/grades.jsonl` under the SHA-256 of the filled prompt. An answer that two checkpoints give to the same question is graded once, an interrupted run continues where it stopped, and a finished run is scored again without a request.

```bash
pip install -r requirements-judge.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

# Replies under the default runner (GPU, requirements-vllm.txt). A checkpoint is served from a folder
# or from its repository at one commit; --base serves the untouched base model.
python -m chrestomed serve --base --out work/runs/base/vllm
python -m chrestomed serve --repo <owner/name> --revision <40-character commit> --out work/runs/seed4/hub

# Judged scores (local machine). Without --send the command only counts the requests and estimates their cost.
python -m chrestomed judge work/runs/base/vllm --name base
python -m chrestomed judge work/runs/base/vllm --name base --send
python -m chrestomed judge work/runs/seed4/hub --name seed4 --base base --send
```

Under SkyRun the two `serve` commands replace the default command of `skyrun-vllm.toml` after `--`, each preceded by `python -m chrestomed cache pull --public-only`. A private model repository needs a token that can read it in the job's `HF_TOKEN`.

`work/reports/<name>-judged.json` holds `T`, `C`, `S`, the Track 3 value, their 95% intervals over question wordings, the hits per task family and modality next to those of the local matcher, the number of answers without a committed answer or without a verdict, the judge settings, and the commit and file hashes of the served checkpoint. With `--base` it also holds the Track 2 value, `S × (T − T_base)`, with the judged `T_base` of the untouched base served by the same runner. Grading one checkpoint takes about 2,600 requests and 6 US dollars; a second checkpoint of the same recipe shares more than half of them.

## Limitations

- Trained and measured on images whose longer side is about 512 pixels.
- Accuracy is far from clinical use and differs strongly by modality.
- Counting is not in the training set. The counting answers of a fitted model come from a prior that the fit leaves free, and they vary between seeds: a fit answers mostly `2` or mostly `3`.
- The reply form on box questions also varies between seeds. A box is right only when the reply opens with the grounding line; a fit opens between 10 and 83 of the 219 public box replies with the caption line instead. Neither habit shows in the training loss or in the held controls, so each checkpoint is checked per task family.
- Labels outside the vocabularies of the training sources are rarely produced.

## Licenses

The code and the data files of this repository (configuration, training manifest, source table, download descriptions, origin tables, alias groups) are © 2026 Aliaksei Kaliutau and licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](LICENSE) (CC BY-NC-SA 4.0). The released model weights are under the same license, because several training sources allow non-commercial use only or require share-alike.

The base model, `Qwen/Qwen3-VL-2B-Instruct`, is released by Alibaba Cloud under the Apache License 2.0. The organizers' prompt texts in `chrestomed/prompts.py` are quoted from the MMBU benchmark. Each source dataset keeps its own terms, listed in [`docs/DATA.md`](docs/DATA.md); the manifest names images of those datasets and contains none.
