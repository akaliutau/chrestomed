# ChrestoMed

![arXiv paper (TBA)](https://img.shields.io/badge/arXiv-TBA-B31B1B?logo=arxiv&logoColor=white)
[![MMBU Tracks 2 and 3](https://img.shields.io/badge/MMBU-Tracks_2_%26_3-115FB6)][mmbu]
[![Qwen3-VL-2B-Instruct](https://img.shields.io/badge/Qwen3--VL-2B_Instruct-635BCA?logo=huggingface&logoColor=white)][base]
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](docs/REPRODUCE.md#local-setup)
[![CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC_BY--NC--SA_4.0-007767)](LICENSE)

<a href="docs/chrestomed-logo.png"><img align="right" width="136" src="docs/chrestomed-logo.png" alt="ChrestoMed logo, an eye with a medical cross in the aperture"></a>

**Designing the dataset to train a 2B vision-language model for the MMBU Challenge**

ChrestoMed adapts [Qwen3-VL-2B-Instruct][base] to biomedical imaging.
We turn labels, boxes and masks from curated [43 public sources](docs/DATA.md)
into questions that follow [MMBU][mmbu]’s format and vocabulary. Seem more details below about the method; full analysis is in our complimentary paper (TBA).

**[Track 2 model][card459]** · **[Track 3 model][card470]** · [Try an image](docs/REPRODUCE.md#try-an-image) · [Reproduce the results](docs/REPRODUCE.md)

## Results

Task accuracy on the **3,107 MMBU development questions** rose from **16.90%** to **34.41%** and **35.60%**.

[![Task accuracy on the MMBU public development set. Qwen3-VL-2B-Instruct 16.90%, ChrestoMed-459 34.41%, ChrestoMed-470 35.60%. Whiskers show 95% bootstrap intervals.](docs/task-accuracy.svg)](docs/task-accuracy.svg)

| Checkpoint | Track | Estimate (95% interval) |
| --- | :---: | ---: |
| [ChrestoMed-459][rev459] | 2 | **0.0747** (0.0470–0.1061) |
| [ChrestoMed-470][rev470] | 3 | **0.4710** (0.4223–0.5167) |

[Scoring](docs/REPRODUCE.md#evaluation-protocol) used the [published judge][judge] for text,
IoU ≥ 0.5 for boxes and local matching for metadata. We [selected two of four runs](docs/REPRODUCE.md#checkpoint-selection)
on this same set. The organizers score both tracks on a separate hidden set.

## Method

We sampled **109,224 training requests** from **41,558 images** using the published
modality mix. We trained rank-16 LoRA adapters on the language layers for one pass
with the vision encoder frozen. Both checkpoints retain Qwen’s architecture, processor
and chat template.

**Answer coverage.** On 2,681 classification questions, accuracy averaged **44%**
when the reference label or an alias appeared in training and **1%** otherwise.
This [analysis](docs/REPRODUCE.md#answer-coverage) uses local scoring across all four
seeds, weighted by imaging modality.

[Data sources](docs/DATA.md) · [Training manifest](data/panel/records.jsonl.gz) · [Configuration](configs/chrestomed-vl-2b.json) · [Train a model](docs/REPRODUCE.md#train-and-verify-a-checkpoint)

**Research use only.** These models are not medical devices. Do not use them for diagnosis or clinical decisions.

[CC BY-NC-SA 4.0](LICENSE) · [Qwen base license](LICENSE-QWEN)

[mmbu]: https://huggingface.co/datasets/mmbu/mmbu-public
[judge]: https://huggingface.co/datasets/mmbu/mmbu-public#scoring
[base]: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203
[card459]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-459
[card470]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-470
[rev459]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-459/tree/7ad8a0099a31456ac7c705754f00273bb5830ab0
[rev470]: https://huggingface.co/akaliutau/ChrestoMed-VL-2B-470/tree/53a0795287b14e7119463b9b4c85978d7ee21dfa
