"""The challenge prompts, unchanged, and the conversations and targets built from them.

Pass 1 asks the task question after the organizer system prompt; Pass 2 asks for image metadata in
a fresh conversation. The same functions build training requests, held-control requests and public
requests, so the model is fitted on exactly the turns it is later asked.
"""

import json

from PIL import Image

SYSTEM = (
    "You are a medical vision-language assistant evaluating biomedical images.\n"
    "Analyze the image and question carefully and provide a concise rationale.\n"
    "After the rationale, put your final committed answer in one JSON object on\n"
    'its own line: {"answer": ...}. Put only that object after the rationale—no\n'
    "reasoning, explanation, or surrounding text inside or after it. Follow the\n"
    "answer-format instructions in the user message."
)

SUFFIX = {
    "single": (
        "Output format: After your rationale, output only the concise class label\n"
        'as JSON, for example {"answer": "glioblastoma"}. Do not\n'
        "include a letter, rationale, or additional explanation in the JSON."
    ),
    "multi": (
        "Output format: After your rationale, output the applicable class label or\n"
        "labels as JSON. If multiple labels apply, separate them with a\n"
        'comma and a space, for example {"answer": "effusion, cardiomegaly"}. Do\n'
        "not include rationale or additional explanation in the JSON."
    ),
    "detection": (
        "Output format: After your rationale, output the bounding box or boxes as JSON\n"
        "using pixel coordinates from the image shown and the format\n"
        "[x, y, width, height]. Do not use normalized 0–1 coordinates. For one box,\n"
        'use {"answer": [x, y, width, height]}. For multiple boxes, use\n'
        '{"answer": [[x1, y1, width1, height1], [x2, y2, width2, height2]]}.\n'
        "Do not include rationale or additional text in the JSON."
    ),
}

# Pass 2 user prompt. Field names come from each image's own annotations.
PASS2 = (
    "Look at the image provided and identify the following metadata:\n"
    "{fields}.\n\n"
    "Predict each field from visual evidence in the image only.\n"
    "If a field genuinely cannot be determined, return 'unknown'.\n\n"
    "Also give a short **perception rationale** describing the visible\n"
    "evidence supporting your metadata predictions. Keep this concise and\n"
    "focused on observable image properties.\n\n"
    "Return machine-readable JSON only:\n"
    "{{\n"
    '  "predicted_metadata": {{\n'
    '    "<field>": "..."\n'
    "  }},\n"
    '  "perception_rationale": "..."\n'
    "}}\n\n"
    "The keys inside predicted_metadata must correspond exactly to the\n"
    "requested metadata fields named below. Do not include additional\n"
    "text outside this JSON structure.\n\n"
    "Requested metadata fields for this example: {fields}"
)



def family(task):
    """Task family from the `task` string: detection, cls_from_seg, cls_from_det, counting or classification."""
    t = task.lower()
    if t.startswith("object detection"):
        return "detection"
    if "from segmentation" in t:
        return "cls_from_seg"
    if "from detection" in t:
        return "cls_from_det"
    if t.startswith("counting"):
        return "counting"
    return "classification"


def suffix_for(task):
    return SUFFIX[{"detection": "detection", "cls_from_seg": "multi"}.get(family(task), "single")]


def conversation(case, context):
    """The turns of one request. The image part is a placeholder; the processor receives the image itself."""
    if context:
        text = PASS2.format(fields=", ".join(sorted(case["metadata"])))
        turns = []
    else:
        text = case["question"] + "\n\n" + suffix_for(case["task"])
        turns = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    turns.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]})
    return turns


def target(case, context):
    """The assistant reply a fit request is trained on: one line about the image, then the committed JSON."""
    if context:
        return json.dumps({"predicted_metadata": {k: case["metadata"][k][0] for k in sorted(case["metadata"])},
                           "perception_rationale": case["rationale"]})
    return case["rationale"] + "\n" + json.dumps({"answer": case["answer"]})


def frame(case):
    """The image as the stock processor receives it: the original frame at its recorded size."""
    image = Image.open(case["image"]).convert("RGB")
    size = tuple(case["wh"])
    return image if image.size == size else image.resize(size, Image.BICUBIC)
