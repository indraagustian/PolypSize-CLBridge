"""Few-shot semantic rubric prompt and JSON parser used for Protocol B Dual-LLM Judge audits."""

import json
from typing import Dict, List, Tuple

JUDGE_TMPL = (
    "You are a medical examiner. For EACH aspect, score 1 if the model's answer conveys that aspect's "
    "ground-truth MEANING, else 0. Judge by clinical meaning, NOT exact wording: paraphrases and "
    "negations count (e.g. 'No polyp identified' == 'none'; 'a single finding' == '1'). "
    "Return ONLY a JSON object mapping each aspect name to 0 or 1.\n\n"
    "### Example 1\n"
    "Question: What type of polyp is present and how many findings are visible?\n"
    "Model answer: No polypoid lesions identified, with a single abnormal finding noted.\n"
    "Aspects (name: ground_truth):\n- polyp_type: none\n- finding_count: 1\n"
    "JSON: {\"polyp_type\": 1, \"finding_count\": 1}\n\n"
    "### Example 2\n"
    "Question: Are there landmarks and is an instrument present?\n"
    "Model answer: No anatomical landmark is visible, and no instrument is present.\n"
    "Aspects (name: ground_truth):\n- landmark_presence: none\n- instrument_presence: none\n"
    "JSON: {\"landmark_presence\": 1, \"instrument_presence\": 1}\n\n"
    "### Example 3 (wrong)\n"
    "Question: What type of polyp?\n"
    "Model answer: A sessile polyp is present.\n"
    "Aspects (name: ground_truth):\n- polyp_type: paris ip\n"
    "JSON: {\"polyp_type\": 0}\n\n"
    "### Example 4\n"
    "Question: What colour is the abnormality and are box artifacts present?\n"
    "Model answer: The abnormality appears pink and red, and no box artifacts are seen.\n"
    "Aspects (name: ground_truth):\n- abnormality_color: pink; red\n- box_artifact_presence: no\n"
    "JSON: {\"abnormality_color\": 1, \"box_artifact_presence\": 1}\n\n"
    "### Example 5\n"
    "Question: How many instruments and what procedure?\n"
    "Model answer: Two instruments are visible during a colonoscopy.\n"
    "Aspects (name: ground_truth):\n- instrument_count: 2\n- procedure_type: colonoscopy\n"
    "JSON: {\"instrument_count\": 1, \"procedure_type\": 1}\n\n"
    "### Now grade this\n"
    "Question: <<Q>>\nModel answer: <<A>>\nAspects (name: ground_truth):\n<<ASP>>\nJSON:"
)


def build_judge_prompt(question: str, model_answer: str, aspects_and_golds: List[Tuple[str, str]]) -> str:
    """Format a few-shot prompt identical for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct."""
    asp = "\n".join(f"- {c}: {g}" for c, g in aspects_and_golds)
    return (
        JUDGE_TMPL.replace("<<Q>>", str(question))
        .replace("<<A>>", str(model_answer))
        .replace("<<ASP>>", asp)
    )


def parse_judge_json(decoded_text: str, aspect_names: List[str]) -> Dict[str, int]:
    """Parse strict JSON 0/1 scores from judge output, returning 0 on missing/malformed keys."""
    start = decoded_text.find("{")
    end = decoded_text.rfind("}")
    if start == -1 or end <= start:
        return {c: 0 for c in aspect_names}
    try:
        d = json.loads(decoded_text[start : end + 1])
        return {
            c: (1 if str(d.get(c, 0)).strip() in ("1", "1.0", "true", "True") else 0)
            for c in aspect_names
        }
    except Exception:
        return {c: 0 for c in aspect_names}
