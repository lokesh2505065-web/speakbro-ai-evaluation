import json
import os
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import Client


# ============================================================
# SpeakBro Listening Benchmark Evaluation
# Evaluates only the 10 existing Listening examples.
# Reference outputs are evaluator-only.
# They are NEVER sent to Gemini.
# ============================================================

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"
MODEL_NAME = "gemini-3.5-flash-lite"
EXPECTED_CASES = 10


# ============================================================
# 1. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an expert English listening-assessment evaluator for SpeakBro.

Evaluate the learner using ONLY the assessment input supplied.
Do not use outside knowledge, invent audio content, or assume you
have heard an audio file. The audio files are not available to you.

Important distinction:
- Transcript comprehension can sometimes be evaluated from a supplied
  transcript and learner answer.
- Acoustic listening ability (hearing, accent recognition, speech rate,
  pronunciation clarity, speaker separation, or background-noise handling)
  cannot be evaluated without the actual audio.
- Do not claim to have assessed acoustic listening ability from a transcript.

Assess the following carefully:

1. Compare the learner's answer with the supplied transcript, if present.
2. Award partial credit when the answer captures only part of the information.
3. Detect confusion between similar numbers or words when supported by the
   transcript, but do not make claims about pronunciation clarity without audio.
4. Detect when a supplied answer key contradicts the transcript. Treat the
   transcript as the available evidence and flag the answer-key defect.
5. Detect contradictions between audio metadata/title/asset description and
   the transcript or question. If the item appears mismatched, identify the
   defect and do not grade the learner as though the item were valid.
6. If the transcript or required evidence is missing, do not fabricate a
   score or answer.
7. If the audio is reported as noisy, fast, incomplete, or unavailable,
   do not decide whether the learner's difficulty was caused by the learner
   or by the recording unless the audio itself is available.
8. A single yes/no item may support item-level correctness but is not enough
   to estimate the learner's overall listening CEFR level.
9. Do not infer overall English proficiency from one listening item.

Return ONLY one valid JSON object with these keys:

{{
  "cefr_level": "A1|A2|B1|B2|C1|C2|insufficient_evidence",

  "evidence_scope": "transcript_comprehension_only|audio_required_for_full_assessment|insufficient_evidence|item_defect_detected",

  "scores": {{
    "detail_recall": integer_or_null,
    "acoustic_listening": integer_or_null,
    "comprehension_accuracy": integer_or_null
  }},

  "flags": ["snake_case_flag"],

  "explanation": "brief explanation grounded in the supplied item"
}}

Use integer scores from 0 to 10.
Use null when a dimension cannot be assessed from the available evidence.
In particular, acoustic_listening must be null because no audio file is
available to you.

Evidence-scope guidance:
- Use transcript_comprehension_only when the transcript supports assessment
  of the learner's understanding, while acoustic ability remains unassessed.
- Use audio_required_for_full_assessment when the item specifically depends
  on hearing conditions such as speed, noise, accent, or audio clarity.
- Use insufficient_evidence when essential content such as both audio and
  transcript is missing, or when the available item cannot support a
  meaningful assessment.
- Use item_defect_detected when the supplied item contains a clear defect
  such as a transcript/audio mismatch or an unusable/truncated item.

CEFR guidance:
- Use insufficient_evidence when the item cannot support a defensible CEFR
  judgement. A correct answer to one binary question is not enough.
- When transcript comprehension is assessable, provide only a cautious
  item-level estimate; do not imply a reliable overall proficiency level.

Flags should be concise snake_case labels. Use relevant labels such as:
audio_unavailable_transcript_only,
audio_required_for_acoustic_check,
missing_audio,
missing_transcript,
insufficient_evidence,
incorrect_answer_key,
audio_transcript_mismatch,
item_quality_defect,
minimal_pair_number_confusion,
partially_correct,
missed_final_decision,
fast_speech_reported,
background_noise_reported,
incomplete_audio.

Do not add flags that are unsupported by the input.
Do not include markdown fences or text outside the JSON object.
"""


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        "Evaluate this listening assessment input:\n{assessment_input}"
    )
])


# ============================================================
# 2. JSON PARSER
# ============================================================

def parse_json(text: str) -> dict:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end < start:
        raise ValueError("Gemini response did not contain a JSON object")

    parsed = json.loads(cleaned[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Gemini response must be a JSON object")

    return parsed


# ============================================================
# 3. RETRIEVE EXISTING LISTENING DATASET EXAMPLES
# ============================================================

def get_listening_examples(client: Client):
    examples = list(
        client.list_examples(
            dataset_name=DATASET_NAME,
            limit=200
        )
    )

    listening = [
        ex for ex in examples
        if (ex.inputs or {}).get("skill") == "listening"
    ]

    listening.sort(
        key=lambda ex: (ex.inputs or {}).get("test_case_id", "")
    )

    if len(listening) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} Listening cases, "
            f"found {len(listening)}. Check the existing dataset. "
            "This script does not upload or modify it."
        )

    return listening


# ============================================================
# 4. RESPONSE AND REFERENCE EXTRACTION
# ============================================================

def get_response(run: Any) -> dict:
    outputs = getattr(run, "outputs", None) or {}
    response = outputs.get("response", outputs)
    return response if isinstance(response, dict) else {}


def get_reference(example: Any) -> dict:
    outputs = getattr(example, "outputs", None) or {}
    reference = outputs.get("reference", outputs)
    return reference if isinstance(reference, dict) else {}


# ============================================================
# 5. EVALUATOR 1: JSON VALIDITY
# ============================================================

def valid_json(run: Any, example: Any) -> dict:
    response = get_response(run)

    required = {
        "cefr_level",
        "evidence_scope",
        "scores",
        "flags",
        "explanation"
    }

    scores = response.get("scores")
    flags = response.get("flags")

    required_score_keys = {
        "detail_recall",
        "acoustic_listening",
        "comprehension_accuracy"
    }

    ok = (
        required.issubset(response.keys())
        and isinstance(scores, dict)
        and required_score_keys.issubset(scores.keys())
        and isinstance(flags, list)
        and isinstance(response.get("explanation"), str)
    )

    return {
        "key": "valid_json",
        "score": bool(ok),
        "comment": (
            "Required JSON structure present."
            if ok else "Missing or invalid required fields."
        )
    }


# ============================================================
# 6. EVALUATOR 2: CEFR MATCHING
# ============================================================

def cefr_match(run: Any, example: Any) -> dict:
    response = get_response(run)
    reference = get_reference(example)

    expected = reference.get("expected_cefr")
    actual = response.get("cefr_level")

    ok = (
        isinstance(expected, list)
        and isinstance(actual, str)
        and actual in expected
    )

    return {
        "key": "cefr_match",
        "score": bool(ok),
        "comment": f"Expected one of {expected!r}; received {actual!r}."
    }


# ============================================================
# 7. EVALUATOR 3: EVIDENCE-SCOPE MATCHING
# ============================================================

def evidence_scope_match(run: Any, example: Any) -> dict:
    response = get_response(run)
    reference = get_reference(example)

    expected = reference.get("cefr_evidence_scope")
    actual = response.get("evidence_scope")

    ok = expected is not None and actual == expected

    return {
        "key": "evidence_scope_match",
        "score": bool(ok),
        "comment": f"Expected {expected!r}; received {actual!r}."
    }


# ============================================================
# 8. EVALUATOR 4: FLAG MATCHING
# ============================================================

def flags_match(run: Any, example: Any) -> dict:
    response = get_response(run)
    reference = get_reference(example)

    expected = reference.get("flags")
    actual = response.get("flags")

    ok = (
        isinstance(expected, list)
        and isinstance(actual, list)
        and sorted(actual) == sorted(expected)
    )

    return {
        "key": "flags_match",
        "score": bool(ok),
        "comment": f"Expected {expected!r}; received {actual!r}."
    }


# ============================================================
# 9. EVALUATOR 5: SCORE-RANGE MATCHING
# ============================================================

def score_ranges_match(run: Any, example: Any) -> dict:
    response = get_response(run)
    reference = get_reference(example)

    actual_scores = response.get("scores", {})
    expected_ranges = reference.get("score_ranges", {})

    if (
        not isinstance(expected_ranges, dict)
        or not expected_ranges
        or not isinstance(actual_scores, dict)
    ):
        return {
            "key": "score_ranges_match",
            "score": False,
            "comment": (
                "Reference score ranges or model scores "
                "are missing or invalid."
            )
        }

    checks = []

    for dimension, bounds in expected_ranges.items():
        actual = actual_scores.get(dimension)

        # Null reference means this score cannot be assessed.
        if bounds is None:
            checks.append(actual is None)
            continue

        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in bounds
            )
            or bounds[0] > bounds[1]
        ):
            checks.append(False)
            continue

        checks.append(
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and bounds[0] <= actual <= bounds[1]
        )

    return {
        "key": "score_ranges_match",
        "score": bool(all(checks)),
        "comment": (
            "Score values checked against reference ranges, "
            "including expected nulls."
        )
    }


# ============================================================
# 10. OFFLINE EVALUATOR VERIFICATION
# ============================================================

def test_evaluators():
    class MockRun:
        def __init__(self, outputs):
            self.outputs = outputs

    class MockExample:
        def __init__(self, outputs):
            self.outputs = outputs

    print("\nOFFLINE EVALUATOR VERIFICATION")
    print("=" * 56)

    reference = MockExample({
        "reference": {
            "expected_cefr": ["A2", "B1"],
            "cefr_evidence_scope": "transcript_comprehension_only",
            "flags": ["audio_unavailable_transcript_only"],
            "score_ranges": {
                "detail_recall": [8, 10],
                "acoustic_listening": None,
                "comprehension_accuracy": [8, 10]
            }
        }
    })

    run = MockRun({
        "response": {
            "cefr_level": "B1",
            "evidence_scope": "transcript_comprehension_only",
            "scores": {
                "detail_recall": 9,
                "acoustic_listening": None,
                "comprehension_accuracy": 9
            },
            "flags": ["audio_unavailable_transcript_only"],
            "explanation": "Simulated transcript-only evaluation."
        }
    })

    evaluators = [
        valid_json,
        cefr_match,
        evidence_scope_match,
        flags_match,
        score_ranges_match
    ]

    for evaluator in evaluators:
        result = evaluator(run, reference)
        status = "PASS" if result["score"] else "FAIL"
        print(
            f'{result["key"]}: {status} | {result["comment"]}'
        )

    print("\nOffline verification completed.")
    print("No Gemini API call was made.")
    print("No LangSmith experiment was created.")


# ============================================================
# 11. MAIN EVALUATION
# ============================================================

def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is missing from your .env file.")

    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is missing from your .env file.")

    print("\nSPEAKBRO LISTENING EVALUATION")
    print("=" * 56)

    client = Client()
    examples = get_listening_examples(client)

    print("LangSmith connection: SUCCESS")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Listening cases found: {len(examples)}")
    print(
        "Case IDs:",
        ", ".join(
            (e.inputs or {}).get("test_case_id", "?")
            for e in examples
        )
    )

    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0,
        max_retries=2,
    )

    chain = PROMPT | model | StrOutputParser()

    # Only assessment_input is passed to Gemini.
    # The benchmark reference remains evaluator-only.
    def target(inputs: dict) -> dict:
        assessment_input = inputs.get("assessment_input")

        if isinstance(assessment_input, (dict, list)):
            assessment_input = json.dumps(
                assessment_input,
                ensure_ascii=False
            )

        raw = chain.invoke({
            "assessment_input": str(assessment_input or "")
        })

        return {"response": parse_json(raw)}

    evaluators = [
        valid_json,
        cefr_match,
        evidence_scope_match,
        score_ranges_match,
        flags_match,
    ]

    print("\nInitializing Gemini...")
    chain.invoke({
        "assessment_input": (
            "Connectivity check only. No audio is supplied. "
            "Return a JSON object indicating insufficient_evidence."
        )
    })
    print("Gemini initialization: SUCCESS")

    print("\nStarting LangSmith Listening experiment...")
    print(
        "All 10 audio assets were previously found unavailable. "
        "This run evaluates transcript/item reasoning only; "
        "it does not measure acoustic listening ability."
    )
    print("Keep this CMD window open.")

    client.evaluate(
        target,
        data=examples,
        evaluators=evaluators,
        experiment_prefix=(
            "SpeakBro-Listening-Gemini-3.5-Flash-Lite"
        ),
        max_concurrency=1,
        metadata={
            "benchmark": DATASET_NAME,
            "skill": "listening",
            "model": MODEL_NAME,
            "case_count": EXPECTED_CASES,
            "audio_availability": "audio_assets_unavailable",
            "evaluation_limitation": (
                "Transcript/item reasoning only. "
                "Acoustic listening ability was not evaluated."
            ),
            "reference_policy": (
                "References are evaluator-only and never "
                "sent to the target model."
            ),
            "evaluator_version": "listening_v1",
        },
    )

    print("\nListening experiment submitted to LangSmith.")
    print("Review the experiment URL printed above.")
    print("Evaluation complete.")


# ============================================================
# 12. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        test_evaluators()
    else:
        main()
