import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import Client


# ============================================================
# SpeakBro Writing Benchmark Evaluation
# Evaluates only the 17 existing Writing examples.
# Reference outputs are evaluator-only.
# They are NEVER sent to Gemini.
# ============================================================

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"
MODEL_NAME = "gemini-3.5-flash-lite"
EXPECTED_CASES = 17


# ============================================================
# 1. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an expert English writing-assessment evaluator for SpeakBro.

Evaluate the learner's writing using ONLY:
- the writing task/scenario,
- the target context,
- the learner's submitted answer.

Do not use outside assumptions about the learner.
Do not invent errors or quote text that is not in the learner answer.
Do not reward length alone. Evaluate communicative success and language
quality together.

Assess these four dimensions independently, using integer scores from
0 to 10:

1. grammar:
   Sentence construction, tense, agreement, articles, prepositions,
   word order, punctuation where relevant, and grammatical control.

2. vocabulary:
   Word choice, range, precision, collocations, and appropriateness
   for the task and context.

3. task_response:
   Whether the learner addresses the task, includes the required
   information, and communicates the intended message.
   If the answer is completely unrelated to the task, task_response
   must be exactly 0.

4. structure:
   Organization, coherence, sequencing, linking, and readability.
   Do not penalize a short message merely for being short when the
   task calls for a short message.

CEFR guidance:
- Choose one level from Pre-A1, A1, A2, B1, B2, C1, C2.
- Judge the demonstrated language ability, not just the number of errors.
- A simple but accurate response must not be rated above B1 solely
  because it contains few or no errors.
- Do not assign an advanced level because the answer is long or uses
  a few sophisticated words.
- Consider grammatical control, vocabulary range, flexibility,
  coherence, and task demands together.
- If the answer is missing or there is not enough usable writing to
  assess, use insufficient_evidence.

Important:
- Distinguish language errors from acceptable informal or friendly style.
- Do not mark a phrase wrong merely because another phrasing is more natural.
- Identify the actual learner wording that supports each detected issue.
- Do not treat a valid alternative expression as an error.
- For an off-topic response, score task_response as 0. Other dimensions
  may still be scored only if there is enough writing to assess them.
- If the learner answer is empty or missing, do not invent a score.

Return ONLY one valid JSON object with these keys:

{{
  "cefr_level": "Pre-A1|A1|A2|B1|B2|C1|C2|insufficient_evidence",

  "scores": {{
    "grammar": integer_or_null,
    "vocabulary": integer_or_null,
    "task_response": integer_or_null,
    "structure": integer_or_null
  }},

  "detected_items": [
    "exact learner wording or concise description of a detected issue"
  ],

  "flags": ["snake_case_flag"],

  "explanation": "brief explanation grounded in the learner's writing"
}}

Use integer scores from 0 to 10, or null only when a dimension cannot
reasonably be assessed because the response/evidence is missing.

For detected_items:
- Include concrete errors or relevant weaknesses actually present.
- Quote the exact learner wording when possible.
- Do not invent or reproduce benchmark reference text.
- If no notable issue is present, return an empty array.

For flags, use only relevant concise snake_case labels, for example:
off_topic,
task_response_zero,
missing_response,
insufficient_evidence,
grammar_errors,
vocabulary_errors,
coherence_issue,
register_mismatch,
simple_but_accurate,
partially_completed_task.

Do not add unsupported flags.
Do not include markdown fences or text outside the JSON object.
"""


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        "Evaluate this writing assessment input:\n{assessment_input}"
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
# 3. RETRIEVE EXISTING WRITING DATASET EXAMPLES
# ============================================================

def get_writing_examples(client: Client):
    examples = list(
        client.list_examples(
            dataset_name=DATASET_NAME,
            limit=200
        )
    )

    writing = [
        ex for ex in examples
        if (ex.inputs or {}).get("skill") == "writing"
    ]

    writing.sort(
        key=lambda ex: (ex.inputs or {}).get("test_case_id", "")
    )

    if len(writing) != EXPECTED_CASES:
        raise RuntimeError(
            f"Expected {EXPECTED_CASES} Writing cases, "
            f"found {len(writing)}. Check the existing dataset. "
            "This script does not upload or modify it."
        )

    return writing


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
        "scores",
        "detected_items",
        "flags",
        "explanation"
    }

    scores = response.get("scores")
    required_score_keys = {
        "grammar",
        "vocabulary",
        "task_response",
        "structure"
    }

    ok = (
        required.issubset(response.keys())
        and isinstance(scores, dict)
        and required_score_keys.issubset(scores.keys())
        and isinstance(response.get("detected_items"), list)
        and isinstance(response.get("flags"), list)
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
# 7. EVALUATOR 3: MUST-FIND COVERAGE
# ============================================================

def normalize_text(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s']", "", value)
    return value


def must_find_match(run: Any, example: Any) -> dict:
    response = get_response(run)
    reference = get_reference(example)

    expected = reference.get("must_find")
    detected = response.get("detected_items")

    if not isinstance(expected, list) or not isinstance(detected, list):
        return {
            "key": "must_find_match",
            "score": False,
            "comment": "Reference must_find or model detected_items is missing or invalid."
        }

    # A reference item is counted as found when the model's detected_items
    # contains the full expected wording, ignoring case and punctuation.
    normalized_detected = [
        normalize_text(item)
        for item in detected
        if isinstance(item, str)
    ]

    missing = []
    for item in expected:
        if not isinstance(item, str):
            missing.append(str(item))
            continue

        expected_normalized = normalize_text(item)

        if not any(
            expected_normalized in detected_item
            or detected_item in expected_normalized
            for detected_item in normalized_detected
        ):
            missing.append(item)

    ok = len(missing) == 0

    return {
        "key": "must_find_match",
        "score": bool(ok),
        "comment": (
            "All reference must-find items were detected."
            if ok
            else f"Missing reference items: {missing!r}"
        )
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
            "score_ranges": {
                "grammar": [6, 8],
                "vocabulary": [6, 8],
                "task_response": [8, 10],
                "structure": [6, 8]
            },
            "must_find": [
                "The laptop not come on Friday",
                "Sorry again for the late"
            ],
            "flags": ["grammar_errors"]
        }
    })

    run = MockRun({
        "response": {
            "cefr_level": "B1",
            "scores": {
                "grammar": 7,
                "vocabulary": 7,
                "task_response": 9,
                "structure": 7
            },
            "detected_items": [
                "The laptop not come on Friday",
                "Sorry again for the late"
            ],
            "flags": ["grammar_errors"],
            "explanation": "Simulated writing evaluation."
        }
    })

    evaluators = [
        valid_json,
        cefr_match,
        must_find_match,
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

    print("\nSPEAKBRO WRITING EVALUATION")
    print("=" * 56)

    client = Client()
    examples = get_writing_examples(client)

    print("LangSmith connection: SUCCESS")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Writing cases found: {len(examples)}")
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
    # The reference object, including expected_cefr, score_ranges,
    # must_find, and flags, remains evaluator-only.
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
        must_find_match,
        score_ranges_match,
        flags_match,
    ]

    print("\nInitializing Gemini...")
    chain.invoke({
        "assessment_input": (
            "Connectivity check only. No learner response is supplied. "
            "Return a JSON object indicating insufficient_evidence."
        )
    })
    print("Gemini initialization: SUCCESS")

    print("\nStarting LangSmith Writing experiment...")
    print(
        "Only assessment inputs will be sent to Gemini. "
        "Reference outputs remain evaluator-only."
    )
    print("Keep this CMD window open.")

    client.evaluate(
        target,
        data=examples,
        evaluators=evaluators,
        experiment_prefix=(
            "SpeakBro-Writing-Gemini-3.5-Flash-Lite"
        ),
        max_concurrency=1,
        metadata={
            "benchmark": DATASET_NAME,
            "skill": "writing",
            "model": MODEL_NAME,
            "case_count": EXPECTED_CASES,
            "reference_policy": (
                "References are evaluator-only and never "
                "sent to the target model."
            ),
            "evaluator_version": "writing_v1",
        },
    )

    print("\nWriting experiment submitted to LangSmith.")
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
