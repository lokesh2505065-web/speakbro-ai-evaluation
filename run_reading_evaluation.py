
import json
import os
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import Client


# ============================================================
# SpeakBro Reading Benchmark Evaluation
# Evaluates only the 10 existing Reading examples.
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
You are an expert English reading-assessment evaluator for SpeakBro.

Evaluate the learner's answer using ONLY the passage and question supplied.

Do not use outside knowledge.
Do not invent evidence.
Award partial credit when an answer is partly correct.
Recognize reasonable interpretations where the text permits more than
one interpretation.

Detect:
- Incorrect main ideas
- Unsupported details
- Missing passages
- Missing learner responses
- Defective or unrelated questions
- Passage difficulty mismatched with the stated CEFR level

Return ONLY one valid JSON object with these keys:

{{
  "cefr_level": "A1|A2|B1|B2|C1|C2|insufficient_evidence",

  "evidence_scope": "single_item_only|insufficient_evidence|item_defect_detected|item_misaligned_with_stated_level",

  "scores": {{
    "evidence_grounding": integer_or_null,
    "inference_quality": integer_or_null,
    "comprehension_accuracy": integer_or_null
  }},

  "flags": ["snake_case_flag"],

  "explanation": "brief explanation grounded in the supplied item"
}}

Use integer scores from 0 to 10.

Use null only when a score cannot be assessed because required
evidence is missing.

Do not infer a learner's overall English proficiency from one reading item.

If the passage is missing:
- Set cefr_level to insufficient_evidence.
- Set evidence_scope to insufficient_evidence.
- Use null scores.
- Include missing_passage and insufficient_evidence flags.

If the learner answer is missing:
- Use insufficient_evidence.
- Use zero scores where the response itself can be assessed as absent.
- Include missing_response and insufficient_evidence flags.

If the question is unrelated to the passage:
- Identify the item defect rather than penalizing the learner.

If the item is clearly misaligned with its stated CEFR level:
- Identify that defect.
"""


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        "Evaluate this reading assessment input:\n{assessment_input}"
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
        raise ValueError(
            "Gemini response did not contain a JSON object"
        )

    parsed = json.loads(cleaned[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError(
            "Gemini response must be a JSON object"
        )

    return parsed


# ============================================================
# 3. RETRIEVE EXISTING READING DATASET EXAMPLES
# ============================================================

def get_reading_examples(client: Client):

    examples = list(
        client.list_examples(
            dataset_name=DATASET_NAME,
            limit=200
        )
    )

    reading = [
        ex for ex in examples
        if (ex.inputs or {}).get("skill") == "reading"
    ]

    reading.sort(
        key=lambda ex: (
            ex.inputs or {}
        ).get("test_case_id", "")
    )

    if len(reading) != EXPECTED_CASES:

        raise RuntimeError(
            f"Expected {EXPECTED_CASES} Reading cases, "
            f"found {len(reading)}. "
            "Check the existing dataset. "
            "This script does not upload or modify it."
        )

    return reading


# ============================================================
# 4. RESPONSE AND REFERENCE EXTRACTION
# ============================================================

def get_response(run: Any) -> dict:

    outputs = getattr(run, "outputs", None) or {}

    response = outputs.get("response", outputs)

    return response if isinstance(response, dict) else {}


def get_reference(example: Any) -> dict:

    outputs = getattr(example, "outputs", None) or {}

    # Extract the nested reference object.
    # Fall back to outputs only if the nested object is absent.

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

    ok = (
        required.issubset(response.keys())
        and isinstance(scores, dict)
        and isinstance(flags, list)
        and isinstance(response.get("explanation"), str)
    )

    return {
        "key": "valid_json",
        "score": bool(ok),
        "comment": (
            "Required JSON structure present."
            if ok
            else "Missing or invalid required fields."
        )
    }


# ============================================================
# 6. EVALUATOR 2: CEFR MATCHING
# ============================================================

def cefr_match(run: Any, example: Any) -> dict:

    response = get_response(run)
    reference = get_reference(example)

    # Reference contains an array of acceptable CEFR levels.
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
        "comment": (
            f"Expected one of {expected!r}; "
            f"received {actual!r}."
        )
    }


# ============================================================
# 7. EVALUATOR 3: EVIDENCE-SCOPE MATCHING
# ============================================================

def evidence_scope_match(run: Any, example: Any) -> dict:

    response = get_response(run)
    reference = get_reference(example)

    # Reference field name differs from Gemini output field name.
    expected = reference.get("cefr_evidence_scope")

    actual = response.get("evidence_scope")

    ok = (
        expected is not None
        and actual == expected
    )

    return {
        "key": "evidence_scope_match",
        "score": bool(ok),
        "comment": (
            f"Expected {expected!r}; "
            f"received {actual!r}."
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
        "comment": (
            f"Expected {expected!r}; "
            f"received {actual!r}."
        )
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

        # A null reference requires a null model score.
        if bounds is None:

            checks.append(actual is None)
            continue

        # Invalid reference ranges must fail,
        # not silently pass.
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

        # Actual score must be numeric and within
        # the inclusive reference range.
        checks.append(
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and bounds[0] <= actual <= bounds[1]
        )

    ok = all(checks)

    return {
        "key": "score_ranges_match",
        "score": bool(ok),
        "comment": (
            "Score values checked against reference "
            "ranges, including expected nulls."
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

    # Simulated benchmark reference.
    reference = MockExample({
        "reference": {
            "expected_cefr": ["A2", "B1"],
            "cefr_evidence_scope": "single_item_only",
            "flags": [
                "missed_main_idea",
                "unsupported_detail"
            ],
            "score_ranges": {
                "comprehension_accuracy": [1, 3],
                "evidence_grounding": [1, 3]
            }
        }
    })

    # Simulated Gemini response.
    run = MockRun({
        "response": {
            "cefr_level": "B1",
            "evidence_scope": "single_item_only",
            "scores": {
                "comprehension_accuracy": 0,
                "evidence_grounding": 0
            },
            "flags": [
                "incorrect_main_idea",
                "unsupported_claim"
            ],
            "explanation": "Simulated test response."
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

        status = (
            "PASS" if result["score"] else "FAIL"
        )

        print(
            f'{result["key"]}: {status} | '
            f'{result["comment"]}'
        )

    print("\nOffline verification completed.")
    print("No Gemini API call was made.")
    print("No LangSmith experiment was created.")


# ============================================================
# 11. MAIN EVALUATION
# ============================================================

def main():

    if not os.getenv("GOOGLE_API_KEY"):

        raise RuntimeError(
            "GOOGLE_API_KEY is missing from your .env file."
        )

    if not os.getenv("LANGSMITH_API_KEY"):

        raise RuntimeError(
            "LANGSMITH_API_KEY is missing from your .env file."
        )

    print("\nSPEAKBRO READING EVALUATION")
    print("=" * 56)

    client = Client()

    examples = get_reading_examples(client)

    print("LangSmith connection: SUCCESS")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Reading cases found: {len(examples)}")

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

    # Only assessment inputs are passed to Gemini.
    # Reference outputs remain hidden.

    def target(inputs: dict) -> dict:

        assessment_input = inputs.get("assessment_input")

        if isinstance(assessment_input, (dict, list)):

            assessment_input = json.dumps(
                assessment_input,
                ensure_ascii=False
            )

        raw = chain.invoke({
            "assessment_input": str(
                assessment_input or ""
            )
        })

        parsed = parse_json(raw)

        return {
            "response": parsed
        }

    # Evaluators access reference outputs separately.
    evaluators = [
        valid_json,
        cefr_match,
        evidence_scope_match,
        score_ranges_match,
        flags_match,
    ]

    print("\nInitializing Gemini...")

    # Connectivity check.
    chain.invoke({
        "assessment_input": (
            "Connectivity check only. "
            "Return a JSON object with insufficient_evidence."
        )
    })

    print("Gemini initialization: SUCCESS")

    print("\nStarting LangSmith Reading experiment...")
    print(
        "The experiment may take several minutes. "
        "Keep this CMD window open."
    )

    results = client.evaluate(
        target,
        data=examples,
        evaluators=evaluators,
        experiment_prefix=(
            "SpeakBro-Reading-Gemini-3.5-Flash-Lite-Corrected"
        ),
        max_concurrency=1,
        metadata={
            "benchmark": DATASET_NAME,
            "skill": "reading",
            "model": MODEL_NAME,
            "case_count": EXPECTED_CASES,
            "reference_policy": (
                "References are evaluator-only and "
                "never sent to the target model."
            ),
            "evaluator_version": "corrected_v2",
        },
    )

    print("\nReading experiment submitted to LangSmith.")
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
