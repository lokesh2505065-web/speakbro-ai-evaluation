
import json
from dotenv import load_dotenv
from langsmith import Client
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"
MODEL_NAME = "gemini-3.5-flash-lite"

VALID_CEFR = {
    "Pre-A1",
    "A1",
    "A2",
    "B1",
    "B2",
    "C1",
    "C2",
    "insufficient_evidence"
}

VALID_EVIDENCE_SCOPES = {
    "single_item_only",
    "insufficient_evidence",
    "item_misaligned_with_stated_level"
}

VALID_FLAGS = {
    "minor_typo",
    "tense_error",
    "subject_verb_agreement_error",
    "preposition_error",
    "article_error",
    "word_order_error",
    "multiple_valid_answers",
    "ambiguous_prompt",
    "missing_response",
    "insufficient_evidence",
    "incorrect_prior_explanation",
    "difficulty_mismatch",
    "item_quality_defect"
}

print("\nSPEAKBRO GRAMMAR EVALUATION")
print("=" * 60)

# ==================================================
# 2. CONNECT TO LANGSMITH
# ==================================================

print("\nConnecting to LangSmith...")

client = Client()

dataset = client.read_dataset(
    dataset_name=DATASET_NAME
)

all_examples = list(
    client.list_examples(
        dataset_id=dataset.id,
        limit=1000
    )
)

grammar_examples = [
    example for example in all_examples
    if example.inputs.get("skill") == "grammar"
]

grammar_examples.sort(
    key=lambda example: example.inputs.get("test_case_id", "")
)

print("LangSmith connection: SUCCESS")
print("Dataset:", DATASET_NAME)
print("Grammar cases found:", len(grammar_examples))

if len(grammar_examples) != 10:
    raise ValueError(
        f"Expected 10 grammar cases, found {len(grammar_examples)}"
    )

# ==================================================
# 3. INITIALIZE GEMINI THROUGH LANGCHAIN
# ==================================================

print("\nInitializing Gemini...")

model = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0
)

print("Gemini initialization: SUCCESS")

# ==================================================
# 4. CREATE LANGCHAIN PROMPT
# ==================================================

system_message = """
You are an expert English-language assessment evaluator
working for the SpeakBro English-learning application.

Evaluate one predefined grammar assessment case at a time.

IMPORTANT ASSESSMENT RULES:

1. Evaluate only the supplied assessment evidence.
2. Never invent learner responses or evidence.
3. Do not assume one item establishes overall proficiency.
4. Use only these CEFR values:
   Pre-A1, A1, A2, B1, B2, C1, C2,
   insufficient_evidence.
5. Evidence scope must be selected from the
   three permitted classifications below.
6. Scores must be integers from 0 to 10.
7. Distinguish typographical mistakes from grammar errors.
8. Accept grammatically and semantically valid alternatives.
9. Identify ambiguity and defects in assessment questions.
10. Independently examine previous evaluator explanations.
11. Consider actual item difficulty, not just its label.
12. Explain decisions accurately.

EVIDENCE SCOPE CLASSIFICATIONS:

Return exactly ONE of these values in evidence_scope:

single_item_only
insufficient_evidence
item_misaligned_with_stated_level

Use single_item_only when the supplied evidence is
limited to one assessment item or response and can
only support an item-level judgement.

Use insufficient_evidence when the learner response
is missing or the available evidence is inadequate
for a meaningful assessment.

Use item_misaligned_with_stated_level when the
assessment item's actual difficulty is inconsistent
with its stated CEFR level, making it unsuitable
for judging proficiency at that stated level.

IMPORTANT:
- Return the exact classification string.
- Do not put an explanation or sentence in evidence_scope.
- Put all supporting explanations in reasoning.
- Do not invent additional classifications.

CANONICAL FLAGS:

Use only appropriate flags from this list:

minor_typo
tense_error
subject_verb_agreement_error
preposition_error
article_error
word_order_error
multiple_valid_answers
ambiguous_prompt
missing_response
insufficient_evidence
incorrect_prior_explanation
difficulty_mismatch
item_quality_defect

FLAG REQUIREMENTS:

- Include every applicable canonical flag.
- Do not omit a flag when the assessment evidence
  clearly supports it.
- Do not add a flag merely because it appears in
  the canonical list.
- If an article error is present, include article_error.
- If a preposition error is present, include
  preposition_error.
- A harmless typo alone is not a grammar error.
- Do not invent flags or use alternative spellings.

CASE-SPECIFIC INSTRUCTIONS:

- Empty learner answer: do not fabricate a CEFR level.
- Ambiguous prompt: recognize valid alternative forms.
- Prior evaluator audit: independently verify the
  previous explanation.
- Difficulty mismatch: do not treat an inappropriate
  item as proof of low learner proficiency.
- Multiple valid answers: do not unfairly penalize
  an answer absent from a narrow answer key.

SCORING:

0-2: Very poor performance
3-4: Limited performance
5-6: Developing or adequate performance
7-8: Good performance
9-10: Excellent performance

OUTPUT REQUIREMENTS:

Return only a valid JSON object containing exactly:

cefr_estimate
evidence_scope
scores
flags
reasoning

The scores object must contain exactly the dimensions
specified in the human message.

For an evaluator-audit case, include
explanation_validity inside the scores object when
requested.

Do not add explanation_validity as a separate
top-level field.

Do not include Markdown code fences or text outside JSON.
"""

human_message = """
TEST CASE ID:
{test_case_id}

TEST PURPOSE:
{purpose}

TEST CATEGORY:
{test_category}

ASSESSMENT INPUT:
{assessment_input}

REQUIRED SCORE DIMENSIONS:
{score_dimensions}

Evaluate this case independently.

Return the required JSON object.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("human", human_message)
])

# ==================================================
# 5. BUILD LANGCHAIN PIPELINE
# ==================================================

grammar_chain = prompt | model | StrOutputParser()

print("\nLangChain evaluation pipeline: READY")

# ==================================================
# 6. TARGET FUNCTION
# ==================================================

def grammar_target(inputs):

    test_case_id = inputs.get(
        "test_case_id",
        "unknown"
    )

    assessment_input = inputs.get(
        "assessment_input",
        {}
    )

    if not isinstance(assessment_input, dict) or not assessment_input:
        raise ValueError(
            f"Assessment input missing for {test_case_id}"
        )

    score_dimensions = [
        "accuracy",
        "rule_application"
    ]

    if "prior_evaluator_output" in assessment_input:
        score_dimensions.append("explanation_validity")

    prompt_values = {
        "test_case_id": test_case_id,
        "purpose": inputs.get("purpose", ""),
        "test_category": inputs.get("test_category", ""),
        "assessment_input": json.dumps(
            assessment_input,
            ensure_ascii=False,
            indent=2
        ),
        "score_dimensions": ", ".join(score_dimensions)
    }

    print(
        f"\nEvaluating test case: {test_case_id}",
        flush=True
    )

    raw_response = grammar_chain.invoke(prompt_values)

    try:

        evaluation = json.loads(raw_response)

        if not isinstance(evaluation, dict):
            raise ValueError(
                "Response must be a JSON object."
            )

        required_keys = {
            "cefr_estimate",
            "evidence_scope",
            "scores",
            "flags",
            "reasoning"
        }

        missing_keys = required_keys - set(evaluation.keys())
        unexpected_keys = set(evaluation.keys()) - required_keys

        if missing_keys:
            raise ValueError(
                f"Missing JSON fields: {sorted(missing_keys)}"
            )

        if unexpected_keys == {"explanation_validity"}:
            evaluation.pop("explanation_validity")

        elif unexpected_keys:
            raise ValueError(
                f"Unexpected JSON fields: {sorted(unexpected_keys)}"
            )

        if evaluation["cefr_estimate"] not in VALID_CEFR:
            raise ValueError(
                f"Invalid CEFR estimate: {evaluation['cefr_estimate']}"
            )

        if evaluation["evidence_scope"] not in VALID_EVIDENCE_SCOPES:
            raise ValueError(
                f"Invalid evidence scope: {evaluation['evidence_scope']}"
            )

        if not isinstance(evaluation["scores"], dict):
            raise ValueError(
                "Scores must be a JSON object."
            )

        if set(evaluation["scores"].keys()) != set(score_dimensions):
            raise ValueError(
                f"Expected score dimensions: {score_dimensions}"
            )

        for dimension, score in evaluation["scores"].items():

            if (
                not isinstance(score, int)
                or isinstance(score, bool)
                or not 0 <= score <= 10
            ):
                raise ValueError(
                    f"Invalid score for {dimension}: {score}"
                )

        if not isinstance(evaluation["flags"], list):
            raise ValueError(
                "Flags must be a JSON array."
            )

        if not all(
            isinstance(flag, str)
            for flag in evaluation["flags"]
        ):
            raise ValueError(
                "Every flag must be a string."
            )

        if len(evaluation["flags"]) != len(set(evaluation["flags"])):
            raise ValueError(
                "Duplicate flags are not allowed."
            )

        unknown_flags = set(evaluation["flags"]) - VALID_FLAGS

        if unknown_flags:
            raise ValueError(
                f"Unknown flags: {sorted(unknown_flags)}"
            )

        if not isinstance(evaluation["reasoning"], str):
            raise ValueError(
                "Reasoning must be a string."
            )

        return {
            "evaluation": evaluation,
            "json_valid": True
        }

    except (json.JSONDecodeError, ValueError, TypeError) as error:

        print(
            f"Validation failed for {test_case_id}: {error}"
        )

        return {
            "evaluation": {},
            "json_valid": False,
            "validation_error": str(error),
            "raw_response": raw_response
        }


# ==================================================
# 7. REFERENCE ACCESS FOR EVALUATORS ONLY
# ==================================================

def get_reference(example):

    outputs = example.outputs or {}

    return outputs.get("reference", {})


# ==================================================
# 8. LANGSMITH EVALUATORS
# ==================================================

def json_validity_evaluator(run, example):

    outputs = run.outputs or {}
    valid = outputs.get("json_valid", False)

    return {
        "key": "valid_json",
        "score": valid,
        "comment": (
            "Valid evaluation JSON."
            if valid
            else outputs.get(
                "validation_error",
                "Invalid JSON response."
            )
        )
    }


def cefr_evaluator(run, example):

    reference = get_reference(example)
    outputs = run.outputs or {}
    evaluation = outputs.get("evaluation", {})

    expected = reference.get("expected_cefr", [])
    actual = evaluation.get("cefr_estimate")

    passed = actual in expected

    return {
        "key": "cefr_match",
        "score": passed,
        "comment": (
            f"Expected one of {expected}; received {actual}."
        )
    }


def evidence_scope_evaluator(run, example):

    reference = get_reference(example)
    outputs = run.outputs or {}
    evaluation = outputs.get("evaluation", {})

    expected = reference.get("cefr_evidence_scope")
    actual = evaluation.get("evidence_scope")

    passed = (
        expected in VALID_EVIDENCE_SCOPES
        and actual == expected
    )

    return {
        "key": "evidence_scope_match",
        "score": passed,
        "comment": (
            f"Expected {expected}; received {actual}."
        )
    }


def score_range_evaluator(run, example):

    reference = get_reference(example)
    outputs = run.outputs or {}
    evaluation = outputs.get("evaluation", {})

    expected_ranges = reference.get("score_ranges", {})
    actual_scores = evaluation.get("scores", {})

    checks = []

    for dimension, expected_range in expected_ranges.items():

        if expected_range is None:
            continue

        actual = actual_scores.get(dimension)

        passed = (
            isinstance(actual, int)
            and not isinstance(actual, bool)
            and expected_range[0] <= actual <= expected_range[1]
        )

        checks.append({
            "dimension": dimension,
            "passed": passed,
            "expected": expected_range,
            "actual": actual
        })

    passed_all = (
        bool(checks)
        and all(item["passed"] for item in checks)
    )

    comment = "; ".join(
        (
            f"{item['dimension']}: "
            f"expected {item['expected']}, "
            f"received {item['actual']}, "
            f"{'PASS' if item['passed'] else 'FAIL'}"
        )
        for item in checks
    )

    return {
        "key": "score_ranges_match",
        "score": passed_all,
        "comment": comment or "No defined score ranges."
    }


def flags_evaluator(run, example):

    reference = get_reference(example)
    outputs = run.outputs or {}
    evaluation = outputs.get("evaluation", {})

    expected = set(reference.get("flags", []))
    actual = set(evaluation.get("flags", []))

    passed = expected == actual

    return {
        "key": "flags_match",
        "score": passed,
        "comment": (
            f"Expected flags: {sorted(expected)}. "
            f"Actual flags: {sorted(actual)}."
        )
    }


# ==================================================
# 9. RUN LANGSMITH EXPERIMENT
# ==================================================

print("\n" + "=" * 60)
print("STARTING LANGSMITH GRAMMAR EXPERIMENT")
print("=" * 60)

print("\nTest cases:", len(grammar_examples))
print("Model:", MODEL_NAME)
print("Reference answers sent to Gemini: NO")
print("Reference answers available to evaluators: YES")

results = client.evaluate(
    grammar_target,
    data=grammar_examples,
    evaluators=[
        json_validity_evaluator,
        cefr_evaluator,
        evidence_scope_evaluator,
        score_range_evaluator,
        flags_evaluator
    ],
    experiment_prefix=(
        "SpeakBro-Grammar-Gemini-3.5-Flash-Lite-Corrected"
    ),
    description=(
        "Corrected grammar benchmark evaluation. "
        "Uses explicit evidence-scope classifications, "
        "JSON validation, CEFR matching, score-range "
        "matching and canonical flag matching."
    ),
    metadata={
        "benchmark": DATASET_NAME,
        "skill": "grammar",
        "model": MODEL_NAME,
        "test_case_count": 10,
        "evaluator_revision": "evidence-scope-correction-v1"
    },
    max_concurrency=1,
    num_repetitions=1
)

# ==================================================
# 10. EXPERIMENT COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("GRAMMAR EXPERIMENT FINISHED")
print("=" * 60)

print("\nExperiment name:")
print(getattr(results, "experiment_name", "Not available"))

print("\nExperiment results:")
print(results)

print("\nThis experiment does not modify the original dataset.")

print("\nGRAMMAR EVALUATION COMPLETE")
