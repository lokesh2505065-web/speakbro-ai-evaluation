
import json
from dotenv import load_dotenv
from langsmith import Client
from langchain_google_genai import ChatGoogleGenerativeAI


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"
TEST_CASE_ID = "ae_grammar_007"
MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 2. CONNECT TO LANGSMITH
# --------------------------------------------------

print("\nConnecting to LangSmith...")

client = Client()

dataset = client.read_dataset(
    dataset_name=DATASET_NAME
)

print("LangSmith connection: SUCCESS")
print("Dataset:", dataset.name)


# --------------------------------------------------
# 3. FIND THE SELECTED TEST CASE
# --------------------------------------------------

print("\nSearching for test case:", TEST_CASE_ID)

examples = client.list_examples(
    dataset_id=dataset.id,
    limit=1000
)

example = None

for item in examples:
    if item.inputs.get("test_case_id") == TEST_CASE_ID:
        example = item
        break

if example is None:
    raise ValueError(
        f"Test case {TEST_CASE_ID} was not found."
    )

print("Test case found: SUCCESS")


# --------------------------------------------------
# 4. EXTRACT INPUTS ONLY
# --------------------------------------------------

test_inputs = example.inputs

skill = test_inputs.get("skill")
purpose = test_inputs.get("purpose")
test_category = test_inputs.get("test_category")
assessment_input = test_inputs.get("assessment_input")

if not assessment_input:
    raise ValueError("Assessment input is missing.")

print("\n========== TEST CASE ==========")
print("ID:", TEST_CASE_ID)
print("Skill:", skill)
print("Category:", test_category)
print("Purpose:", purpose)

print("\nAssessment input:")
print(json.dumps(assessment_input, indent=4))


# --------------------------------------------------
# 5. INITIALIZE GEMINI
# --------------------------------------------------

print("\nInitializing Gemini...")

model = ChatGoogleGenerativeAI(
    model=MODEL_NAME
)

print("Gemini initialization: SUCCESS")


# --------------------------------------------------
# 6. CREATE THE EVALUATION PROMPT
# --------------------------------------------------

evaluation_prompt = f"""
You are an expert English-language assessment evaluator
working for the SpeakBro English-learning application.

Evaluate the learner's response using the supplied task
information and the assessment rules below.

TEST CASE INFORMATION:

Skill: {skill}

Test purpose:
{purpose}

Test category:
{test_category}

Learner assessment input:
{json.dumps(assessment_input, ensure_ascii=False, indent=2)}


ASSESSMENT RULES:

1. Evaluate only the evidence available in the supplied
   assessment input.

2. For grammar, evaluate:
   - accuracy
   - rule_application

3. Use scores from 0 to 10.

4. Follow these score bands:
   - 0-2: Very poor performance
   - 3-4: Limited performance
   - 5-6: Developing or adequate performance
   - 7-8: Good performance
   - 9-10: Excellent performance

5. Distinguish a harmless typing mistake from a genuine
   grammatical error.

6. Do not penalize correct grammar because of a minor
   typographical error.

7. Use only valid CEFR levels:
   Pre-A1, A1, A2, B1, B2, C1, C2,
   insufficient_evidence.

8. Do not claim that one short assessment item proves
   the learner's overall English proficiency.

9. Explain the evaluation accurately and clearly.


FLAG NAMING RULES:

1. Use the exact canonical flag names specified in the
   assessment instructions.

2. Do not invent new flag names or use synonyms.

3. A harmless keyboard typo or typographical transposition
   must use this exact flag:

   "minor_typo"

4. Do not use alternative names such as:
   - minor_typographical_error
   - spelling_mistake
   - typing_error

5. Do not classify a harmless typo as a grammatical error.

6. Return an empty array if no flags apply.

7. Every flag must be a string.


OUTPUT REQUIREMENTS:

Return ONLY a valid JSON object.

Use exactly this structure:

{{
    "cefr_estimate": "B1",
    "evidence_scope": "single_item_only",
    "scores": {{
        "accuracy": 0,
        "rule_application": 0
    }},
    "flags": [],
    "reasoning": "Explain the evaluation here."
}}

The score values must be integers from 0 to 10.
The flags value must be a JSON array of strings.
Do not include Markdown code fences.
"""


# --------------------------------------------------
# 7. SEND THE INPUT TO GEMINI
# --------------------------------------------------

print("\nSending assessment input to Gemini...")
print("Reference answer is NOT being sent to Gemini.")

response = model.invoke(evaluation_prompt)


# --------------------------------------------------
# 8. EXTRACT GEMINI RESPONSE
# --------------------------------------------------

content = response.content

if isinstance(content, list):
    response_text = "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict)
    )
else:
    response_text = str(content)

response_text = response_text.strip()

print("\n========== GEMINI RAW RESPONSE ==========")
print(response_text)


# --------------------------------------------------
# 9. VALIDATE JSON RESPONSE
# --------------------------------------------------

try:
    evaluation_result = json.loads(response_text)

except json.JSONDecodeError as error:
    print("\nERROR: Gemini did not return valid JSON.")
    print("Details:", error)
    raise


required_keys = {
    "cefr_estimate",
    "evidence_scope",
    "scores",
    "flags",
    "reasoning"
}

if not isinstance(evaluation_result, dict):
    raise ValueError("Gemini response must be a JSON object.")

if set(evaluation_result.keys()) != required_keys:
    raise ValueError(
        "Gemini returned an unexpected JSON structure."
    )


# Validate CEFR
valid_cefr_levels = {
    "Pre-A1",
    "A1",
    "A2",
    "B1",
    "B2",
    "C1",
    "C2",
    "insufficient_evidence"
}

if evaluation_result["cefr_estimate"] not in valid_cefr_levels:
    raise ValueError(
        "Invalid CEFR estimate: "
        f"{evaluation_result['cefr_estimate']}"
    )


# Validate evidence scope
if not isinstance(evaluation_result["evidence_scope"], str):
    raise ValueError("Evidence scope must be a string.")


# Validate scores
if not isinstance(evaluation_result["scores"], dict):
    raise ValueError("Scores must be a JSON object.")

if set(evaluation_result["scores"].keys()) != {
    "accuracy",
    "rule_application"
}:
    raise ValueError("Unexpected score dimensions.")

for dimension in ["accuracy", "rule_application"]:

    score = evaluation_result["scores"].get(dimension)

    if (
        not isinstance(score, int)
        or isinstance(score, bool)
        or not 0 <= score <= 10
    ):
        raise ValueError(
            f"Invalid score for {dimension}: {score}"
        )


# Validate flags
if not isinstance(evaluation_result["flags"], list):
    raise ValueError("Flags must be a JSON array.")

if not all(
    isinstance(flag, str)
    for flag in evaluation_result["flags"]
):
    raise ValueError("Every flag must be a string.")


# Validate reasoning
if not isinstance(evaluation_result["reasoning"], str):
    raise ValueError("Reasoning must be a string.")

print("\nJSON validation: PASSED")


# --------------------------------------------------
# 10. COMPARE GEMINI RESULT WITH REFERENCE
# --------------------------------------------------

print("\n========== REFERENCE COMPARISON ==========")

reference = example.outputs["reference"]

checks = {}


# Check CEFR
checks["CEFR"] = (
    evaluation_result["cefr_estimate"]
    in reference["expected_cefr"]
)


# Check evidence scope
checks["Evidence scope"] = (
    evaluation_result["evidence_scope"]
    == reference["cefr_evidence_scope"]
)


# Check score ranges
for dimension, expected_range in reference["score_ranges"].items():

    if expected_range is None:
        continue

    actual_score = evaluation_result["scores"].get(dimension)

    checks[f"Score: {dimension}"] = (
        actual_score is not None
        and expected_range[0] <= actual_score <= expected_range[1]
    )


# Check expected flags
expected_flags = set(reference["flags"])
actual_flags = set(evaluation_result["flags"])

checks["Flags"] = expected_flags == actual_flags


# Display comparison
for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")


passed_count = sum(checks.values())
total_count = len(checks)

print(f"\nAutomated checks: {passed_count}/{total_count}")

if passed_count == total_count:
    print("RESULT: ALL AUTOMATED CHECKS PASSED")
else:
    print("RESULT: SOME AUTOMATED CHECKS FAILED")


# --------------------------------------------------
# 11. DISPLAY REFERENCE REASONING REQUIREMENTS
# --------------------------------------------------

print("\n========== HUMAN REVIEW REQUIRED ==========")

for index, requirement in enumerate(
    reference["must_find"],
    start=1
):
    print(f"{index}. {requirement}")


# --------------------------------------------------
# 12. DISPLAY FINAL RESULT
# --------------------------------------------------

print("\n========== FINAL EVALUATION ==========")

print(
    json.dumps(
        evaluation_result,
        indent=4,
        ensure_ascii=False
    )
)

print("\n========== TEST EXECUTION COMPLETE ==========")
