
import json
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

print("\nConnecting to LangSmith...")

client = Client()
dataset = client.read_dataset(dataset_name=DATASET_NAME)

examples = list(
    client.list_examples(
        dataset_id=dataset.id,
        limit=1000
    )
)

grammar_examples = [
    example for example in examples
    if example.inputs.get("skill") == "grammar"
]

print("\n========== GRAMMAR BENCHMARK INSPECTION ==========")
print("Grammar cases found:", len(grammar_examples))

for example in sorted(
    grammar_examples,
    key=lambda item: item.inputs.get("test_case_id", "")
):
    inputs = example.inputs
    reference = example.outputs.get("reference", {})

    print("\n" + "=" * 65)
    print("TEST CASE:", inputs.get("test_case_id"))
    print("PURPOSE:", inputs.get("purpose"))
    print("CATEGORY:", inputs.get("test_category"))

    print("\nASSESSMENT INPUT:")
    print(json.dumps(
        inputs.get("assessment_input"),
        indent=4,
        ensure_ascii=False
    ))

    print("\nREFERENCE EVALUATION REQUIREMENTS:")
    print("Expected CEFR:", reference.get("expected_cefr"))
    print("Evidence scope:", reference.get("cefr_evidence_scope"))
    print("Score ranges:", reference.get("score_ranges"))
    print("Expected flags:", reference.get("flags"))

    print("\nMUST-FIND REQUIREMENTS:")
    for requirement in reference.get("must_find", []):
        print("-", requirement)

print("\n========== INSPECTION COMPLETE ==========")
