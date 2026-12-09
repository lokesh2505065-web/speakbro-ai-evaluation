
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

client = Client()

examples = list(
    client.list_examples(
        dataset_name=DATASET_NAME,
        limit=1000
    )
)

print("\n========== AUDIO CASE EVIDENCE INSPECTION ==========")

for example in examples:
    inputs = example.inputs or {}
    metadata = example.metadata or {}

    if not metadata.get("requires_audio_asset"):
        continue

    assessment = inputs.get("assessment_input", {})
    reference = (example.outputs or {}).get("reference", {})

    print("\n" + "=" * 65)
    print("TEST CASE:", inputs.get("test_case_id"))
    print("SKILL:", inputs.get("skill"))
    print("CATEGORY:", inputs.get("test_category"))

    print("\nASSESSMENT INPUT:")

    for key, value in assessment.items():
        if key == "audio_asset":
            continue

        print(f"\n{key}:")
        print(repr(value))

    print("\nREFERENCE EVALUATION GUIDANCE:")

    for key in [
        "assessable_dimensions",
        "unassessable_dimensions_without_audio",
        "score_ranges",
        "expected_cefr",
        "cefr_evidence_scope",
        "flags",
        "must_find"
    ]:
        if key in reference:
            print(f"\n{key}:")
            print(repr(reference[key]))

print("\n========== INSPECTION COMPLETE ==========")
