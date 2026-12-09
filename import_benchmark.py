
import json
from pathlib import Path
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

JSON_FILE = Path("learner_assessment_evaluation.json")
DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

def main():
    # Load benchmark
    with JSON_FILE.open("r", encoding="utf-8") as file:
        benchmark = json.load(file)

    cases = benchmark.get("test_cases", [])

    # Validate benchmark structure
    if len(cases) != 67:
        raise ValueError(
            f"Expected 67 cases, found {len(cases)}. Import cancelled."
        )

    case_ids = [case.get("id") for case in cases]

    if not all(case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Missing or duplicate test case IDs.")

    for case in cases:
        if not isinstance(case.get("inputs"), dict):
            raise ValueError(f"Invalid inputs: {case.get('id')}")

        if not isinstance(case.get("reference"), dict):
            raise ValueError(f"Invalid reference: {case.get('id')}")

    print("Benchmark validation: PASSED")
    print("Cases prepared:", len(cases))

    # Connect to LangSmith
    client = Client()

    dataset = client.read_dataset(
        dataset_name=DATASET_NAME
    )

    # Safety check: do not silently duplicate examples
    existing = list(
        client.list_examples(
            dataset_id=dataset.id,
            limit=1000
        )
    )

    if existing:
        raise RuntimeError(
            f"Dataset already contains {len(existing)} examples. "
            "Import cancelled to prevent duplicates."
        )

    # Separate model inputs from reference outputs
    examples = []

    for case in cases:
        examples.append({
            "inputs": {
                "test_case_id": case["id"],
                "purpose": case.get("purpose"),
                "skill": case.get("skill"),
                "test_category": case.get("test_category"),
                "assessment_input": case["inputs"]
            },
            "reference_outputs": {
                "reference": case["reference"]
            },
            "metadata": {
                "data_origin": case.get("data_origin"),
                "requires_audio_asset": case.get(
                    "requires_audio_asset", False
                ),
                "requires_expert_validation": case.get(
                    "requires_expert_validation", False
                ),
                "benchmark_name": benchmark.get("benchmark_name")
            }
        })

    print("Prepared inputs and references separately.")
    print("Dataset:", dataset.name)
    print("Dataset ID:", dataset.id)

    confirmation = input(
        "\nType IMPORT 67 to upload these examples: "
    )

    if confirmation != "IMPORT 67":
        print("Import cancelled. Nothing was uploaded.")
        return

    # Upload all examples
    client.create_examples(
        dataset_id=dataset.id,
        examples=examples
    )

    # Verify upload
    uploaded = list(
        client.list_examples(
            dataset_id=dataset.id,
            limit=1000
        )
    )

    print("\n========== IMPORT REPORT ==========")
    print("Dataset:", dataset.name)
    print("Expected examples:", 67)
    print("Uploaded examples:", len(uploaded))

    if len(uploaded) == 67:
        print("STATUS: SUCCESS")
    else:
        print("STATUS: COUNT MISMATCH - INVESTIGATE")

if __name__ == "__main__":
    main()
