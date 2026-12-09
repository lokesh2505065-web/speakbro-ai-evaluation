import json
import os
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

def main():
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY is missing from .env")

    client = Client()
    dataset = client.read_dataset(dataset_name=DATASET_NAME)
    examples = list(client.list_examples(dataset_id=dataset.id))

    print("\nCROSS-CUTTING CASE INSPECTION")
    print("=" * 72)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Total examples retrieved: {len(examples)}")

    matches = []
    for ex in examples:
        inputs = ex.inputs or {}
        outputs = ex.outputs or {}
        metadata = getattr(ex, "metadata", None) or {}
        assessment_input = inputs.get("assessment_input")

        searchable = json.dumps(
            {
                "inputs": inputs,
                "outputs": outputs,
                "metadata": metadata,
            },
            ensure_ascii=False,
        ).lower()

        if "cross_cutting" in searchable or "cross-cutting" in searchable:
            matches.append(ex)

    print(f"\nPotential Cross-cutting cases found: {len(matches)}")

    for index, ex in enumerate(matches, 1):
        inputs = ex.inputs or {}
        outputs = ex.outputs or {}
        metadata = getattr(ex, "metadata", None) or {}
        assessment_input = inputs.get("assessment_input")
        reference = outputs.get("reference") if isinstance(outputs, dict) else None

        print("\n" + "-" * 72)
        print(f"CASE {index}")
        print(f"LangSmith example UUID: {ex.id}")
        print("Input top-level keys:", list(inputs.keys()))
        print("Output top-level keys:", list(outputs.keys()))
        print("Metadata:", json.dumps(metadata, ensure_ascii=False, indent=2))
        print("\nASSESSMENT INPUT:")
        print(json.dumps(assessment_input, ensure_ascii=False, indent=2))
        print("\nREFERENCE:")
        print(json.dumps(reference if isinstance(reference, dict) else outputs,
                         ensure_ascii=False, indent=2))

    if not matches:
        print("\nNo examples were matched by the Cross-cutting label.")
        print("Showing compact identifiers and input/reference keys for all cases:")
        for ex in examples:
            inputs = ex.inputs or {}
            outputs = ex.outputs or {}
            metadata = getattr(ex, "metadata", None) or {}
            print({
                "uuid": str(ex.id),
                "input_keys": list(inputs.keys()),
                "assessment_input_keys": list(inputs.get("assessment_input", {}).keys())
                    if isinstance(inputs.get("assessment_input"), dict) else None,
                "input_id": inputs.get("id"),
                "output_id": outputs.get("id"),
                "metadata": metadata,
                "reference_keys": list(outputs.get("reference", {}).keys())
                    if isinstance(outputs.get("reference"), dict) else list(outputs.keys()),
            })

if __name__ == "__main__":
    main()
