
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

client = Client()

dataset = client.read_dataset(
    dataset_name=DATASET_NAME
)

examples = list(
    client.list_examples(
        dataset_id=dataset.id,
        limit=1
    )
)

if not examples:
    raise RuntimeError("Dataset contains no examples.")

example = examples[0]

print("\n========== EXAMPLE INSPECTION ==========")
print("Dataset:", dataset.name)
print("Example ID:", example.id)

print("\nINPUTS:")
print(example.inputs)

print("\nOUTPUTS:")
print(example.outputs)

print("\nMETADATA:")
print(example.metadata)

print("\n========== INSPECTION COMPLETE ==========")
