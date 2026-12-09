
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

print("\n========== AUDIO ASSET INSPECTION ==========")

for example in examples:
    inputs = example.inputs or {}
    metadata = example.metadata or {}

    assessment = inputs.get("assessment_input", {})

    if not metadata.get("requires_audio_asset"):
        continue

    audio_asset = assessment.get("audio_asset")

    print("\nTest case:", inputs.get("test_case_id"))
    print("Skill:", inputs.get("skill"))
    print("Audio asset type:", type(audio_asset).__name__)
    print("Audio asset value:", repr(audio_asset))

print("\n========== INSPECTION COMPLETE ==========")
