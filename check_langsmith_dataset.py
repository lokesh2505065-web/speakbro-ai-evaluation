
from dotenv import load_dotenv
from langsmith import Client

# Load credentials from .env
load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"

try:
    client = Client()

    # Find the existing dataset
    dataset = client.read_dataset(
        dataset_name=DATASET_NAME
    )

    # Retrieve existing examples
    examples = list(
        client.list_examples(
            dataset_id=dataset.id,
            limit=1000
        )
    )

    print("\n========== LANGSMITH DATASET CHECK ==========")
    print("Connection: SUCCESS")
    print("Dataset:", dataset.name)
    print("Dataset ID:", dataset.id)
    print("Existing examples:", len(examples))

    print("\nDataset check completed.")

except Exception as error:
    print("\nDATASET CHECK FAILED")
    print("Error type:", type(error).__name__)
    print("Error:", error)
