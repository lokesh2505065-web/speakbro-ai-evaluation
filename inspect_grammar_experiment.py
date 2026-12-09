
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

EXPERIMENT_NAME = (
    "SpeakBro-Grammar-Gemini-3.5-Flash-Lite-ea455a26"
)

client = Client()

print("\nINSPECTING EXISTING GRAMMAR EXPERIMENT")
print("=" * 60)

runs = list(
    client.list_runs(
        project_name=EXPERIMENT_NAME,
        is_root=True
    )
)

print("Total test runs:", len(runs))

for run in runs:

    outputs = run.outputs or {}
    test_case_id = (
        run.inputs.get("test_case_id", "Unknown")
        if run.inputs else "Unknown"
    )

    print("\n" + "-" * 60)
    print("TEST CASE:", test_case_id)
    print("JSON VALID:", outputs.get("json_valid"))

    if outputs.get("json_valid") is False:

        print("VALIDATION ERROR:")
        print(outputs.get("validation_error"))

        print("\nRAW GEMINI RESPONSE:")
        print(outputs.get("raw_response"))

    elif outputs.get("json_valid") is True:

        print("Evaluation JSON structure: VALID")

print("\nINSPECTION FINISHED")

