
from collections import Counter
from dotenv import load_dotenv
from langsmith import Client


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

DATASET_NAME = "SpeakBro Learner Assessment Benchmark"


# --------------------------------------------------
# 2. CONNECT TO LANGSMITH
# --------------------------------------------------

print("\nConnecting to LangSmith...")

client = Client()

dataset = client.read_dataset(
    dataset_name=DATASET_NAME
)

print("Connection: SUCCESS")
print("Dataset:", dataset.name)
print("Dataset ID:", dataset.id)


# --------------------------------------------------
# 3. RETRIEVE ALL BENCHMARK CASES
# --------------------------------------------------

print("\nRetrieving benchmark examples...")

examples = list(
    client.list_examples(
        dataset_id=dataset.id,
        limit=1000
    )
)

print("Retrieved examples:", len(examples))


# --------------------------------------------------
# 4. INITIALIZE COUNTERS
# --------------------------------------------------

skill_counts = Counter()

audio_cases = []
expert_review_cases = []

missing_inputs = []
missing_references = []
case_ids = []


# --------------------------------------------------
# 5. INSPECT EACH TEST CASE
# --------------------------------------------------

for example in examples:

    inputs = example.inputs or {}
    outputs = example.outputs or {}
    metadata = example.metadata or {}

    case_id = inputs.get("test_case_id", "UNKNOWN")
    skill = inputs.get("skill", "UNKNOWN")

    assessment_input = inputs.get("assessment_input")
    reference = outputs.get("reference")

    skill_counts[skill] += 1
    case_ids.append(case_id)

    if not assessment_input:
        missing_inputs.append(case_id)

    if not reference:
        missing_references.append(case_id)

    if metadata.get("requires_audio_asset") is True:
        audio_cases.append(case_id)

    if metadata.get("requires_expert_validation") is True:
        expert_review_cases.append(case_id)


# --------------------------------------------------
# 6. CHECK UNIQUE CASE IDS
# --------------------------------------------------

unique_case_ids = set(case_ids)

duplicate_count = len(case_ids) - len(unique_case_ids)


# --------------------------------------------------
# 7. DISPLAY SKILL DISTRIBUTION
# --------------------------------------------------

print("\n========== SKILL DISTRIBUTION ==========")

for skill, count in sorted(skill_counts.items()):
    print(f"{skill}: {count}")

print("\nTotal cases:", len(examples))


# --------------------------------------------------
# 8. DISPLAY SPECIAL CASES
# --------------------------------------------------

print("\n========== AUDIO-DEPENDENT CASES ==========")

print("Total:", len(audio_cases))

for case_id in audio_cases:
    print("-", case_id)


print("\n========== EXPERT VALIDATION CASES ==========")

print("Total:", len(expert_review_cases))

for case_id in expert_review_cases:
    print("-", case_id)


# --------------------------------------------------
# 9. DATA INTEGRITY CHECK
# --------------------------------------------------

print("\n========== DATA INTEGRITY REPORT ==========")

print("Total examples:", len(examples))
print("Unique test case IDs:", len(unique_case_ids))
print("Duplicate IDs:", duplicate_count)
print("Missing assessment inputs:", len(missing_inputs))
print("Missing references:", len(missing_references))

if missing_inputs:
    print("\nCases with missing inputs:", missing_inputs)

if missing_references:
    print("\nCases with missing references:", missing_references)


# --------------------------------------------------
# 10. FINAL STATUS
# --------------------------------------------------

print("\n========== BENCHMARK LOADING STATUS ==========")

if (
    len(examples) == 67
    and duplicate_count == 0
    and not missing_inputs
    and not missing_references
):
    print("STATUS: PASSED")
    print("All 67 benchmark cases were retrieved successfully.")

else:
    print("STATUS: REVIEW REQUIRED")
    print("One or more benchmark integrity checks need attention.")

print("\nBenchmark inspection complete.")


# --------------------------------------------------
# 11. INSPECT SKILL-SPECIFIC EVALUATION STRUCTURES
# --------------------------------------------------

print("\n========== SKILL STRUCTURE INSPECTION ==========")

skill_examples = {}

for example in examples:

    inputs = example.inputs or {}
    outputs = example.outputs or {}
    metadata = example.metadata or {}

    skill = inputs.get("skill")

    if skill not in skill_examples:
        skill_examples[skill] = {
            "inputs": inputs,
            "outputs": outputs,
            "metadata": metadata
        }


for skill in sorted(skill_examples):

    sample = skill_examples[skill]

    inputs = sample["inputs"]
    outputs = sample["outputs"]
    metadata = sample["metadata"]

    assessment_input = inputs.get("assessment_input") or {}
    reference = outputs.get("reference") or {}

    print("\n" + "=" * 55)
    print("SKILL:", skill.upper())
    print("=" * 55)

    print("Sample test case:", inputs.get("test_case_id"))
    print("Test category:", inputs.get("test_category"))

    print("\nASSESSMENT INPUT FIELDS:")

    for field in assessment_input:
        print("-", field)

    print("\nREFERENCE FIELDS:")

    for field in reference:
        print("-", field)

    print("\nSCORING DIMENSIONS:")

    score_ranges = reference.get("score_ranges", {})

    if score_ranges:
        for dimension, score_range in score_ranges.items():
            print(f"- {dimension}: {score_range}")
    else:
        print("- No score_ranges found in this sample")

    print("\nEXPECTED CEFR:")
    print(reference.get("expected_cefr", "Not specified"))

    print("\nCEFR EVIDENCE SCOPE:")
    print(reference.get("cefr_evidence_scope", "Not specified"))

    print("\nREFERENCE REQUIREMENTS:")
    print("Must-find requirements:", len(reference.get("must_find", [])))

    print("\nSPECIAL REQUIREMENTS:")
    print("Requires audio:", metadata.get("requires_audio_asset", False))
    print("Requires expert validation:", metadata.get("requires_expert_validation", False))


# --------------------------------------------------
# 12. SKILL STRUCTURE INSPECTION COMPLETE
# --------------------------------------------------

print("\n========== STRUCTURE INSPECTION COMPLETE ==========")
print("Skills inspected:", len(skill_examples))


# --------------------------------------------------
# 13. FULL BENCHMARK CATEGORY INVENTORY
# --------------------------------------------------

print("\n========== FULL CATEGORY INVENTORY ==========")

category_counts = Counter()
category_cases = {}
all_score_dimensions = Counter()

audio_asset_status = {
    "present": [],
    "missing": [],
    "not_required": []
}

for example in examples:

    inputs = example.inputs or {}
    outputs = example.outputs or {}
    metadata = example.metadata or {}

    case_id = inputs.get("test_case_id", "UNKNOWN")
    skill = inputs.get("skill", "UNKNOWN")
    category = inputs.get("test_category", "UNKNOWN")

    reference = outputs.get("reference") or {}
    assessment_input = inputs.get("assessment_input") or {}

    category_key = (skill, category)

    category_counts[category_key] += 1

    category_cases.setdefault(category_key, []).append(case_id)

    # Collect all scoring dimensions
    for dimension in reference.get("score_ranges", {}):
        all_score_dimensions[dimension] += 1

    # Check audio requirement and supplied asset
    requires_audio = metadata.get("requires_audio_asset", False)

    if requires_audio:

        audio_asset = assessment_input.get("audio_asset")

        if audio_asset:
            audio_asset_status["present"].append(case_id)
        else:
            audio_asset_status["missing"].append(case_id)

    else:
        audio_asset_status["not_required"].append(case_id)


# --------------------------------------------------
# 14. DISPLAY CATEGORY COUNTS
# --------------------------------------------------

print("\nCATEGORY COUNTS:")

for (skill, category), count in sorted(category_counts.items()):

    print(f"{skill} | {category}: {count}")


# --------------------------------------------------
# 15. DISPLAY CASES BY CATEGORY
# --------------------------------------------------

print("\n========== CASES IN EACH CATEGORY ==========")

for (skill, category), case_list in sorted(category_cases.items()):

    print(f"\n{skill} | {category}")

    for case_id in case_list:
        print(" -", case_id)


# --------------------------------------------------
# 16. DISPLAY ALL SCORING DIMENSIONS
# --------------------------------------------------

print("\n========== SCORING DIMENSION INVENTORY ==========")

for dimension, count in sorted(all_score_dimensions.items()):
    print(f"{dimension}: used in {count} reference cases")


# --------------------------------------------------
# 17. DISPLAY AUDIO ASSET STATUS
# --------------------------------------------------

print("\n========== AUDIO ASSET STATUS ==========")

print(
    "Audio required and asset field populated:",
    len(audio_asset_status["present"])
)

print(
    "Audio required but asset field empty:",
    len(audio_asset_status["missing"])
)

print(
    "Audio not required:",
    len(audio_asset_status["not_required"])
)

if audio_asset_status["missing"]:

    print("\nCases requiring audio without a populated asset field:")

    for case_id in audio_asset_status["missing"]:
        print(" -", case_id)


# --------------------------------------------------
# 18. FINAL CATEGORY INVENTORY
# --------------------------------------------------

print("\n========== INVENTORY COMPLETE ==========")

print(
    "Unique skill-category combinations:",
    len(category_counts)
)

print(
    "Total category assignments:",
    sum(category_counts.values())
)
