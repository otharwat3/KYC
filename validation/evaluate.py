from validator import validate_record,clean_text,REQUIRED_FIELDS,TODAY
import pandas as pd
def compare_with_ground_truth(extracted, truth, printed=None):
    result = {}

    for f in REQUIRED_FIELDS:
        ext = clean_text(extracted.get(f))
        gt = clean_text(truth.get(f))

        if printed is None:
            result[f] = (
                "match" if ext == gt else "mismatch_unknown"
            )
            continue

        actual = clean_text(printed.get(f))

        if ext != actual:
            result[f] = "ocr_error"

        elif actual != gt:
            result[f] = "source_data_error"

        else:
            result[f] = "match"

    return result
DATA_DIR = "data"
MIN_OCR_CONFIDENCE = 0.60
def quality_flags(image_quality, confidence=None, min_conf=MIN_OCR_CONFIDENCE):
    flags = []
    if image_quality == "unreadable":      
        flags.append("image_unreadable")
    if confidence is not None and confidence < min_conf:
        flags.append("low_ocr_confidence")
    return flags

def run_validation(test_cases, labels, ground_truth, extracted=None, today=TODAY):
    if today is None:
        today = pd.Timestamp.now().date()
    gt_by_id = ground_truth.set_index("identity_id").to_dict("index")
    lab      = labels.set_index("case_id").to_dict("index")
    ext_by   = None if extracted is None else extracted.set_index("case_id").to_dict("index")

    rows = []
    for _, r in test_cases.iterrows():
        case, cid = r.to_dict(), r["case_id"]
        conf, mism = None, {}

        if ext_by is None:
            fields = {f: case[f] for f in REQUIRED_FIELDS}
        else:
            fields = ext_by[cid]
            if fields.get("ocr_confidence") not in (None, ""):
                conf = float(fields["ocr_confidence"])
            mism = {f: s for f, s in compare_with_ground_truth(
                        fields, gt_by_id[case["identity_id"]], printed=case).items() if s != "match"}

        got = set(validate_record(fields, today)["flags"])
        exp = set(f for f in case["expected_flags"].split(";") if f)
        q   = quality_flags(lab[cid]["image_quality"], conf)

        rows.append({
            "case_id": cid, "split": case["split"], "defect_type": case["defect_type"],
            "image_quality": lab[cid]["image_quality"],
            "expected_flags": case["expected_flags"],
            "predicted_flags": ";".join(sorted(got)),
            "flags_correct": exp == got,
            "quality_flags": ";".join(q),
            "ocr_errors": ";".join(f for f, s in mism.items() if s == "ocr_error"),
            "source_data_errors": ";".join(f for f, s in mism.items() if s == "source_data_error"),
            "unknown_mismatches": ";".join(f for f, s in mism.items() if s == "mismatch_unknown"),
            "status": "review" if (got or q or mism) else "pass",
        })
    return pd.DataFrame(rows)

read = lambda name: pd.read_csv(f"{DATA_DIR}/{name}", dtype=str, keep_default_na=False)
test_cases    = read("test_cases.csv")
ground_truth  = read("ground_truth.csv")
defect_labels = read("defect_labels.csv")
extracted = read("extracted.csv")
report = run_validation(test_cases, defect_labels, ground_truth, extracted=extracted)
report.to_csv(f"{DATA_DIR}/validation_report.csv", index=False)
acc = report.flags_correct
print(f"Validation Flag Exact-Match Accuracy: {acc.mean():.1%} ({acc.sum()}/{len(report)})")

print("\nPer defect type:\n", report.groupby("defect_type").flags_correct.mean().map("{:.0%}".format))
print("\nPer split:\n", report.groupby("split").flags_correct.mean().map("{:.0%}".format))
print("\nStatus counts:\n", report.status.value_counts())
print("\nUnreadable images -> status:\n", report[report.image_quality == "unreadable"].status.value_counts())
print("\nMismatches:\n", report[~report.flags_correct][["case_id","defect_type","expected_flags","predicted_flags"]])
