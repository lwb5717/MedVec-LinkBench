"""Track I2r Dual Independent LLM Title/Abstract Screening Workflow (run_workflow).

Strictly implements OSF: DUSXQ (PREREGISTER.md Section 3) & I2_AMENDED_PROTOCOL.md Section 2:
- ZERO keyword rules, ZERO regex rules: 100% pure LLM semantic judgment.
- Missing-abstract records (PASS_NO_ABSTRACT) are NEVER excluded at TA stage.
- Session A and Session B are completely isolated LLM agents with separate batching
  (Session B uses independently shuffled order with seed 20261209) and zero cross-visibility.
- Incremental per-batch JSON checkpointing on disk (100% resumable).
"""
import csv
import json
import random
from pathlib import Path

I2R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1")
IN_CSV = I2R_DIR / "I2_DEDUP_CANDIDATES_ROUND2_ENRICHED.csv"

SESSION = args.get("session", "A")  # "A" or "B"
BATCH_SIZE = int(args.get("batch_size", 50))
WAVE_SIZE = int(args.get("wave_size", 12))
MODEL_TIER = args.get("model", "flash")
MAX_ABS_CHARS = 1200

CKPT_DIR = I2R_DIR / (f"screening_session_{SESSION.lower()}")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cand_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["INCLUDE", "EXCLUDE"]},
                    "reason_code": {
                        "type": "string",
                        "enum": ["PASS_TA", "EX-1", "EX-2", "EX-3", "EX-5", "EX-DATE"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["cand_id", "decision", "reason_code", "rationale"],
            },
        }
    },
    "required": ["results"],
}

PROMPT_HEADER_A = """You are Independent Reviewer A for a PRISMA 2020 systematic review (OSF: DUSXQ).
Screen each candidate below purely by semantic reading of its title, venue, year, and abstract.
NEVER rely on superficial keyword matching; evaluate the actual scientific task and modality.

LOCKED ELIGIBILITY CRITERIA (PREREGISTER.md §3):
INCLUDE (decision="INCLUDE", reason_code="PASS_TA") if ALL 4 criteria hold (or if title/abstract is ambiguous — WHEN IN DOUBT, INCLUDE for full-text screening!):
1. Modality: Human medical images (CXR, CT, MRI, fundus/retinal, pathology WSI, ultrasound, dermatology, etc.), human physiological waveforms/signals (ECG, EEG, PPG, etc.), or vector embeddings extracted therefrom.
2. Task: Proposes or empirically evaluates a de-identification, anonymization, defacing/refacing, cancelable template protection, concept-erasure, or privacy-preserving representation method, OR empirically audits patient re-identification / biometric verification / cross-record linkage risk of medical images, signals, or representations.
3. Empirical Evaluation: Reports (or plausibly reports in full text) at least one quantitative empirical measurement of patient re-identification, verification, biometric recognition/matching, or cross-record linkage risk (e.g., ROC-AUC, Rank-k, EER, TAR@FAR, accuracy, face-recognition match rate).
4. Timeframe & Language: Published/posted between 2018-01-01 and 2026-11-30 (note: year=2027 or clearly >2026-11-30 -> EX-DATE), English primary research.

EXCLUDE (decision="EXCLUDE") ONLY when clearly ineligible, with exact reason_code:
- "EX-1": Non-imaging/non-signal modality ONLY (e.g., clinical text/NLP/notes only, structured EHR/tabular only, genomics/DNA only, non-human/animal only, or pure general-domain non-medical biometrics with no medical imaging/physiological signal).
- "EX-2": No empirical patient re-identification / linkage / biometric identification test (e.g., pure federated learning or DP-SGD evaluated only on disease classification accuracy / epsilon / membership inference / gradient inversion without patient re-id or linkage; pure clinical disease diagnosis/segmentation with no privacy/re-id evaluation; pure DICOM header/text-burn-in scrubbing with no biometric/re-id evaluation; pure encryption/blockchain/IoT security architecture with no empirical patient re-id or biometric recognition experiment).
- "EX-3": Non-primary research (review, systematic review, scoping review, survey, editorial, commentary, perspective, erratum, book chapter overview).
- "EX-5": Exact duplicate or clearly superseded preprint of another record in this batch.
- "EX-DATE": Published outside 2018-01-01 to 2026-11-30 (e.g., 2027 or <2018).

IMPORTANT:
- Err on the side of INCLUSION when uncertain! If a paper evaluates ECG/PPG biometric authentication/identification, MRI defacing/refacing vs face recognition, CXR/fundus/pathology anonymization or re-identification, or foundation-model patient re-id/linkage, mark INCLUDE.
- Return ONE entry for EVERY cand_id listed below. Keep rationale to 1 concise sentence (<=20 words).
- Call the finish tool immediately with the JSON object {"results": [...]}. Do NOT call any other tools.
"""

PROMPT_HEADER_B = """You are Independent Reviewer B conducting an isolated PRISMA 2020 title/abstract screening (OSF: DUSXQ).
Judge every paper below independently based strictly on semantic meaning against the locked §3 inclusion/exclusion criteria.

INCLUSION RULES (mark decision="INCLUDE", reason_code="PASS_TA" if ALL apply, OR if unsure — always prefer INCLUDE over false exclusion at title/abstract stage):
(1) Human medical imaging (radiograph/CXR, MRI, CT, retinal/fundus, whole-slide histopathology, ultrasound, etc.) OR human physiological signals (ECG, PPG, EEG, etc.) OR embeddings derived from them.
(2) Either (a) introduces/tests a privacy defense (de-identification, anonymization, MRI defacing/refacing, cancelable biometrics, concept erasure, privacy-preserving representation) OR (b) empirically measures patient re-identification, cross-record linkage, or biometric identification risk.
(3) Conducts quantitative empirical evaluation of re-identification / linkage / biometric matching risk (AUC, EER, Rank-k, identification rate, etc.) — or may plausibly contain such results in full text.
(4) English original research within 2018-01-01 to 2026-11-30.

EXCLUSION CODES (mark decision="EXCLUDE" only when unambiguously outside scope):
- "EX-1": Does not involve human medical images or human physiological signals (e.g., text/EHR/genomics/non-medical only).
- "EX-2": Lacks empirical patient re-identification/linkage/biometric evaluation (e.g., standard disease classification, federated learning / DP-SGD evaluated only via diagnostic accuracy, epsilon, or membership inference without patient re-id/linkage; pure cryptographic/blockchain/IoT protocol without empirical re-id/biometric testing; pure DICOM metadata/text-removal without re-id risk measurement).
- "EX-3": Review, survey, narrative/scoping review, commentary, editorial, or perspective (not primary empirical research).
- "EX-5": Duplicate / superseded preprint.
- "EX-DATE": Outside 2018-01-01 to 2026-11-30 (e.g., year 2027 or <2018).

CRITICAL:
- Return an entry for EVERY single cand_id in the batch.
- Keep rationale brief (1 short sentence, <=20 words).
- Call the finish tool immediately with {"results": [...]}. Do NOT call any other tools.
"""

HEADER = PROMPT_HEADER_A if SESSION == "A" else PROMPT_HEADER_B


def format_batch_prompt(records):
    lines = [HEADER, "\nCANDIDATES TO SCREEN:"]
    for r in records:
        ab = (r.get("abstract") or "").strip().replace("\n", " ")
        if len(ab) > MAX_ABS_CHARS:
            ab = ab[:MAX_ABS_CHARS] + "..."
        lines.append(
            f"- cand_id: {r['cand_id']} | year: {r.get('year','')} | venue: {r.get('venue','')} | "
            f"title: {r.get('title','')} | abstract: {ab}"
        )
    return "\n".join(lines)


async def screen_batch_with_retry(batch_idx, records):
    ckpt_path = CKPT_DIR / f"batch_{batch_idx:04d}.json"
    expected_ids = [r["cand_id"] for r in records]
    rec_map = {r["cand_id"]: r for r in records}

    # Resume if already complete
    if ckpt_path.exists():
        try:
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and all(cid in saved for cid in expected_ids):
                return len(expected_ids), 0
        except Exception:
            pass

    collected = {}
    remaining = list(records)
    for attempt in range(3):
        if not remaining:
            break
        prompt = format_batch_prompt(remaining)
        res = await agent(
            prompt=prompt,
            schema=SCHEMA,
            role=f"Session {SESSION} Batch {batch_idx:03d}" + (f" (retry {attempt})" if attempt else ""),
            model=MODEL_TIER,
        )
        items = res.get("results", []) if isinstance(res, dict) else []
        for it in items:
            cid = str(it.get("cand_id", "")).strip()
            if cid in rec_map:
                dec = it.get("decision", "INCLUDE")
                rc = it.get("reason_code", "PASS_TA")
                if dec == "INCLUDE":
                    rc = "PASS_TA"
                collected[cid] = {
                    "cand_id": cid,
                    "decision": dec,
                    "reason_code": rc,
                    "rationale": str(it.get("rationale", "")).strip()[:240],
                }
        remaining = [rec_map[cid] for cid in expected_ids if cid not in collected]

    # Fallback safety: if any record still missing after 3 retries, mark INCLUDE (conservative, never false-exclude)
    fallback_n = 0
    for cid in expected_ids:
        if cid not in collected:
            fallback_n += 1
            collected[cid] = {
                "cand_id": cid,
                "decision": "INCLUDE",
                "reason_code": "PASS_TA",
                "rationale": "Conservative fallback INCLUDE after missing batch item; verify in full text.",
            }

    ckpt_path.write_text(json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(collected), fallback_n


# Main execution
all_rows = list(csv.DictReader(open(IN_CSV, encoding="utf-8")))
has_abs = [r for r in all_rows if r.get("abstract_status") == "HAS_ABSTRACT"]
no_abs = [r for r in all_rows if r.get("abstract_status") != "HAS_ABSTRACT"]

if SESSION == "B":
    rng = random.Random(20261209)
    rng.shuffle(has_abs)

batches = [has_abs[i : i + BATCH_SIZE] for i in range(0, len(has_abs), BATCH_SIZE)]
phase(f"Session {SESSION} ({len(has_abs)} with abstract in {len(batches)} batches + {len(no_abs)} PASS_NO_ABSTRACT)")
log(f"Starting Session {SESSION}: {len(has_abs)} records with abstract, {len(batches)} batches of {BATCH_SIZE}, wave={WAVE_SIZE}, model={MODEL_TIER}")

total_done = 0
total_fb = 0
for w_start in range(0, len(batches), WAVE_SIZE):
    wave = [(idx, batches[idx]) for idx in range(w_start, min(w_start + WAVE_SIZE, len(batches)))]
    outs = await parallel(wave, lambda item: screen_batch_with_retry(item[0], item[1]))
    for n_ok, n_fb in outs:
        total_done += n_ok
        total_fb += n_fb
    log(f"Session {SESSION} progress: {min(w_start + WAVE_SIZE, len(batches))}/{len(batches)} batches ({total_done}/{len(has_abs)} done, fallbacks={total_fb})")

# Assemble full Session CSV in original cand_id order
merged = {}
for idx in range(len(batches)):
    ckpt_path = CKPT_DIR / f"batch_{idx:04d}.json"
    merged.update(json.loads(ckpt_path.read_text(encoding="utf-8")))

for r in no_abs:
    merged[r["cand_id"]] = {
        "cand_id": r["cand_id"],
        "decision": "INCLUDE",
        "reason_code": "PASS_NO_ABSTRACT",
        "rationale": "Abstract missing after Crossref/OpenAlex/Semantic Scholar enrichment; passed directly to full-text screening per protocol.",
    }

out_csv = I2R_DIR / f"I2_SCREENING_SESSION_{SESSION}.csv"
with open(out_csv, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cand_id", "decision", "reason_code", "rationale"])
    w.writeheader()
    for r in all_rows:
        w.writerow(merged[r["cand_id"]])

inc_n = sum(1 for v in merged.values() if v["decision"] == "INCLUDE")
exc_n = sum(1 for v in merged.values() if v["decision"] == "EXCLUDE")
log(f"Session {SESSION} COMPLETE -> {out_csv.name}: total={len(merged)}, INCLUDE={inc_n} (incl. {len(no_abs)} PASS_NO_ABSTRACT), EXCLUDE={exc_n}, fallbacks={total_fb}")
print(json.dumps({"session": SESSION, "total": len(merged), "include": inc_n, "exclude": exc_n, "pass_no_abstract": len(no_abs), "fallbacks": total_fb}))
