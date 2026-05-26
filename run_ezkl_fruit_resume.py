"""setup 完了後から witness → prove → verify のみ再開する。

run_ezkl_fruit_pipeline.py は起動時に ezkl_experiment_fruit/ を削除するため、
setup 済み（pk.key 12GB 等）の状態ではこちらを使うこと。

推奨実行:
  source .venv/bin/activate
  nohup python run_ezkl_fruit_resume.py > ezkl_fruit_resume.log 2>&1 &
  tail -f ezkl_fruit_resume.log
"""

import csv
import json
import sys
import time
from pathlib import Path

import ezkl

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "ezkl_experiment_fruit"

SETTINGS_PATH = ARTIFACTS_DIR / "settings.json"
COMPILED_PATH = ARTIFACTS_DIR / "model.compiled"
SRS_PATH = ARTIFACTS_DIR / "kzg.srs"
VK_PATH = ARTIFACTS_DIR / "vk.key"
PK_PATH = ARTIFACTS_DIR / "pk.key"
INPUT_PATH = ARTIFACTS_DIR / "input.json"
WITNESS_PATH = ARTIFACTS_DIR / "witness.json"
PROOF_PATH = ARTIFACTS_DIR / "proof.bin"
TAMPERED_PROOF_PATH = ARTIFACTS_DIR / "proof_tampered.bin"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "results.json"
RESULTS_CSV_PATH = ARTIFACTS_DIR / "results.csv"

REQUIRED = [
    ("settings.json", SETTINGS_PATH),
    ("model.compiled", COMPILED_PATH),
    ("kzg.srs", SRS_PATH),
    ("vk.key", VK_PATH),
    ("pk.key", PK_PATH),
    ("input.json", INPUT_PATH),
]


def timed_call(name: str, fn, *args):
    print(f"[{name}] start...", flush=True)
    start = time.perf_counter()
    result = fn(*args)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    print(f"[{name}] done ({elapsed_ms:.0f} ms)", flush=True)
    return result, elapsed_ms


def tamper_binary_file(src: Path, dst: Path) -> None:
    payload = bytearray(src.read_bytes())
    if not payload:
        raise RuntimeError("proof file is empty")
    index = len(payload) // 2
    payload[index] ^= 0x01
    dst.write_bytes(payload)


def print_table(rows):
    headers = [
        "Case",
        "Verification result",
        "Settings time (ms)",
        "Witness time (ms)",
        "Proof time (ms)",
        "Verify time (ms)",
        "Note",
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(widths[i], len(str(row[i]))) for i in range(len(headers))]

    def fmt_line(items):
        return " | ".join(str(items[i]).ljust(widths[i]) for i in range(len(items)))

    separator = "-+-".join("-" * w for w in widths)
    print(fmt_line(headers))
    print(separator)
    for row in rows:
        print(fmt_line(row))


def main():
    missing = [name for name, path in REQUIRED if not path.exists()]
    if missing:
        print("Missing artifacts (setup incomplete?):", ", ".join(missing), file=sys.stderr)
        sys.exit(1)

    pk_gb = PK_PATH.stat().st_size / (1024**3)
    print(f"Resuming from setup-complete state (pk.key ≈ {pk_gb:.1f} GB)", flush=True)

    _, t_witness = timed_call(
        "gen_witness",
        ezkl.gen_witness,
        str(INPUT_PATH),
        str(COMPILED_PATH),
        str(WITNESS_PATH),
        None,
        None,
    )

    _, t_proof = timed_call(
        "prove",
        ezkl.prove,
        str(WITNESS_PATH),
        str(COMPILED_PATH),
        str(PK_PATH),
        str(PROOF_PATH),
        str(SRS_PATH),
    )

    verify_ok, t_verify = timed_call(
        "verify_honest",
        ezkl.verify,
        str(PROOF_PATH),
        str(SETTINGS_PATH),
        str(VK_PATH),
        str(SRS_PATH),
        False,
    )

    tamper_binary_file(PROOF_PATH, TAMPERED_PROOF_PATH)

    tampered_note = ""
    tampered_verify_ms = None
    tampered_result = "FAILED"
    try:
        verify_tampered, tampered_verify_ms = timed_call(
            "verify_tampered",
            ezkl.verify,
            str(TAMPERED_PROOF_PATH),
            str(SETTINGS_PATH),
            str(VK_PATH),
            str(SRS_PATH),
            False,
        )
        if verify_tampered:
            tampered_result = "UNEXPECTED_PASS"
            tampered_note = "Tampered proof was still accepted."
        else:
            tampered_result = "FAILED"
            tampered_note = "Tampered proof rejected as expected."
    except Exception as exc:
        tampered_result = "FAILED"
        tampered_note = f"Tampered proof rejected with error: {exc}"

    honest_result = "PASSED" if verify_ok else "FAILED"

    result_rows = [
        {
            "case": "Honest",
            "verification_result": honest_result,
            "settings_time_ms": "-",
            "witness_time_ms": round(t_witness, 2),
            "proof_time_ms": round(t_proof, 2),
            "verify_time_ms": round(t_verify, 2),
            "note": "Resumed after setup; settings/setup time omitted.",
        },
        {
            "case": "Tampered proof",
            "verification_result": tampered_result,
            "settings_time_ms": "-",
            "witness_time_ms": "-",
            "proof_time_ms": "-",
            "verify_time_ms": "-" if tampered_verify_ms is None else round(tampered_verify_ms, 2),
            "note": tampered_note,
        },
    ]

    RESULTS_JSON_PATH.write_text(
        json.dumps(result_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with RESULTS_CSV_PATH.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "case",
                "verification_result",
                "settings_time_ms",
                "witness_time_ms",
                "proof_time_ms",
                "verify_time_ms",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(result_rows)

    print_table(
        [
            [
                row["case"],
                row["verification_result"],
                row["settings_time_ms"],
                row["witness_time_ms"],
                row["proof_time_ms"],
                row["verify_time_ms"],
                row["note"],
            ]
            for row in result_rows
        ]
    )
    print(f"\nSaved: {RESULTS_JSON_PATH}")
    print(f"Saved: {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
