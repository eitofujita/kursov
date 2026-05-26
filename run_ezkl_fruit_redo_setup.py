"""破損した pk.key / vk.key を再生成し、witness → prove → verify まで実行する。

原因: WSL 再起動などで setup 中の pk.key が途中で切れると
  prove: failed to fill whole buffer
が出る。

使い方:
  source .venv/bin/activate
  nohup python run_ezkl_fruit_redo_setup.py > ezkl_fruit_setup.log 2>&1 &
  tail -f ezkl_fruit_setup.log

注意: setup は 30 分前後、pk.key は ~12 GB。WSL メモリ 24GB 推奨。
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

SETUP_REQUIRED = [
    ("settings.json", SETTINGS_PATH),
    ("model.compiled", COMPILED_PATH),
    ("kzg.srs", SRS_PATH),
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
    index = len(payload) // 2
    payload[index] ^= 0x01
    dst.write_bytes(payload)


def print_table(rows):
    headers = [
        "Case",
        "Verification result",
        "Setup time (ms)",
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


def remove_keys() -> None:
    for path in (PK_PATH, VK_PATH, PROOF_PATH, TAMPERED_PROOF_PATH):
        if path.exists():
            print(f"Removing {path.name} ({path.stat().st_size / (1024**3):.2f} GB)", flush=True)
            path.unlink()


def main():
    missing = [name for name, path in SETUP_REQUIRED if not path.exists()]
    if missing:
        print("Missing:", ", ".join(missing), file=sys.stderr)
        sys.exit(1)

    if PK_PATH.exists():
        print(f"Old pk.key size: {PK_PATH.stat().st_size / (1024**3):.2f} GB (likely corrupt)", flush=True)
    remove_keys()

    ok, t_setup = timed_call(
        "setup",
        ezkl.setup,
        str(COMPILED_PATH),
        str(VK_PATH),
        str(PK_PATH),
        str(SRS_PATH),
        None,
        False,
    )
    if not ok:
        raise RuntimeError("setup failed")

    pk_gb = PK_PATH.stat().st_size / (1024**3)
    print(f"New pk.key: {pk_gb:.2f} GB", flush=True)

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
        tampered_result = "UNEXPECTED_PASS" if verify_tampered else "FAILED"
        tampered_note = (
            "Tampered proof was still accepted."
            if verify_tampered
            else "Tampered proof rejected as expected."
        )
    except Exception as exc:
        tampered_note = f"Tampered proof rejected with error: {exc}"

    honest_result = "PASSED" if verify_ok else "FAILED"
    result_rows = [
        {
            "case": "Honest",
            "verification_result": honest_result,
            "setup_time_ms": round(t_setup, 2),
            "witness_time_ms": round(t_witness, 2),
            "proof_time_ms": round(t_proof, 2),
            "verify_time_ms": round(t_verify, 2),
            "note": "Setup redone after corrupt pk.key.",
        },
        {
            "case": "Tampered proof",
            "verification_result": tampered_result,
            "setup_time_ms": "-",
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
                "setup_time_ms",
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
                row["setup_time_ms"],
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
