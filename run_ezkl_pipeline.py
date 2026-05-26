import csv
import json
import shutil
import time
from pathlib import Path

import ezkl
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "ezkl_experiment"
MODEL_PATH = ARTIFACTS_DIR / "model.onnx"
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


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 4)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def timed_call(name, fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def prepare_model_and_input():
    torch.manual_seed(42)
    model = TinyMLP().eval()
    x = torch.tensor([[0.5, -1.2, 0.3]], dtype=torch.float32)

    torch.onnx.export(
        model,
        x,
        MODEL_PATH,
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
    )

    input_payload = {"input_data": [[0.5, -1.2, 0.3]]}
    INPUT_PATH.write_text(json.dumps(input_payload), encoding="utf-8")


def make_run_args():
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "private"
    run_args.param_visibility = "fixed"
    run_args.output_visibility = "public"
    return run_args


def generate_srs_from_settings(settings_path: Path, srs_path: Path) -> None:
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    logrows = int(settings["run_args"]["logrows"])
    ezkl.gen_srs(str(srs_path), logrows)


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
    if ARTIFACTS_DIR.exists():
        shutil.rmtree(ARTIFACTS_DIR)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    prepare_model_and_input()
    run_args = make_run_args()

    ok, t_settings = timed_call(
        "gen_settings", ezkl.gen_settings, str(MODEL_PATH), str(SETTINGS_PATH), run_args
    )
    if not ok:
        raise RuntimeError("gen_settings failed")

    ok, _ = timed_call(
        "compile_circuit", ezkl.compile_circuit, str(MODEL_PATH), str(COMPILED_PATH), str(SETTINGS_PATH)
    )
    if not ok:
        raise RuntimeError("compile_circuit failed")

    _, _ = timed_call("gen_srs", generate_srs_from_settings, SETTINGS_PATH, SRS_PATH)

    ok, _ = timed_call(
        "setup", ezkl.setup, str(COMPILED_PATH), str(VK_PATH), str(PK_PATH), str(SRS_PATH), None, False
    )
    if not ok:
        raise RuntimeError("setup failed")

    _, t_witness = timed_call(
        "gen_witness", ezkl.gen_witness, str(INPUT_PATH), str(COMPILED_PATH), str(WITNESS_PATH), None, None
    )

    _, t_proof = timed_call(
        "prove", ezkl.prove, str(WITNESS_PATH), str(COMPILED_PATH), str(PK_PATH), str(PROOF_PATH), str(SRS_PATH)
    )

    verify_ok, t_verify = timed_call(
        "verify_honest", ezkl.verify, str(PROOF_PATH), str(SETTINGS_PATH), str(VK_PATH), str(SRS_PATH), False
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
            "settings_time_ms": round(t_settings, 2),
            "witness_time_ms": round(t_witness, 2),
            "proof_time_ms": round(t_proof, 2),
            "verify_time_ms": round(t_verify, 2),
            "note": "Expected pass.",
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

    table_rows = [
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
    print_table(table_rows)
    print(f"\nSaved: {RESULTS_JSON_PATH}")
    print(f"Saved: {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
