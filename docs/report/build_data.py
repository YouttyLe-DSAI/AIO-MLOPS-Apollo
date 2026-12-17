"""Turn the official benchmark files (benchmarks/) into the numbers and chart data of the report and the slides.

    python3 docs/report/build_data.py

Writes docs/report/gen/: numbers.tex (one LaTeX macro per number, e.g. \\intMax) and one CSV per chart series.
Standard library only. The result tables and charts of report.tex and slides.tex use only these values.
"""

from __future__ import annotations

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH, GEN = ROOT / "benchmarks", Path(__file__).resolve().parent / "gen"
MODELS = {  # macro prefix -> model_version_id
    "base": "resnet18-baseline-fp32-v1", "half": "resnet18-baseline-fp16-v1", "int": "resnet18-baseline-int8-v1",
    "prune": "resnet18-pruned-fp32-v1", "dist": "resnet18-distilled-fp32-v1"}


def vn(x: float, digits: int = 0) -> str:
    """1234.5 -> 1.234,5 (Vietnamese number format)."""
    x = Decimal(str(round(x, 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def signed(x: float, digits: int = 2) -> str:
    return "0" + "," + "0" * digits if abs(x) < 0.5 * 10 ** -digits else ("+" if x > 0 else "$-$") + vn(abs(x), digits)


def latest(mvid: str) -> Path:
    runs = sorted(BENCH.glob(f"{mvid}_*"))
    if not runs:
        raise SystemExit(f"no benchmark of {mvid} in {BENCH}")
    return runs[-1]


def load(mvid: str) -> dict:
    folder = latest(mvid)
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["status"] != "completed" or meta.get("failed_points"):
        raise SystemExit(f"{folder.name}: status {meta['status']}, failed points {meta.get('failed_points')}")
    rows = [{k: float(v) for k, v in r.items() if v} for r in csv.DictReader((folder / "summary.csv").open())]
    if len(rows) != 12:
        raise SystemExit(f"{folder.name}: {len(rows)} points, expected 12")
    points = {(int(r["concurrency"]), int(r["batch_size"])): r for r in rows}
    best = max(rows, key=lambda r: r["images_per_s_mean"])
    return {"folder": folder.name, "points": points, "best": best,
            "smoke": json.loads((folder / "smoke_test.json").read_text()),
            "vram": max(r["gpu_vram_peak_mib_mean"] for r in rows),
            "cv": max(r["images_per_s_std"] / r["images_per_s_mean"] for r in rows) * 100}


def evidence(mvid: str, name: str) -> dict:
    return json.loads((BENCH / "compression" / mvid / name).read_text())


def main() -> None:
    GEN.mkdir(exist_ok=True)
    data = {key: load(mvid) for key, mvid in MODELS.items()}
    base = data["base"]
    macros: dict[str, str] = {}
    for key, d in data.items():
        one = d["points"][1, 1]
        top1 = d["smoke"]["offline_top1_accuracy"] * 100  # same number as on the Portal; smokeMax bounds the gap to Triton
        macros |= {
            f"{key}Top": vn(top1, 2), f"{key}Delta": signed(top1 - base["smoke"]["offline_top1_accuracy"] * 100),
            f"{key}Max": vn(d["best"]["images_per_s_mean"]),
            f"{key}MaxAt": f'{int(d["best"]["concurrency"])} luồng, batch {int(d["best"]["batch_size"])}',
            f"{key}Speed": vn(d["best"]["images_per_s_mean"] / base["best"]["images_per_s_mean"], 1),
            f"{key}One": vn(one["images_per_s_mean"]),
            f"{key}Pnf": vn(one["p95_latency_ms_mean"], 2), f"{key}Pnn": vn(one["p99_latency_ms_mean"], 2),
            f"{key}Infer": vn(one["triton_compute_infer_ms_mean"], 2),
            f"{key}Util": vn(one["gpu_util_mean_pct_mean"]),
            f"{key}PnfCut": vn((1 - one["p95_latency_ms_mean"] / base["points"][1, 1]["p95_latency_ms_mean"]) * 100),
            f"{key}Vram": vn(d["vram"]), f"{key}Cv": vn(d["cv"], 1),
            f"{key}Run": d["folder"].replace("_", r"\_"),
        }
        for batch in (1, 8):
            with (GEN / f"{key}-b{batch}.csv").open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["i", "concurrency", "kimages", "p95", "gpu"])
                for i, c in enumerate((1, 2, 4, 8, 16, 32)):  # i = evenly spaced position on the chart
                    p = d["points"][c, batch]
                    w.writerow([i, c, round(p["images_per_s_mean"] / 1000, 3), round(p["p95_latency_ms_mean"], 3),
                                round(p["gpu_util_mean_pct_mean"], 1)])
    macros["cvMax"] = vn(max(d["cv"] for d in data.values()), 1)
    macros["smokeMax"] = vn(max(d["smoke"]["diff_pp"] for d in data.values()), 2)
    for key in ("half", "int", "prune", "dist"):
        e = evidence(MODELS[key], "evaluation.json")
        macros[f"{key}Onnx"] = vn(e["onnx_bytes"] / 2 ** 20, 1)
        macros[f"{key}Engine"] = vn(e["engine_bytes"] / 2 ** 20, 1)
    p = evidence(MODELS["prune"], "pruning.json")
    macros |= {"pruneParamsBefore": vn(p["before"]["params"]), "pruneParamsAfter": vn(p["after"]["params"]),
               "pruneMacsBefore": vn(p["before"]["macs"] / 1e6, 1), "pruneMacsAfter": vn(p["after"]["macs"] / 1e6, 1),
               "pruneCut": vn(p["params_removed"] * 100, 1), "pruneMacsCut": vn(p["macs_removed"] * 100, 1),
               "pruneValBefore": vn(p["val_accuracy_before_finetuning"] * 100, 2)}
    c = evidence(MODELS["int"], "calibration.json")
    macros |= {"calImages": vn(c["images"]), "calOverlap": vn(c["in_validation"]), "calMethod": c["method"],
               **{"cal" + k.title(): vn(v * 100, 2) for k, v in c["validation_accuracy"].items()}}
    lines = ["% Generated by build_data.py from benchmarks/. Do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    # bars: one value per model, in the order of the report's tables
    with (GEN / "bars.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["i", "kimages", "p95"])
        for i, d in enumerate(data.values()):
            w.writerow([i, round(d["best"]["images_per_s_mean"] / 1000, 3), round(d["points"][1, 1]["p95_latency_ms_mean"], 3)])
    for key, d in data.items():
        print(f"{key:6} {d['folder']:52} max {macros[key + 'Max']:>7} img/s  p95 {macros[key + 'Pnf']} ms  "
              f"top-1 {macros[key + 'Top']} %  VRAM {macros[key + 'Vram']} MiB  CV {macros[key + 'Cv']} %")


if __name__ == "__main__":
    main()
