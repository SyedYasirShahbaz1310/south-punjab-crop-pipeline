"""Numerical equivalence verification harness for Serial vs Parallel outputs.

Compares `results/serial_output.json` against `results/parallel_output.json`
(or a fault-tolerance-recovered output) across every district, every field,
integer mask/pixel counts, floating-point NDVI statistics (mean/min/max/std),
and anomaly alerts within a configurable tolerance (default: 1e-5).

Usage:
    python src/benchmarks/verify.py
    python src/benchmarks/verify.py --parallel results/ft_recovered_output.json --tol 1e-5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_VERIFY_TOL, PARALLEL_OUTPUT_PATH, SERIAL_OUTPUT_PATH

FLOAT_METRICS_FIELD: Tuple[str, ...] = ("mean_ndvi", "min_ndvi", "max_ndvi", "std_ndvi")
INT_METRICS_FIELD: Tuple[str, ...] = (
    "total_pixel_count",
    "valid_pixel_count",
    "masked_pixel_count",
    "cloud_shadow_masked_pixels",
    "other_invalid_pixels",
)
FLOAT_METRICS_DISTRICT: Tuple[str, ...] = ("mean_ndvi", "min_ndvi", "max_ndvi", "std_ndvi", "cloud_masked_pct")
INT_METRICS_DISTRICT: Tuple[str, ...] = (
    "total_pixel_count",
    "valid_pixel_count",
    "masked_pixel_count",
    "cloud_shadow_masked_pixels",
    "other_invalid_pixels",
    "field_count",
    "flagged_field_count",
)


def _compare_float(
    a: Optional[float],
    b: Optional[float],
    tol: float,
) -> Tuple[bool, float]:
    if a is None and b is None:
        return True, 0.0
    if a is None or b is None:
        return False, float("inf")
    diff = abs(float(a) - float(b))
    return diff <= tol, diff


def verify_outputs(
    serial_data: Dict[str, Any],
    parallel_data: Dict[str, Any],
    tol: float = DEFAULT_VERIFY_TOL,
) -> Dict[str, Any]:
    """Compare serial and parallel output payloads and return a structured report."""
    failures: List[str] = []
    metric_errors: Dict[str, List[float]] = {m: [] for m in FLOAT_METRICS_FIELD}
    district_metric_errors: Dict[str, List[float]] = {m: [] for m in FLOAT_METRICS_DISTRICT}
    worst_field: Dict[str, Any] = {"field_id": None, "metric": None, "abs_err": 0.0, "serial": None, "parallel": None}

    # 1. Compare districts
    s_dists = {d["district_slug"]: d for d in serial_data["districts"]}
    p_dists = {d["district_slug"]: d for d in parallel_data["districts"]}
    if set(s_dists.keys()) != set(p_dists.keys()):
        failures.append(f"District set mismatch: serial={sorted(s_dists)} vs parallel={sorted(p_dists)}")

    district_rows: List[Dict[str, Any]] = []
    for slug in sorted(set(s_dists.keys()) & set(p_dists.keys())):
        sd, pd = s_dists[slug], p_dists[slug]
        d_ok = True
        d_max_err = 0.0
        for key in INT_METRICS_DISTRICT:
            if int(sd[key]) != int(pd[key]):
                d_ok = False
                failures.append(f"District {slug} integer mismatch on {key}: serial={sd[key]} vs parallel={pd[key]}")
        for key in FLOAT_METRICS_DISTRICT:
            ok, err = _compare_float(sd[key], pd[key], tol)
            if math.isfinite(err):
                district_metric_errors[key].append(err)
                d_max_err = max(d_max_err, err)
            if not ok:
                d_ok = False
                failures.append(
                    f"District {slug} float mismatch on {key}: serial={sd[key]} vs parallel={pd[key]} (err={err:.3e} > {tol:.1e})"
                )
        district_rows.append(
            {
                "district": sd["district"],
                "valid_pixels": sd["valid_pixel_count"],
                "mean_ndvi_serial": sd["mean_ndvi"],
                "mean_ndvi_parallel": pd["mean_ndvi"],
                "max_abs_err": d_max_err,
                "status": "PASS" if d_ok else "FAIL",
            }
        )

    # 2. Compare fields
    s_fields = {f["field_id"]: f for f in serial_data["fields"]}
    p_fields = {f["field_id"]: f for f in parallel_data["fields"]}
    if set(s_fields.keys()) != set(p_fields.keys()):
        only_s = sorted(set(s_fields) - set(p_fields))
        only_p = sorted(set(p_fields) - set(s_fields))
        failures.append(f"Field ID set mismatch: only_serial={only_s[:5]} only_parallel={only_p[:5]}")

    int_mismatches = 0
    alert_mismatches = 0
    fields_checked = 0
    for fid in sorted(set(s_fields.keys()) & set(p_fields.keys())):
        sf, pf = s_fields[fid], p_fields[fid]
        fields_checked += 1
        for key in INT_METRICS_FIELD:
            if int(sf[key]) != int(pf[key]):
                int_mismatches += 1
                if int_mismatches <= 10:
                    failures.append(f"Field {fid} integer mismatch on {key}: serial={sf[key]} vs parallel={pf[key]}")
        for key in FLOAT_METRICS_FIELD:
            ok, err = _compare_float(sf[key], pf[key], tol)
            if math.isfinite(err):
                metric_errors[key].append(err)
                if err > worst_field["abs_err"]:
                    worst_field = {
                        "field_id": fid,
                        "metric": key,
                        "abs_err": err,
                        "serial": sf[key],
                        "parallel": pf[key],
                    }
            if not ok:
                failures.append(
                    f"Field {fid} float mismatch on {key}: serial={sf[key]} vs parallel={pf[key]} (err={err:.3e} > {tol:.1e})"
                )
        if bool(sf["anomaly_flagged"]) != bool(pf["anomaly_flagged"]) or sf["alert_level"] != pf["alert_level"]:
            alert_mismatches += 1
            failures.append(
                f"Field {fid} alert mismatch: serial=({sf['anomaly_flagged']}, {sf['alert_level']}) "
                f"vs parallel=({pf['anomaly_flagged']}, {pf['alert_level']})"
            )

    # 3. Compare global alert lists
    s_alert_ids = {a["field_id"] for a in serial_data.get("alerts", [])}
    p_alert_ids = {a["field_id"] for a in parallel_data.get("alerts", [])}
    alerts_exact_match = s_alert_ids == p_alert_ids
    if not alerts_exact_match:
        failures.append(
            f"Global alert set mismatch: only_serial={sorted(s_alert_ids - p_alert_ids)} "
            f"only_parallel={sorted(p_alert_ids - s_alert_ids)}"
        )

    def _stats(errs: List[float]) -> Dict[str, float]:
        if not errs:
            return {"max_abs_err": 0.0, "rmse": 0.0}
        return {
            "max_abs_err": max(errs),
            "rmse": math.sqrt(sum(e * e for e in errs) / len(errs)),
        }

    field_error_summary = {m: _stats(errs) for m, errs in metric_errors.items()}
    district_error_summary = {m: _stats(errs) for m, errs in district_metric_errors.items()}

    serial_time = float(serial_data.get("timings_s", {}).get("total_wall_time_s", 0.0))
    parallel_time = float(parallel_data.get("timings_s", {}).get("total_wall_time_s", 0.0))
    speedup = (serial_time / parallel_time) if parallel_time > 0 else None

    return {
        "passed": len(failures) == 0,
        "tolerance": tol,
        "districts_checked": len(district_rows),
        "fields_checked": fields_checked,
        "int_mismatches": int_mismatches,
        "alert_mismatches": alert_mismatches,
        "alerts_exact_match": alerts_exact_match,
        "flagged_fields_serial": len(s_alert_ids),
        "flagged_fields_parallel": len(p_alert_ids),
        "field_error_summary": field_error_summary,
        "district_error_summary": district_error_summary,
        "worst_field": worst_field,
        "district_rows": district_rows,
        "serial_backend": serial_data.get("execution", {}).get("execution_backend"),
        "parallel_backend": parallel_data.get("execution", {}).get("execution_backend"),
        "serial_time_s": serial_time,
        "parallel_time_s": parallel_time,
        "speedup": speedup,
        "failures": failures,
    }


def format_report(report: Dict[str, Any], serial_path: Path, parallel_path: Path) -> str:
    lines: List[str] = []
    status = "PASSED" if report["passed"] else "FAILED"
    lines.append("=" * 94)
    lines.append(f"NUMERICAL EQUIVALENCE VERIFICATION REPORT  |  STATUS: {status}  (tol = {report['tolerance']:.1e})")
    lines.append("=" * 94)
    lines.append(f"Serial output   : {serial_path} ({report['serial_backend']}, {report['serial_time_s']:.3f}s)")
    lines.append(f"Parallel output : {parallel_path} ({report['parallel_backend']}, {report['parallel_time_s']:.3f}s)")
    if report["speedup"] is not None:
        lines.append(f"Observed wall-time ratio (serial/parallel): {report['speedup']:.2f}x  (single-run smoke timing)")
    lines.append("-" * 94)
    lines.append(f"{'District':<18} {'ValidPx':>10} {'SerialMean':>12} {'ParallelMean':>13} {'MaxAbsErr':>12} {'Status':>8}")
    lines.append("-" * 94)
    for row in report["district_rows"]:
        sm = f"{row['mean_ndvi_serial']:.8f}" if row["mean_ndvi_serial"] is not None else "N/A"
        pm = f"{row['mean_ndvi_parallel']:.8f}" if row["mean_ndvi_parallel"] is not None else "N/A"
        lines.append(
            f"{row['district']:<18} {row['valid_pixels']:>10,} {sm:>12} {pm:>13} {row['max_abs_err']:>12.3e} {row['status']:>8}"
        )
    lines.append("-" * 94)
    lines.append(f"Per-Field Error Summary ({report['fields_checked']} fields checked):")
    for metric, st in report["field_error_summary"].items():
        lines.append(f"  {metric:<12}  max_abs_err = {st['max_abs_err']:.3e}   rmse = {st['rmse']:.3e}")
    wf = report["worst_field"]
    if wf["field_id"] is not None:
        lines.append(
            f"Worst field diff: {wf['field_id']}.{wf['metric']} = {wf['abs_err']:.3e} "
            f"(serial={wf['serial']}, parallel={wf['parallel']})"
        )
    lines.append(
        f"Integer count mismatches: {report['int_mismatches']} | "
        f"Alert mismatches: {report['alert_mismatches']} | "
        f"Flagged fields: serial={report['flagged_fields_serial']}, parallel={report['flagged_fields_parallel']} "
        f"(exact_match={report['alerts_exact_match']})"
    )
    if report["failures"]:
        lines.append("-" * 94)
        lines.append("FAILURES:")
        for msg in report["failures"][:25]:
            lines.append(f"  - {msg}")
    lines.append("=" * 94)
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify numerical equivalence of serial vs parallel pipeline outputs.")
    parser.add_argument("--serial", type=Path, default=SERIAL_OUTPUT_PATH)
    parser.add_argument("--parallel", type=Path, default=PARALLEL_OUTPUT_PATH)
    parser.add_argument("--tol", type=float, default=DEFAULT_VERIFY_TOL)
    parser.add_argument("--report-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    serial_data = json.loads(args.serial.read_text(encoding="utf-8"))
    parallel_data = json.loads(args.parallel.read_text(encoding="utf-8"))

    report = verify_outputs(serial_data, parallel_data, tol=args.tol)
    text = format_report(report, args.serial, args.parallel)
    print(text)

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(text + "\n", encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
