"""Validate the isolated fan reruns, compare the accepted cases, and replay checksums."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIN = 298.15
OLD = ROOT / "inputs/v3_0"
MANIFEST = ROOT / "sha256_manifest.json"
SUMMARY = ROOT / "comparison_v3_0_vs_v3_1.csv"
BASIS = json.loads((ROOT / "references/fan_pressure_basis.json").read_text(encoding="utf-8"))
AREA = BASIS["modelled_fan_area_m2"]


def load_static():
    with (OLD / "fan_pq_table.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    speeds = np.array([float(row["flow_m3_min"]) / (60 * AREA) for row in rows])
    pressures = np.array([float(row["pressure_rise_pa"]) for row in rows])
    return speeds, pressures, BASIS["reference_fan_density_kg_m3"], BASIS["v3_inlet_face_density"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def float_rows(path):
    text = path.read_text(encoding="ascii")
    values = dict(re.findall(r"^\s*(inlet|outlet|Net)\s+([-+.0-9Ee]+)\s*$", text, re.M))
    require(set(values) == {"inlet", "outlet", "Net"}, f"Missing native flux rows: {path}")
    return {key: float(value) for key,value in values.items()}


def get_new(case_id, run_id, diag_id, trial_curve=False):
    folder = ROOT/"raw"/run_id
    metrics = read_json(folder/"metrics.json")
    diagnostic = read_json(ROOT/f"diagnostics/{diag_id}.json")
    setup = read_json(folder/"setup.json")
    require(metrics["case_id"]==case_id and setup["case_id"]==case_id and metrics["temperature_units"]=="K",
            f"Case mismatch in {run_id}")
    require(setup["fan"]["momentum"]["pressure_jump"]["option"]=="piecewise-linear",f"Bad fan type in {run_id}")
    require(setup["discretization"]["discretization_scheme"]["temperature"] == "second-order-upwind",
            f"Energy changed from second-order upwind in {run_id}")
    require(setup["wall"]["thermal_condition"] == "Coupled" and not setup["wall"]["enable_shell_conduction"],
            f"Wrong wall setup in {run_id}")
    fan_native = setup["fan"]["momentum"]["pressure_jump"]["piecewise_linear"]["data_points"]
    curve = "references/fan_pq_diagnostic_57_points.csv" if trial_curve else "fan_pq_v3_1.csv"
    with (ROOT/curve).open(newline="") as handle:
        target = [{"item":float(r["velocity_m_s"]), "value":float(r["total_jump_pa"])} for r in csv.DictReader(handle)]
    require(fan_native==target, f"Native jump coordinates differ in {run_id}")
    for name, expected in metrics["flux_sha256"].items():
        require(digest(folder/name)==expected, f"Flux report hash differs: {run_id}/{name}")
    mass = float_rows(folder/"mass_flow.txt")
    heat = float_rows(folder/"heat_transfer.txt")
    require(mass["inlet"]>0>mass["outlet"], f"Expected Fluent oriented flow in {run_id}")
    m_error = 100*abs(mass["Net"])/mass["inlet"]
    e_error = 100*abs(-(heat["inlet"]+heat["outlet"])-200)/200
    dt = metrics["tim_hot_k"]-metrics["tim_cold_k"]
    require(all(math.isfinite(v) for v in (metrics["energy_residual"],m_error,e_error,dt,metrics["tmax_k"])),
            f"Nonfinite values in {run_id}")
    require(m_error<.1 and e_error<1 and 0<=metrics["energy_residual"]<1e-6,
            f"Conservation/energy residual failed in {run_id}: mass {m_error}, energy {e_error}, residual {metrics['energy_residual']}")
    require(metrics["monitor_samples"]>=30 and metrics["tmax_span_k"]<=.01 and metrics["pressure_monitor_span_pa"]<=.01,
            f"Monitor spans failed in {run_id}")
    require(abs(dt-2.07)<=.05*2.07 and metrics["tmax_k"]>metrics["inlet_k"],
            f"TIM/temperature failed in {run_id}")
    require(abs(metrics["tmax_k"]-diagnostic["module_tmax_k"])<1e-6,
            f"Raw CFF temperature did not match native monitor in {run_id}")
    require(abs(metrics["fluid_min_k"]-diagnostic["minimum"]["t_k"])<1e-6,
            f"Raw CFF air minimum did not match Fluent report in {run_id}")
    speeds, pressures, rho, _ = load_static()
    q = metrics["q_in_m3_s"]
    speed = q/AREA
    require(speeds[0] < speed < speeds[-1], f"Fan working point is outside plotted range in {run_id}")
    p_dynamic = .5*rho*speed**2
    p_static = float(np.interp(speed,speeds,pressures))
    p_total = p_static+p_dynamic
    total = metrics["pt_in_pa"]
    error = 100*abs(total-p_total)/p_total
    require(total>0 and error<2, f"Aligned P-Q check failed in {run_id}: {error}%")
    return dict(metrics, mass_in_kg_s=mass["inlet"], mass_error_pct=m_error, energy_error_pct=e_error,
                tim_dt_k=dt, curve_static_pa=p_static, velocity_correction_pa=p_dynamic,
                matched_total_pa=p_total, fan_static_equivalent_pa=total-p_dynamic,
                pq_error_pct=error, diagnostic=diagnostic, run_id=run_id)


def get_old(case_id):
    row = read_json(OLD/f"raw/{case_id}/metrics.json")
    d = read_json(ROOT/f"diagnostics/v3_0_{case_id}.json")
    with (OLD/"summary_v3.csv").open(newline="") as handle:
        checksum_row = next(item for item in csv.DictReader(handle) if item["case_id"] == case_id)
    for key in ("mass_error_pct", "energy_error_pct"):
        row[key] = float(checksum_row[key])
    _, _, rho, _ = load_static()
    correction=.5*rho*(row["q_in_m3_s"]/AREA)**2
    return dict(row, tim_dt_k=row["tim_hot_k"]-row["tim_cold_k"],
                velocity_correction_pa=correction, fan_static_equivalent_pa=row["pt_in_pa"]-correction,
                diagnostic=d, run_id=f"v3.0_{case_id}")


def comparison(b_new, c_new):
    old_b,old_c=get_old("B"),get_old("C")
    data=[old_c,c_new,old_b,b_new]
    rows=[
        ("case_id", [r["run_id"] for r in data]),
        ("flow_m3_min", [60*r["q_in_m3_s"] for r in data]),
        ("fan_total_rise_pa", [r["pt_in_pa"] for r in data]),
        ("fan_static_equivalent_pa", [r["fan_static_equivalent_pa"] for r in data]),
        ("fan_face_static_pa", [r["fan_face_static_pa"] for r in data]),
        ("bulk_velocity_pressure_pa", [r["velocity_correction_pa"] for r in data]),
        ("corrected_curve_total_pa", [r.get("matched_total_pa","") for r in data]),
        ("aligned_pq_error_pct", [r.get("pq_error_pct","") for r in data]),
        ("module_peak_c", [r["tmax_k"]-273.15 for r in data]),
        ("tim_delta_k", [r["tim_dt_k"] for r in data]),
        ("air_min_k", [r["diagnostic"]["minimum"]["t_k"] for r in data]),
        ("air_undershoot_k", [max(0,TIN-r["diagnostic"]["minimum"]["t_k"]) for r in data]),
        ("cold_cell_count_T_lt_298_15", [r["diagnostic"]["cold_count"] for r in data]),
        ("cold_air_volume_pct", [100*r["diagnostic"]["cold_volume_fraction"] for r in data]),
        ("cold_cell_count_undershoot_gt_0_01_k", [r["diagnostic"]["cold_count_below_inlet_minus_0_01_k"] for r in data]),
        ("cold_deficit_integral_k_m3", [r["diagnostic"]["cold_deficit_volume_integral_k_m3"] for r in data]),
        ("mass_imbalance_pct", [r.get("mass_error_pct","") for r in data]),
        ("energy_imbalance_pct", [r.get("energy_error_pct","") for r in data]),
        ("energy_residual", [r["energy_residual"] for r in data]),
        ("18_minus_9_peak_k", [old_b["tmax_k"]-old_c["tmax_k"],b_new["tmax_k"]-c_new["tmax_k"],"",""]),
        ("18_minus_9_gap_change_k", ["",(b_new["tmax_k"]-c_new["tmax_k"])-(old_b["tmax_k"]-old_c["tmax_k"]),"",""]),
    ]
    handle=io.StringIO(newline="")
    writer=csv.writer(handle,lineterminator="\n")
    writer.writerow(["metric","9_fin_v3_0","9_fin_v3_1","18_fin_v3_0","18_fin_v3_1"])
    writer.writerows([label,*values] for label,values in rows)
    return handle.getvalue().encode("utf-8"),data


def manifest():
    evidence = {ROOT / "fan_pq_v3_1.csv", Path(__file__).resolve()}
    for folder in ("inputs", "references", "raw", "diagnostics"):
        evidence.update(path for path in (ROOT / folder).rglob("*") if path.is_file())
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(evidence)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-run",default="B_29")
    parser.add_argument("--c-run",default="C_filter_lsq")
    parser.add_argument("--b-diag",default="v3_1_B_29")
    parser.add_argument("--c-diag",default="v3_1_C_filter_lsq")
    parser.add_argument("--verify-replay",action="store_true")
    args=parser.parse_args()
    new_b=get_new("B",args.b_run,args.b_diag)
    new_c=get_new("C",args.c_run,args.c_diag)
    for result in (new_b,new_c):
        reload_check=read_json(ROOT/"raw"/result["run_id"]/"reloaded_fan.json")
        require(reload_check["matches_within_1e_8_si"] and reload_check["loaded_curve_points"]==29,
                f"Saved fan curve readback missing for {result['run_id']}")
    csv_bytes,data=comparison(new_b,new_c)
    inventory=manifest()
    if args.verify_replay:
        require(inventory==read_json(MANIFEST),"Raw evidence hash mismatch on replay")
        require(SUMMARY.read_bytes()==csv_bytes,"Comparison CSV differs on replay")
        print(f"Replay verified all {len(inventory)} hashes and the exact comparison CSV.")
        return
    require(not MANIFEST.exists(), "Evidence already sealed. Use --verify-replay.")
    SUMMARY.write_bytes(csv_bytes)
    MANIFEST.write_text(json.dumps(inventory,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(f"Sealed {len(inventory)} evidence files.")
    for item in data:
        print(item["run_id"], "m3/min", item["q_in_m3_s"]*60, "fan Pa", item["pt_in_pa"],
              "peak C",item["tmax_k"]-273.15,"air min K",item["diagnostic"]["minimum"]["t_k"],
              "P-Q error %",item.get("pq_error_pct"))


if __name__=="__main__":
    main()
