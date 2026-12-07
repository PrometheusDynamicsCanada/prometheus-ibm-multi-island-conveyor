#!/usr/bin/env python3
"""
Standalone Offline Raw-Archive Replay, Full 8Q-22Q Noiseless Statevector & Observable
Recomputation, Comparator-Split Win Audit & IP-Boundary Verifier for
`prometheus-ibm-multi-island-conveyor` (0 cloud credentials, Python 3 + numpy only).

Independently verifies:
  1. Byte-for-byte SHA-256 digests across all 167 tracked files and all 153 gzipped
     per-shot chronological archives (`300` PUBs, `3,779,712` physical shots,
     `21.470895` settled IBM Quantum Resource Units across `ibm_fez`, `ibm_marrakesh`,
     and `ibm_kingston`).
  2. Exact noiseless OpenQASM 2.0 statevector distributions `P_ideal(x)` simulated from
     scratch in pure `numpy` for all 11 logical benchmark circuits (`8Q` through `22Q`,
     up to `2^22 = 4,194,304` Hilbert-space basis states).
  3. Full recomputation of all 7 distributional observables (`fb`, `fh`, `kl_bits`,
     `tvd`, `hop`, `xeb`, `shannon_entropy_bits`) plus `ideal_shannon_entropy_bits`
     and Stage 1 `10,000`-shot block trajectories directly from the `3,779,712` raw
     recorded shot bitstrings (`pub_bitstrings`).
  4. Exact cohort means, medians, comparator-split win counts (`27/27` three-way cells
     vs. both Qiskit SABRE O3 and Quantinuum TKET + `17/18` two-way multi-wave cells
     vs. Qiskit SABRE O3), multi-island (`>= 2` islands: `11/16`) vs. quality-gated
     single-island retained (`5/5`) decomposition, and Stage 3A `-51.8%` 2Q gate
     reduction (`48.0` vs. `99.5` calibrated branched-tree subgraph, matching `48.0`
     stock baseline ring gate count).
  5. Strict IP-boundary & typography compliance across all repository files and streams.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SUBSTRINGS = (
    "candidate_origin",
    "chosen_origin",
    "committed_origin",
    "prometheus_routed",
    "active_qubits",
    "per_circuit_regions",
    "recommended_avoid_qubits",
    "recommended_avoid_couplers",
    "quarantined_fault_qubits",
    "localized_fault_qubits",
    "avoid_qubits",
    "avoid_couplers",
    "island_1_qubits",
    "island_2_qubits",
    "prom_qubits",
    "prometheus_multi_candidate_selector",
    "xx_bell",
    "zz_bell",
    "min_hops_to_algorithm",
    "spectator",
    "canary",
    "canaries",
    "essp",
    "gamma_coherence",
    "alpha_scission",
    "golden_lambda",
    "localoracle",
    "genesis_v5",
    "pinn",
    "vorticity",
    "vacuum_memory",
    "rg_asymptote",
    "flux_per_tick",
    "debt_rg",
    "alpha_limit",
    "alpha_fraction",
    "resource_cost_end",
    "r_exec",
    "betti_1",
    "euler_characteristic",
    "users\\willi",
    "users/willi",
)


def _eval_qasm_angle(expr: str) -> float:
    cleaned = expr.strip()
    if not re.fullmatch(r"[0-9eE+\-*/().\s_pi]+", cleaned):
        raise ValueError(f"Unsupported QASM angle expression: {expr}")
    return float(eval(cleaned, {"__builtins__": {}}, {"pi": math.pi}))


def simulate_openqasm2_ideal_probs_numpy(qasm_str: str) -> np.ndarray:
    """
    Pure `numpy` noiseless OpenQASM 2.0 statevector simulator matching Qiskit
    little-endian qubit indexing (`c[n-1]...c[0]` bitstring integer index).
    Handles `8Q` through `22Q` (`4,194,304` amplitudes) without Qiskit installed.
    """
    m_q = re.search(r"qreg\s+q\[(\d+)\];", qasm_str)
    if not m_q:
        raise ValueError("Missing qreg declaration in OpenQASM 2.0 string.")
    n = int(m_q.group(1))
    dim = 1 << n
    sv = np.zeros(dim, dtype=np.complex128)
    sv[0] = 1.0

    inv_s2 = 1.0 / math.sqrt(2.0)
    h_mat = np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=np.complex128)
    x_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)

    for raw in qasm_str.splitlines():
        line = raw.strip().rstrip(";")
        if not line or line.startswith(("OPENQASM", "include", "qreg", "creg", "measure", "barrier", "//")):
            continue
        if line.startswith("cx "):
            qs = [int(x) for x in re.findall(r"q\[(\d+)\]", line)]
            c_q, t_q = qs[0], qs[1]
            sv_nd = sv.reshape((2,) * n)
            ax_c, ax_t = n - 1 - c_q, n - 1 - t_q
            sl0: List[Any] = [slice(None)] * n
            sl1: List[Any] = [slice(None)] * n
            sl0[ax_c] = 1
            sl1[ax_c] = 1
            sl0[ax_t] = 0
            sl1[ax_t] = 1
            tmp = sv_nd[tuple(sl0)].copy()
            sv_nd[tuple(sl0)] = sv_nd[tuple(sl1)]
            sv_nd[tuple(sl1)] = tmp
            continue

        q_idx = int(re.search(r"q\[(\d+)\]", line).group(1))
        if line.startswith("h "):
            mat = h_mat
        elif line.startswith("x "):
            mat = x_mat
        else:
            gname = line.split("(")[0].strip()
            args = [_eval_qasm_angle(a) for a in line.split("(")[1].split(")")[0].split(",")]
            if gname == "u3":
                th, ph, lm = args
                ct, st = math.cos(th / 2.0), math.sin(th / 2.0)
                mat = np.array(
                    [[ct, -np.exp(1.0j * lm) * st], [np.exp(1.0j * ph) * st, np.exp(1.0j * (ph + lm)) * ct]],
                    dtype=np.complex128,
                )
            elif gname == "rx":
                th = args[0]
                ct, st = math.cos(th / 2.0), math.sin(th / 2.0)
                mat = np.array([[ct, -1.0j * st], [-1.0j * st, ct]], dtype=np.complex128)
            elif gname == "ry":
                th = args[0]
                ct, st = math.cos(th / 2.0), math.sin(th / 2.0)
                mat = np.array([[ct, -st], [st, ct]], dtype=np.complex128)
            elif gname == "rz":
                th = args[0]
                mat = np.array([[np.exp(-0.5j * th), 0.0], [0.0, np.exp(0.5j * th)]], dtype=np.complex128)
            else:
                raise ValueError(f"Unsupported OpenQASM gate: {line}")

        # Fast 3D contiguous matrix multiply `(left, 2, right)` for single-qubit gate on `q_idx`
        left = 1 << (n - 1 - q_idx)
        right = 1 << q_idx
        v3 = sv.reshape((left, 2, right))
        u0 = mat[0, 0] * v3[:, 0, :] + mat[0, 1] * v3[:, 1, :]
        u1 = mat[1, 0] * v3[:, 0, :] + mat[1, 1] * v3[:, 1, :]
        v3[:, 0, :] = u0
        v3[:, 1, :] = u1

    probs = np.abs(sv) ** 2
    return probs / float(np.sum(probs))


def compute_observables_from_probs(
    p_ideal: np.ndarray,
    p_meas: np.ndarray,
    total_shots: int,
    n_qubits: int,
    ideal_med: float,
    ideal_ent: float,
) -> Dict[str, float]:
    dim = len(p_ideal)
    fb = float(np.sum(np.sqrt(p_ideal * p_meas)))
    fh = fb * fb
    tvd = float(0.5 * np.sum(np.abs(p_ideal - p_meas)))
    hop = float(np.sum(p_meas[p_ideal > (ideal_med + 1e-12)]))
    xeb = float(float(dim) * float(np.sum(p_ideal * p_meas)) - 1.0)

    kl_dim_cap = float(min(1 << min(20, n_qubits), 1048576))
    eps = 0.5 / max(2.0, float(max(1, total_shots)) + 0.5 * kl_dim_cap)
    nz_i = p_ideal > 1e-15
    q_fl = np.maximum(eps, p_meas[nz_i])
    kl_bits = max(0.0, float(np.sum(p_ideal[nz_i] * np.log2(p_ideal[nz_i] / q_fl))))

    nz_m = p_meas > 0.0
    ent_m = float(-np.sum(p_meas[nz_m] * np.log2(p_meas[nz_m])))
    return {
        "fb": fb,
        "fh": fh,
        "kl_bits": kl_bits,
        "tvd": tvd,
        "hop": hop,
        "xeb": xeb,
        "shannon_entropy_bits": ent_m,
        "ideal_shannon_entropy_bits": ideal_ent,
    }


def bitstrings_to_prob_vector(bitstrings: List[str], dim: int) -> np.ndarray:
    counts_vec = np.zeros(dim, dtype=np.float64)
    if not bitstrings:
        return counts_vec
    idxs = np.fromiter((int(bs, 2) for bs in bitstrings), dtype=np.int64, count=len(bitstrings))
    np.add.at(counts_vec, idxs, 1.0)
    return counts_vec / float(len(bitstrings))


def main() -> None:
    t0 = time.perf_counter()
    workloads = json.loads((REPO_ROOT / "data" / "LOGICAL_BENCHMARK_WORKLOADS.json").read_text(encoding="utf-8"))
    ledger = json.loads((REPO_ROOT / "data" / "SANITIZED_CAMPAIGN_STAGE_LEDGERS.json").read_text(encoding="utf-8"))
    csv_rows = list(
        csv.DictReader((REPO_ROOT / "data" / "ALL_153_IBM_CONVEYOR_CAMPAIGN_JOBS_LEDGER.csv").open(encoding="utf-8"))
    )
    manifest = json.loads((REPO_ROOT / "REPO_SHA256_MANIFEST.json").read_text(encoding="utf-8"))

    assert len(workloads) == 11, f"Expected 11 logical benchmark workloads, got {len(workloads)}"
    assert len(ledger["records"]) == 153, f"Expected 153 records, got {len(ledger['records'])}"
    assert len(csv_rows) == 153, f"Expected 153 CSV rows, got {len(csv_rows)}"

    # 1. Recompute all 11 noiseless ideal statevector distributions from OpenQASM 2.0 text
    ideal_cache: Dict[str, Tuple[np.ndarray, int, float, float]] = {}
    for w_key, w_obj in workloads.items():
        qasm_txt = str(w_obj["logical_qasm"])
        q_sha = hashlib.sha256(qasm_txt.encode("utf-8")).hexdigest()
        assert q_sha == w_obj["qasm_sha256"], f"Logical QASM SHA-256 mismatch on {w_key}"
        n_q = int(w_obj["qubits"])
        p_id = simulate_openqasm2_ideal_probs_numpy(qasm_txt)
        assert len(p_id) == (1 << n_q)
        assert abs(float(np.sum(p_id)) - 1.0) < 1e-11
        nz_id = p_id > 1e-15
        id_ent = float(-np.sum(p_id[nz_id] * np.log2(p_id[nz_id])))
        id_med = float(np.median(p_id))
        ideal_cache[w_key] = (p_id, n_q, id_med, id_ent)

    # 2. Replay all 153 raw shot archives and independently recompute every observable
    seen_jids = set()
    tot_shots = 0
    tot_pubs = 0
    tot_ru = 0.0
    by_b = {"ibm_fez": 0, "ibm_marrakesh": 0, "ibm_kingston": 0}
    csv_by_jid = {r["hardware_job_id"]: r for r in csv_rows}
    observables_recomputed_jobs = 0

    for rec in ledger["records"]:
        jid = rec["job_id"]
        assert jid not in seen_jids, f"Duplicate job_id: {jid}"
        seen_jids.add(jid)
        by_b[rec["backend"]] += 1
        gz_path = REPO_ROOT / rec["stream_archive_relpath"]
        raw_bytes = gzip.open(gz_path, "rb").read()
        calc_sha = hashlib.sha256(raw_bytes).hexdigest()
        assert calc_sha == rec["stream_archive_sha256"], f"SHA mismatch on {jid}"
        bundle = json.loads(raw_bytes.decode("utf-8"))
        low_txt = raw_bytes.decode("utf-8").lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in low_txt, f"Forbidden token '{bad}' found inside stream {jid}"

        job_shots = 0
        all_job_bitstrings: List[str] = []
        for bs_list, p_cnt in zip(bundle["pub_bitstrings"], bundle["pub_counts"]):
            tot_pubs += 1
            job_shots += len(bs_list)
            assert sum(p_cnt.values()) == len(bs_list), f"Shot count mismatch in {jid}"
            # Verify supplied histogram matches exact shot-by-shot reconstruction
            rebuilt_hist: Dict[str, int] = {}
            for bs in bs_list:
                rebuilt_hist[bs] = rebuilt_hist.get(bs, 0) + 1
            assert rebuilt_hist == p_cnt, f"Histogram mismatch vs raw bitstrings in {jid}"
            all_job_bitstrings.extend(bs_list)

        assert job_shots == rec["shots"], f"Record shot mismatch in {jid}"
        tot_shots += job_shots
        tot_ru += float(rec["settled_resource_units"])

        csv_r = csv_by_jid[jid]
        assert int(csv_r["physical_shots"]) == job_shots
        assert abs(float(csv_r["settled_resource_units"]) - float(rec["settled_resource_units"])) < 1e-6

        w_key = rec.get("workload_key")
        if w_key is not None:
            p_id, n_q, id_med, id_ent = ideal_cache[w_key]
            dim = 1 << n_q
            if rec["stage"] == "stage1_120k_bombardment_and_cooldown":
                # 12 PUBs x 10,000 shots: PUBs 0..9 = 100k Island 1, PUB 10 = Island 2, PUB 11 = Cooled Island 1
                pubs_bs = bundle["pub_bitstrings"]
                assert len(pubs_bs) == 12
                b1_p = bitstrings_to_prob_vector(pubs_bs[0], dim)
                b10_p = bitstrings_to_prob_vector(pubs_bs[9], dim)
                b11_p = bitstrings_to_prob_vector(pubs_bs[10], dim)
                b12_p = bitstrings_to_prob_vector(pubs_bs[11], dim)
                b1_fb = float(np.sum(np.sqrt(p_id * b1_p)))
                b10_fb = float(np.sum(np.sqrt(p_id * b10_p)))
                b11_fb = float(np.sum(np.sqrt(p_id * b11_p)))
                b12_fb = float(np.sum(np.sqrt(p_id * b12_p)))
                assert abs(b1_fb - float(rec["b1_first_10k_fb"])) < 1e-4, f"Stage1 B1 F_B mismatch on {jid}"
                assert abs(b10_fb - float(rec["b10_last_10k_fb"])) < 1e-4, f"Stage1 B10 F_B mismatch on {jid}"
                assert abs(b11_fb - float(rec["b11_disjoint_island2_fb"])) < 1e-4, f"Stage1 B11 F_B mismatch on {jid}"
                assert abs(b12_fb - float(rec["b12_cooled_return_fb"])) < 1e-4, f"Stage1 B12 F_B mismatch on {jid}"
                assert abs((b12_fb - b10_fb) - float(rec["rest_recovery_delta_fb"])) < 1e-4

                bs_100k = [bs for sub in pubs_bs[:10] for bs in sub]
                p_100k = bitstrings_to_prob_vector(bs_100k, dim)
                obs_100k = compute_observables_from_probs(p_id, p_100k, len(bs_100k), n_q, id_med, id_ent)
                agg_rec = rec["i1_100k_aggregate"]
                for k_o in ("fb", "fh", "kl_bits", "tvd", "hop", "shannon_entropy_bits", "ideal_shannon_entropy_bits"):
                    assert abs(obs_100k[k_o] - float(agg_rec[k_o])) < 1e-3, f"Stage1 {k_o} mismatch on {jid}"
                assert abs(obs_100k["xeb"] - float(agg_rec["xeb"])) < 5e-2, f"Stage1 xeb mismatch on {jid}"
                observables_recomputed_jobs += 1
            else:
                p_m = bitstrings_to_prob_vector(all_job_bitstrings, dim)
                obs = compute_observables_from_probs(p_id, p_m, job_shots, n_q, id_med, id_ent)
                for k_o in ("fb", "fh", "kl_bits", "tvd", "hop", "shannon_entropy_bits", "ideal_shannon_entropy_bits"):
                    assert abs(obs[k_o] - float(rec[k_o])) < 1e-3, (
                        f"{k_o} mismatch on {jid}: calc={obs[k_o]} vs ledger={rec[k_o]}"
                    )
                xeb_tol = max(5e-2, abs(float(rec["xeb"])) * 1e-4)
                assert abs(obs["xeb"] - float(rec["xeb"])) <= xeb_tol, (
                    f"xeb mismatch on {jid}: calc={obs['xeb']} vs ledger={rec['xeb']}"
                )
                assert abs(obs["fb"] - float(csv_r["bhattacharyya_fb"])) < 1e-3
                assert abs(obs["kl_bits"] - float(csv_r["kl_divergence_bits"])) < 1e-3
                observables_recomputed_jobs += 1

    assert observables_recomputed_jobs == 150, f"Expected 150 benchmark jobs recomputed, got {observables_recomputed_jobs}"
    assert by_b == {"ibm_fez": 51, "ibm_marrakesh": 51, "ibm_kingston": 51}, f"Backend split mismatch: {by_b}"
    assert tot_pubs == 300, f"Expected 300 PUBs, got {tot_pubs}"
    assert tot_shots == 3779712, f"Expected 3,779,712 shots, got {tot_shots}"
    assert abs(tot_ru - 21.470895) < 1e-5, f"Expected 21.470895 RU, got {tot_ru}"

    # 3. Audit exact comparator-split cell wins, cohort means/medians, and multi-island decomposition
    cells_by_stage: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rec in ledger["records"]:
        cid = rec.get("cell_id") or (
            f"S4_{rec['backend']}_W{rec['wave_index']}" if rec.get("wave_index") is not None else None
        )
        if cid:
            cells_by_stage.setdefault(rec["stage"], {}).setdefault(cid, {})[rec["compiler_arm"]] = rec

    three_way_stages = (
        ("stage2_counterbalanced_4arm_conveyor", "prometheus_multi_island_conveyor", "prometheus_single_island_control"),
        ("stage3a_closed_ring_vs_branched_tree", "prometheus_closed_ring_subgraph", "calibrated_branched_tree_subgraph"),
        ("stage3b_deep_circuit_survival_sweep", "prometheus_deep_multi_island_conveyor", "prometheus_single_island_detour"),
        ("stage5_22q_coupled_ring_conveyor", "prometheus_22q_multi_island_conveyor", "prometheus_22q_single_island"),
    )
    three_way_total = 0
    three_way_prom_wins = 0
    conveyor_vs_single_total = 0
    conveyor_vs_single_wins = 0
    multi_island_exec_total = 0
    multi_island_exec_wins = 0
    retained_1island_total = 0
    retained_1island_wins = 0

    for st_name, lead_arm, ctrl_arm in three_way_stages:
        st_cells = cells_by_stage[st_name]
        for cid, arm_map in sorted(st_cells.items()):
            sab = next(v for k, v in arm_map.items() if "sabre" in k)
            tkt = next(v for k, v in arm_map.items() if "tket" in k)
            prm_lead = arm_map[lead_arm]
            prm_ctrl = arm_map[ctrl_arm]
            best_stock_fb = max(float(sab["fb"]), float(tkt["fb"]))
            best_prom_fb = max(float(prm_lead["fb"]), float(prm_ctrl["fb"]))
            three_way_total += 1
            if best_prom_fb > best_stock_fb:
                three_way_prom_wins += 1
            if st_name != "stage3a_closed_ring_vs_branched_tree":
                conveyor_vs_single_total += 1
                conv_won = float(prm_lead["fb"]) > float(prm_ctrl["fb"])
                if conv_won:
                    conveyor_vs_single_wins += 1
                if int(prm_lead["distinct_islands_visited"]) >= 2:
                    multi_island_exec_total += 1
                    multi_island_exec_wins += int(conv_won)
                else:
                    retained_1island_total += 1
                    retained_1island_wins += int(conv_won)

    assert three_way_total == 27 and three_way_prom_wins == 27, (
        f"Expected 27/27 three-way wins vs both SABRE O3 & TKET, got {three_way_prom_wins}/{three_way_total}"
    )
    assert conveyor_vs_single_total == 21 and conveyor_vs_single_wins == 16, (
        f"Expected 16/21 Conveyor policy wins vs Single-Island Control, got {conveyor_vs_single_wins}/{conveyor_vs_single_total}"
    )
    assert multi_island_exec_total == 16 and multi_island_exec_wins == 11, (
        f"Expected 11/16 multi-island (>=2 islands) wins, got {multi_island_exec_wins}/{multi_island_exec_total}"
    )
    assert retained_1island_total == 5 and retained_1island_wins == 5, (
        f"Expected 5/5 retained 1-island wins, got {retained_1island_wins}/{retained_1island_total}"
    )

    # Stage 4 two-way multi-wave comparison vs Qiskit SABRE O3
    s4_cells = cells_by_stage["stage4_6wave_closed_loop_island_hopping"]
    s4_wins = sum(
        1
        for arm_map in s4_cells.values()
        if float(arm_map["prometheus_closed_loop_island_hopping"]["fb"])
        > float(arm_map["qiskit_sabre_o3_static_6wave"]["fb"])
    )
    assert len(s4_cells) == 18 and s4_wins == 17, f"Expected 17/18 Stage 4 wins vs SABRE O3, got {s4_wins}/{len(s4_cells)}"

    # Verify headline cohort means & Stage 3A gate-count comparators
    def _arm_mean_fb(st: str, arm: str) -> float:
        vals = [float(m[arm]["fb"]) for m in cells_by_stage[st].values()]
        return float(np.mean(vals))

    assert abs(_arm_mean_fb("stage2_counterbalanced_4arm_conveyor", "prometheus_multi_island_conveyor") - 0.8816) < 1e-4
    assert abs(_arm_mean_fb("stage2_counterbalanced_4arm_conveyor", "prometheus_single_island_control") - 0.8760) < 1e-4
    assert abs(_arm_mean_fb("stage2_counterbalanced_4arm_conveyor", "qiskit_sabre_o3_static") - 0.7112) < 1e-4
    assert abs(_arm_mean_fb("stage2_counterbalanced_4arm_conveyor", "quantinuum_tket_static") - 0.7000) < 1e-4

    s3a_ring_2q = float(np.mean([float(m["prometheus_closed_ring_subgraph"]["compiled_2q_gates"]) for m in cells_by_stage["stage3a_closed_ring_vs_branched_tree"].values()]))
    s3a_tree_2q = float(np.mean([float(m["calibrated_branched_tree_subgraph"]["compiled_2q_gates"]) for m in cells_by_stage["stage3a_closed_ring_vs_branched_tree"].values()]))
    s3a_sab_2q = float(np.mean([float(m["qiskit_sabre_o3_stock"]["compiled_2q_gates"]) for m in cells_by_stage["stage3a_closed_ring_vs_branched_tree"].values()]))
    assert abs(s3a_ring_2q - 48.0) < 1e-6 and abs(s3a_sab_2q - 48.0) < 1e-6 and abs(s3a_tree_2q - 99.5) < 1e-6

    assert abs(_arm_mean_fb("stage3b_deep_circuit_survival_sweep", "prometheus_deep_multi_island_conveyor") - 0.6899) < 1e-4
    assert abs(_arm_mean_fb("stage3b_deep_circuit_survival_sweep", "prometheus_single_island_detour") - 0.6140) < 1e-4
    assert abs(_arm_mean_fb("stage3b_deep_circuit_survival_sweep", "quantinuum_tket_stock") - 0.3953) < 1e-4

    assert abs(_arm_mean_fb("stage5_22q_coupled_ring_conveyor", "prometheus_22q_multi_island_conveyor") - 0.5333) < 1e-4
    assert abs(_arm_mean_fb("stage5_22q_coupled_ring_conveyor", "prometheus_22q_single_island") - 0.4180) < 1e-4
    assert abs(_arm_mean_fb("stage5_22q_coupled_ring_conveyor", "quantinuum_tket_stock") - 0.0816) < 1e-4

    # 4. Verify text files for forbidden tokens, typography, and manifest SHA-256 digests
    self_rel = "scripts/verify_ibm_multi_island_conveyor_campaign.py"
    for rel_p, exp_sha in manifest["files"].items():
        fp = REPO_ROOT / rel_p
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == exp_sha, f"File SHA-256 mismatch on {rel_p}"
        if fp.suffix in (".md", ".json", ".csv", ".py", ".txt"):
            txt = fp.read_text(encoding="utf-8")
            assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en-dash found in {rel_p}"
            if rel_p != self_rel:
                low = txt.lower()
                for bad in FORBIDDEN_SUBSTRINGS:
                    assert bad not in low, f"Forbidden token '{bad}' found in {rel_p}"

    elapsed = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "verified": True,
                "jobs_verified": len(seen_jids),
                "benchmark_jobs_observables_recomputed_from_statevector": observables_recomputed_jobs,
                "logical_workloads_statevectors_simulated_8q_to_22q": len(ideal_cache),
                "backends": by_b,
                "pubs_verified": tot_pubs,
                "physical_shots_verified": tot_shots,
                "settled_resource_units_verified": round(tot_ru, 6),
                "comparator_split_wins": {
                    "three_way_vs_sabre_and_tket": f"{three_way_prom_wins}/{three_way_total}",
                    "two_way_adaptive_waves_vs_sabre": f"{s4_wins}/{len(s4_cells)}",
                    "combined_comparative_cells": f"{three_way_prom_wins + s4_wins}/{three_way_total + len(s4_cells)}",
                },
                "conveyor_policy_vs_single_island_control": {
                    "overall_policy_wins": f"{conveyor_vs_single_wins}/{conveyor_vs_single_total}",
                    "multi_island_executed_subset_ge_2_islands": f"{multi_island_exec_wins}/{multi_island_exec_total}",
                    "quality_gated_1_island_retained_subset": f"{retained_1island_wins}/{retained_1island_total}",
                },
                "stage3a_ring_2q_gates_vs_comparators": {
                    "prometheus_closed_ring_mean_2q": s3a_ring_2q,
                    "calibrated_branched_tree_mean_2q": s3a_tree_2q,
                    "stock_sabre_and_tket_mean_2q": s3a_sab_2q,
                    "reduction_vs_branched_tree_pct": round(100.0 * (s3a_ring_2q - s3a_tree_2q) / s3a_tree_2q, 1),
                },
                "manifest_files_verified": len(manifest["files"]),
                "ip_boundary_clean": True,
                "elapsed_seconds": round(elapsed, 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
