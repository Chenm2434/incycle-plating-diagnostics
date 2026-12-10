# Extract CC-CV features and plating onset cycles.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import median_filter, uniform_filter1d

Q_NOM_AH = 2.0
Q_NOM_MAH = 2000.0
V_GRID = np.round(np.arange(3.50, 4.19 + 1e-9, 0.01), 2)
T_CV_GRID_S = np.arange(2701, dtype=np.float64)
C_EFF_GRID = np.array([
    1.95, 1.90, 1.84, 1.775, 1.70, 1.60, 1.475, 1.35,
    1.20, 1.05, 0.90, 0.70, 0.525, 0.375, 0.25,
], dtype=np.float64)
LN_RATIO = np.log(C_EFF_GRID[:-1] / C_EFF_GRID[1:])

COHORT_SPECS = (
    ("3C", "Batch-2", 6.0, [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]),
    ("2C", "Batch-1", 4.0, [1, 2, 3, 4, 5, 6, 7, 8]),
)


def _median_sma(x: np.ndarray, window: int = 15) -> np.ndarray:
    med = median_filter(np.asarray(x, dtype=np.float64), size=window, mode="nearest")
    return uniform_filter1d(med, size=window, mode="nearest")


def _consistent_window_first(flag: np.ndarray, window: int, min_count: int, start_idx: int) -> int | None:
    n = len(flag)
    if n < window or start_idx >= n:
        return None
    for i in range(max(start_idx, 0), n - window + 1):
        if int(flag[i:i + window].sum()) >= min_count:
            return i
    return None


def _detect_ce_onset(ce_valid: np.ndarray, qdis_valid: np.ndarray, cyc_valid: np.ndarray) -> int:
    """Offline coulometric plating onset from sustained decline of smoothed CE."""
    ce_sm = _median_sma(ce_valid, window=15)
    peak_idx = int(np.argmax(np.where(np.isfinite(qdis_valid), qdis_valid, -np.inf)))
    rem = len(ce_sm) - peak_idx
    n_bl = max(min(int(0.30 * rem), 30, rem), 0)

    win = ce_sm[peak_idx:peak_idx + n_bl]
    win_ok = win[(win >= 0.95) & (win <= 1.05) & np.isfinite(win)]
    q1, q3 = np.percentile(win_ok, [25, 75])
    iqr = q3 - q1
    inliers = win_ok[(win_ok >= q1 - 1.5 * iqr) & (win_ok <= q3 + 1.5 * iqr)]
    baseline_ce = float(np.mean(inliers)) if len(inliers) >= 3 else float(np.mean(win_ok))

    detect_start = min(max(peak_idx + n_bl, 0), len(ce_sm))
    plat_thr = max(baseline_ce - 0.0005, 0.999)
    confirm_thr = plat_thr - 0.0001
    below = (ce_sm < confirm_thr).astype(int)

    t = detect_start
    n = len(ce_sm)
    while True:
        cand = _consistent_window_first(below, window=5, min_count=3, start_idx=t)
        if cand is None or cand >= n:
            raise RuntimeError("Failed to identify sustained CE onset.")

        rec_idx = None
        run = 0
        for j in range(cand + 1, n):
            if ce_sm[j] > plat_thr:
                run += 1
                if run >= 15:
                    rec_idx = j - 15 + 1
                    break
            else:
                run = 0

        j_end = cand
        dip_min = float(ce_sm[cand])
        while j_end < n and ce_sm[j_end] <= plat_thr:
            dip_min = min(dip_min, float(ce_sm[j_end]))
            j_end += 1
        dip_min = min(dip_min, float(np.min(ce_sm[cand:min(cand + 10, n)])))

        if rec_idx is None or dip_min <= 0.999:
            return int(cyc_valid[cand])
        t = max(rec_idx + 15, t + 1)


def _post_activation_ref_cycle(records: np.ndarray) -> int:
    # c_ref: peak of the 9-cycle moving average of the integrated discharge capacity over c >= 10.
    # In onboard use without discharge tracking, a fixed post-activation charging cycle can serve as c_ref.
    n_rec = len(records)
    qd_int = np.full(n_rec, np.nan, dtype=np.float64)
    for k, rec in enumerate(records):
        t = np.asarray(rec.relative_time_min, dtype=np.float64).reshape(-1)
        i_a = np.asarray(rec.current_A, dtype=np.float64).reshape(-1)
        c_mask = i_a > 0.01
        d_mask = i_a < -0.01
        if c_mask.sum() >= 20 and d_mask.sum() >= 20:
            dt_h = np.gradient(t) / 60.0
            qd_int[k] = float(np.sum(-i_a[d_mask] * dt_h[d_mask]))
    ok = np.isfinite(qd_int)
    cycles = np.arange(1, n_rec + 1, dtype=int)[ok]
    qd_sm = np.convolve(qd_int[ok], np.ones(9) / 9.0, mode="same")
    late = cycles >= 10
    return int(cycles[late][int(np.argmax(qd_sm[late]))])


def _cv_indices(v_v: np.ndarray, i_a: np.ndarray) -> np.ndarray | None:
    chg = i_a > 0.01
    if int(chg.sum()) < 20:
        return None
    vmax = float(v_v[chg].max())
    idx = np.where(chg & (v_v >= vmax - 0.005))[0]
    if len(idx) < 10:
        return None
    splits = np.where(np.diff(idx) > 5)[0]
    if len(splits):
        idx = idx[splits[-1] + 1:]
    return idx if len(idx) >= 10 else None


def _sanitize_time(t_s: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.any(np.diff(t_s) <= 0):
        order = np.argsort(t_s, kind="mergesort")
        ts = t_s[order]
        ys = y[order]
        keep = np.concatenate([[True], np.diff(ts) > 0])
        return ts[keep], ys[keep]
    return t_s, y


def _q_at_voltage_nodes(q_ah: np.ndarray, v_cc: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ve = np.maximum.accumulate(v_cc)
    out = np.full(grid.size, np.nan, dtype=np.float64)
    for j, g in enumerate(grid):
        if ve[0] >= g or ve[-1] < g:
            continue
        k = int(np.argmax(ve >= g))
        v0, v1, q0, q1 = ve[k - 1], ve[k], q_ah[k - 1], q_ah[k]
        out[j] = q0 + (q1 - q0) * (g - v0) / (v1 - v0) if v1 > v0 else q1
    return out


def _cv_crossings_and_switch_ramp(
    i_cv_1s: np.ndarray,
    i_cc: np.ndarray,
    i_levels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = i_cv_1s.shape[0]
    ti = np.full((n, len(i_levels)), np.nan, dtype=np.float64)
    q_ramp = np.full(n, np.nan, dtype=np.float64)
    log_levels = np.log(i_levels)

    for r in range(n):
        fin = np.isfinite(i_cv_1s[r]) & (i_cv_1s[r] > 0)
        if int(fin.sum()) < 20 or not np.isfinite(i_cc[r]) or i_cc[r] <= 0:
            continue
        lt = int(np.flatnonzero(fin).max())
        x = i_cv_1s[r, :lt + 1]
        if not np.isfinite(x).all():
            continue

        qcum = np.zeros(lt + 1, dtype=np.float64)
        qcum[1:] = np.cumsum(0.5 * (x[1:] + x[:-1])) / 3.6
        u_env = np.minimum.accumulate(x / i_cc[r])
        k_sw = int(np.searchsorted(-u_env, -0.99, side="left"))
        if k_sw == 0:
            q_ramp[r] = 0.0
        elif k_sw <= lt:
            a, b = np.log(max(u_env[k_sw - 1], 1e-6)), np.log(max(u_env[k_sw], 1e-6))
            fr = float(np.clip((a - np.log(0.99)) / (a - b) if a > b else 1.0, 0.0, 1.0))
            q_ramp[r] = qcum[k_sw - 1] + fr * (qcum[k_sw] - qcum[k_sw - 1])

        env = np.minimum.accumulate(x)
        le = np.log(np.maximum(env, 1e-6))
        idx = np.searchsorted(-env, -i_levels, side="left")
        for j, k in enumerate(idx):
            if k > lt:
                continue
            if k == 0:
                ti[r, j] = 0.0
            else:
                a, b = le[k - 1], le[k]
                fr = float(np.clip((a - log_levels[j]) / (a - b) if a > b else 1.0, 0.0, 1.0))
                ti[r, j] = (k - 1) + fr
    return ti, q_ramp


def build_dataset(raw_root: Path, out_path: Path) -> None:
    cell_id_list, rate_list, cycle_list, cref_list, conset_list, crate_list = [], [], [], [], [], []
    xf_list, xr_list, dq_hv_list, dq_hv_ref_list, tcv_list = [], [], [], [], []
    led_cell_list, led_cyc_list, led_qd_list, led_qc_list, led_val_list = [], [], [], [], []

    j364 = int(np.flatnonzero(np.isclose(V_GRID, 3.64))[0])
    j400 = int(np.flatnonzero(np.isclose(V_GRID, 4.00))[0])
    j419 = int(np.flatnonzero(np.isclose(V_GRID, 4.19))[0])

    for rate_label, batch_dir, i_nom, raw_nums in COHORT_SPECS:
        for seq_idx, num in enumerate(raw_nums, start=1):
            reader_id = f"{rate_label}-{seq_idx:02d}"
            mat_path = raw_root / batch_dir / f"{rate_label}_battery-{num}.mat"
            if not mat_path.is_file():
                alt = raw_root / f"{rate_label}_battery-{num}.mat"
                if alt.is_file():
                    mat_path = alt
                else:
                    raise FileNotFoundError(f"Missing raw .mat file: {mat_path}")

            mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False, variable_names=["data", "summary"])
            records = np.atleast_1d(mat["data"])
            summary = mat["summary"]
            qc_s = np.asarray(summary.charge_capacity_Ah, dtype=np.float64).reshape(-1)
            qd_s = np.asarray(summary.discharge_capacity_Ah, dtype=np.float64).reshape(-1)
            n_rec = len(records)
            cycles = np.arange(1, n_rec + 1, dtype=np.int32)

            ce = np.where((qc_s > 0.05) & (qd_s > 0.0), qd_s / np.where(qc_s == 0.0, np.nan, qc_s), np.nan)
            valid_ce = np.isfinite(ce) & np.isfinite(qd_s) & np.isfinite(qc_s) & (ce >= 0.95) & (ce <= 1.05) & (qd_s > 0.0) & (qc_s > 0.0)

            c_onset = _detect_ce_onset(ce[valid_ce], qd_s[valid_ce], cycles[valid_ce])
            c_ref = _post_activation_ref_cycle(records)

            qv_mah = np.full((n_rec, V_GRID.size), np.nan, dtype=np.float64)
            q_cv0 = np.full(n_rec, np.nan, dtype=np.float64)
            i_cc = np.full(n_rec, np.nan, dtype=np.float64)
            i_cv_1s = np.full((n_rec, T_CV_GRID_S.size), np.nan, dtype=np.float64)

            for k, rec in enumerate(records):
                i_a = np.asarray(rec.current_A, dtype=np.float64).reshape(-1)
                v_v = np.asarray(rec.voltage_V, dtype=np.float64).reshape(-1)
                t_s = np.asarray(rec.relative_time_min, dtype=np.float64).reshape(-1) * 60.0

                idx_cv = _cv_indices(v_v, i_a)
                if idx_cv is None:
                    continue
                i0 = int(idx_cv[0])
                tc, ic = _sanitize_time(t_s[idx_cv] - t_s[i0], i_a[idx_cv])
                m_grid = T_CV_GRID_S <= tc[-1] + 6e-8
                i_cv_1s[k, m_grid] = np.interp(T_CV_GRID_S[m_grid], tc, ic).astype(np.float32)

                p = i0 - 1
                while p >= 0 and i_a[p] >= 0.9 * i_nom:
                    p -= 1
                idx_cc = np.arange(p + 1, i0 + 1)
                if idx_cc.size < 30:
                    continue
                tt = t_s[idx_cc]
                dt = np.diff(tt)
                ib, vb = i_a[idx_cc], v_v[idx_cc]
                if np.any(dt <= 0) or not (np.all(np.isfinite(tt)) and np.all(np.isfinite(ib)) and np.all(np.isfinite(vb))):
                    continue

                q_ah = np.r_[0.0, np.cumsum(0.5 * (ib[1:] + ib[:-1]) * dt)] / 3600.0
                qv_mah[k] = _q_at_voltage_nodes(q_ah, vb, V_GRID) * 1000.0
                q_cv0[k] = float(np.float32(q_ah[-1] * 1000.0))
                i_cc[k] = float(np.float32(np.median(ib[tt >= tt[-1] - 60.0])))

            ti, q_ramp = _cv_crossings_and_switch_ramp(i_cv_1s, i_cc, C_EFF_GRID * Q_NOM_AH)
            cc_55 = np.diff(qv_mah[:, j364:j419 + 1], axis=1) / Q_NOM_MAH
            q_419_sw = (((q_cv0 - qv_mah[:, j419]) + q_ramp) / Q_NOM_MAH)[:, None]
            cc56 = np.hstack([cc_55, q_419_sw])

            tau = np.column_stack([(ti[:, m + 1] - ti[:, m]) / LN_RATIO[m] for m in range(len(C_EFF_GRID) - 1)])
            ltau = np.log(np.maximum(tau, 0.05))
            dq_hv = np.diff(qv_mah[:, j400:j419 + 1], axis=1) / 0.01

            r0 = int(np.flatnonzero(cycles == c_ref)[0])
            ev = (cycles > c_ref) & valid_ce
            n_ev = int(ev.sum())

            cc56_shift = (cc56 - cc56[r0])[ev]
            cv14_shift = (ltau - ltau[r0])[ev]

            cell_id_list.append(np.full(n_ev, reader_id, dtype="U8"))
            rate_list.append(np.full(n_ev, rate_label, dtype="U4"))
            cycle_list.append(cycles[ev])
            cref_list.append(np.full(n_ev, c_ref, dtype=np.int32))
            conset_list.append(np.full(n_ev, c_onset, dtype=np.int32))
            crate_list.append(i_cc[ev] / Q_NOM_AH)
            xf_list.append(cc56_shift[:, :31])
            xr_list.append(np.hstack([cc56_shift[:, 31:], cv14_shift]))
            dq_hv_list.append(dq_hv[ev])
            dq_hv_ref_list.append(np.repeat(dq_hv[r0:r0 + 1], n_ev, axis=0))
            tcv_list.append(ti[ev])

            led_cell_list.append(np.full(n_rec, reader_id, dtype="U8"))
            led_cyc_list.append(cycles)
            led_qd_list.append(qd_s)
            led_qc_list.append(qc_s)
            led_val_list.append(valid_ce)
            print(f"[{reader_id}] cycles={n_rec}, eval={n_ev}, c_ref={c_ref}, c_onset={c_onset}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        cell_id=np.concatenate(cell_id_list),
        rate=np.concatenate(rate_list),
        cycle=np.concatenate(cycle_list),
        c_ref=np.concatenate(cref_list),
        c_onset=np.concatenate(conset_list),
        c_rate=np.concatenate(crate_list),
        X_early_cc=np.vstack(xf_list).astype(np.float64),
        X_high_v=np.vstack(xr_list).astype(np.float64),
        dqdv_hv=np.vstack(dq_hv_list).astype(np.float64),
        dqdv_hv_ref=np.vstack(dq_hv_ref_list).astype(np.float64),
        t_cv_s=np.vstack(tcv_list).astype(np.float64),
        c_eff_grid=C_EFF_GRID,
        ledger_cell_id=np.concatenate(led_cell_list),
        ledger_cycle=np.concatenate(led_cyc_list),
        ledger_q_dis_Ah=np.concatenate(led_qd_list),
        ledger_q_chg_Ah=np.concatenate(led_qc_list),
        ledger_valid_ce=np.concatenate(led_val_list),
    )
    print(f"Saved preprocessed dataset to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True, help="folder with Batch-1 and Batch-2")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data" / "ncm523_22cells.npz")
    args = parser.parse_args()
    build_dataset(args.raw_dir, args.out)


if __name__ == "__main__":
    main()
