# 22-fold leave-one-cell-out evaluation: Table 1 benchmark and partial-charging tests (Fig. S7).
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import models as M  # noqa: E402

BENCHMARK_METHODS = (
    "In-cycle self-referencing",
    "Without early-CC referencing",
    "High-voltage ICA",
    "Autoencoder",
    "Supervised CNN",
)
START_CUTS = (0, 4, 8, 12, 16, 20, 24)      # 3.64 .. 3.88 V
CV_CUT_NODES = (9, 10, 11, 12, 13, 14)     # 1.05 .. 0.25 C


def _round_str(val: float, digits: str = "0.1", signed: bool = False) -> str:
    d = float(Decimal(f"{float(val):.9f}").quantize(Decimal(digits), rounding=ROUND_HALF_UP))
    if abs(d) < 1e-12:
        d = 0.0
    fmt = "+.1f" if (signed and digits == "0.1") else (".1f" if digits == "0.1" else ".2f")
    return format(d, fmt)


def _delta_q_dis_mah(ledger: dict, onset_cycle: int, alarm_cycle: int) -> float:
    if alarm_cycle <= onset_cycle:
        return 0.0
    cyc, qd, valid = ledger["cycle"], ledger["q_dis"], ledger["valid_ce"]
    i_on = np.nonzero(cyc == onset_cycle)[0]
    i_al = np.nonzero(cyc == alarm_cycle)[0]
    if i_on.size != 1 or i_al.size != 1:
        return float("nan")
    idx_on, idx_al = int(i_on[0]), int(i_al[0])
    if not (valid[idx_on] and valid[idx_al]):
        return float("nan")
    return float((qd[idx_on] - qd[idx_al]) * 1000.0)


def evaluate_loco_alarms(
    raw_scores: np.ndarray,
    cell_ids: np.ndarray,
    rates: np.ndarray,
    cycles: np.ndarray,
    onsets: np.ndarray,
    unique_cells: list[str],
    ledgers: dict[str, dict],
    quantile_q: float = 0.990,
) -> tuple[pd.DataFrame, dict]:
    """Calibrate the 99th-percentile plating-free threshold strictly on the 21 training cells
    and evaluate per-cell first-alarm timing and post-onset capacity loss.
    """
    unplated = cycles < onsets
    records = []
    for cid in unique_cells:
        te = cell_ids == cid
        pool = raw_scores[(~te) & unplated]
        med = float(np.median(pool))
        thr = float(np.quantile(pool, quantile_q, method="linear"))
        u_test = (raw_scores[te] - med) / max(thr - med, 1e-9)

        cyc_te = cycles[te]
        onset_c = int(onsets[te][0])
        rate_c = str(rates[te][0])
        unplated_te = cyc_te < onset_c

        flag = u_test > 1.0
        first_alarm = int(cyc_te[int(np.argmax(flag))]) if flag.any() else None
        missed = first_alarm is None
        pre_onset = (not missed) and (first_alarm < onset_c)
        post_onset = (not missed) and (first_alarm >= onset_c)
        eff_cycle = int(cyc_te[-1]) if missed else int(first_alarm)
        delay = float(eff_cycle - onset_c)
        dq_mah = _delta_q_dis_mah(ledgers[cid], onset_c, eff_cycle)
        timely_50 = bool(post_onset and np.isfinite(dq_mah) and dq_mah <= 50.0)

        records.append({
            "cell_id": cid,
            "rate": rate_c,
            "c_onset": onset_c,
            "c_alarm": first_alarm,
            "missed": missed,
            "pre_onset_alarm": pre_onset,
            "post_onset_detected": post_onset,
            "signed_delay": delay,
            "abs_error": abs(delay),
            "delta_q_dis_mAh": dq_mah,
            "timely_le_50mAh": timely_50,
            "n_flag_pre_onset": int(np.count_nonzero(flag & unplated_te)),
            "n_pre_onset": int(unplated_te.sum()),
        })

    df_cells = pd.DataFrame(records)
    post_df = df_cells[df_cells["post_onset_detected"]]
    delays_post = post_df["signed_delay"].to_numpy(float)
    dq_post = post_df["delta_q_dis_mAh"].dropna().to_numpy(float)
    abs_all = df_cells["abs_error"].to_numpy(float)

    summary = {
        "mae_all": float(abs_all.mean()),
        "mae_se": float(abs_all.std(ddof=1) / np.sqrt(len(abs_all))),
        "mae_3c": float(df_cells.loc[df_cells["rate"] == "3C", "abs_error"].mean()),
        "mae_2c": float(df_cells.loc[df_cells["rate"] == "2C", "abs_error"].mean()),
        "post_delay_q25": float(np.percentile(delays_post, 25.0)),
        "post_delay_med": float(np.percentile(delays_post, 50.0)),
        "post_delay_q75": float(np.percentile(delays_post, 75.0)),
        "n_post": int(df_cells["post_onset_detected"].sum()),
        "n_pre": int(df_cells["pre_onset_alarm"].sum()),
        "n_missed": int(df_cells["missed"].sum()),
        "pre_onset_fpr_pct": 100.0 * float(df_cells["n_flag_pre_onset"].sum()) / float(df_cells["n_pre_onset"].sum()),
        "post_dq_q25": float(np.percentile(dq_post, 25.0)),
        "post_dq_med": float(np.percentile(dq_post, 50.0)),
        "post_dq_q75": float(np.percentile(dq_post, 75.0)),
        "timely_le_50mAh": int(df_cells["timely_le_50mAh"].sum()),
    }
    return df_cells, summary


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=here / "data" / "ncm523_22cells.npz")
    parser.add_argument("--ckpt-dir", type=Path, default=here / "checkpoints")
    parser.add_argument("--train", action="store_true", help="retrain the neural benchmarks from scratch")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Missing dataset file: {args.data}")

    with np.load(args.data, allow_pickle=False) as d:
        cell_ids = d["cell_id"].astype(str)
        rates = d["rate"].astype(str)
        cycles = d["cycle"].astype(int)
        onsets = d["c_onset"].astype(int)
        c_rate = d["c_rate"].astype(np.float64)
        x_early = d["X_early_cc"].astype(np.float64)
        x_high_v = d["X_high_v"].astype(np.float64)
        dqdv_hv = d["dqdv_hv"].astype(np.float64)
        dqdv_hv_ref = d["dqdv_hv_ref"].astype(np.float64)
        t_cv_s = d["t_cv_s"].astype(np.float64)
        c_eff_grid = d["c_eff_grid"].astype(np.float64)

        led_cell = d["ledger_cell_id"].astype(str)
        led_cyc = d["ledger_cycle"].astype(int)
        led_qd = d["ledger_q_dis_Ah"].astype(np.float64)
        led_val = d["ledger_valid_ce"].astype(bool)

    unique_cells = list(dict.fromkeys(cell_ids.tolist()))
    y_plated = (cycles >= onsets).astype(int)
    unplated = y_plated == 0
    x_full70 = np.hstack([x_early, x_high_v])

    ledgers = {}
    for cid in unique_cells:
        m_led = led_cell == cid
        ledgers[cid] = {
            "cycle": led_cyc[m_led],
            "q_dis": led_qd[m_led],
            "valid_ce": led_val[m_led],
        }

    device = torch.device("cuda" if (args.train and torch.cuda.is_available()) else "cpu")
    ae_ckpts, cnn_ckpts = None, None
    if not args.train:
        ae_path = args.ckpt_dir / "autoencoder.pt"
        cnn_path = args.ckpt_dir / "supervised_cnn.pt"
        if not (ae_path.is_file() and cnn_path.is_file()):
            raise FileNotFoundError(f"Missing fold checkpoints under {args.ckpt_dir}; pass --train to fit from scratch.")
        ae_ckpts = torch.load(ae_path, map_location="cpu", weights_only=False)
        cnn_ckpts = torch.load(cnn_path, map_location="cpu", weights_only=False)

    n_rows = len(cycles)
    oof_scores = {m: np.empty(n_rows, dtype=np.float64) for m in BENCHMARK_METHODS}
    oof_scores["High-voltage ICA"] = M.high_voltage_ica_shift(dqdv_hv, dqdv_hv_ref)

    start_sweep_scores = {sc: np.empty(n_rows, dtype=np.float64) for sc in START_CUTS}
    cv_sweep_scores = {cn: np.empty(n_rows, dtype=np.float64) for cn in CV_CUT_NODES}

    for fold_i, cid in enumerate(unique_cells, start=1):
        te = cell_ids == cid
        tr = ~te
        tr_unplated = tr & unplated

        model = M.InCycleSelfReferencing().fit(x_early[tr_unplated], x_high_v[tr_unplated])
        s_tw_te = model.score(x_early[te], x_high_v[te])
        oof_scores["In-cycle self-referencing"][te] = s_tw_te
        oof_scores["Without early-CC referencing"][te] = M.score_unreferenced(
            x_high_v[tr_unplated], x_high_v[te]
        )

        start_sweep_scores[0][te] = s_tw_te
        for sc in START_CUTS:
            if sc > 0:
                start_sweep_scores[sc][te] = model.score(x_early[te], x_high_v[te], start_cut=sc)

        cv_sweep_scores[14][te] = s_tw_te
        for cn in CV_CUT_NODES:
            if cn < 14:
                cv_sweep_scores[cn][te] = model.score(x_early[te], x_high_v[te], cv_cut_node=cn)

        if args.train:
            ck_ae = M.train_autoencoder_fold(x_full70[tr_unplated], c_rate[tr_unplated], device=device)
            ck_cnn = M.train_supervised_cnn_fold(x_full70[tr], c_rate[tr], y_plated[tr], device=device)
            print(f"  Trained fold {fold_i:2d}/{len(unique_cells)} ({cid}) on {device}", flush=True)
        else:
            ck_ae = ae_ckpts[cid]
            ck_cnn = cnn_ckpts[cid]

        oof_scores["Autoencoder"][te] = M.predict_autoencoder_fold(ck_ae, x_full70[te], c_rate[te], device=device)
        oof_scores["Supervised CNN"][te] = M.predict_supervised_cnn_fold(ck_cnn, x_full70[te], c_rate[te], device=device)

    print("\n=== Single-charge online lithium plating detection (22 cells, 5,437 cycles, LOCO-CV, q = 0.990) ===")
    bench_rows = []
    for method in BENCHMARK_METHODS:
        _, s = evaluate_loco_alarms(
            oof_scores[method], cell_ids, rates, cycles, onsets, unique_cells, ledgers
        )
        bench_rows.append({
            "Method": method,
            "Onset MAE All (3C / 2C)": f"{_round_str(s['mae_all'])} ({_round_str(s['mae_3c'])} / {_round_str(s['mae_2c'])})",
            "Post-onset delay [IQR]": (
                f"{_round_str(s['post_delay_med'], signed=True)} "
                f"[{_round_str(s['post_delay_q25'], signed=True)}, {_round_str(s['post_delay_q75'], signed=True)}]"
            ),
            "Post / Pre / Missed": f"{s['n_post']} / {s['n_pre']} / {s['n_missed']}",
            "Pre-onset FPR (%)": _round_str(s["pre_onset_fpr_pct"], digits="0.01"),
            "Post-onset dQ_dis [IQR] (mAh)": (
                f"{_round_str(s['post_dq_med'])} "
                f"[{_round_str(s['post_dq_q25'])}, {_round_str(s['post_dq_q75'])}]"
            ),
            "Timely <=50 mAh": f"{s['timely_le_50mAh']}/{len(unique_cells)}",
        })
    df_bench = pd.DataFrame(bench_rows)
    print(df_bench.to_string(index=False))

    print("\n=== Partial-charging CC start-voltage sweep (without model refitting) ===")
    start_rows = []
    for sc in START_CUTS:
        v_start = round(3.64 + 0.01 * sc, 2)
        _, s = evaluate_loco_alarms(
            start_sweep_scores[sc], cell_ids, rates, cycles, onsets, unique_cells, ledgers
        )
        start_rows.append({
            "V_start (V)": f"{v_start:.2f}",
            "Onset MAE All": f"{s['mae_all']:.2f}",
            "MAE SE": f"{s['mae_se']:.2f}",
            "MAE 3C": f"{s['mae_3c']:.2f}",
            "MAE 2C": f"{s['mae_2c']:.2f}",
            "Post-onset dQ_dis med [IQR] (mAh)": f"{s['post_dq_med']:.1f} [{s['post_dq_q25']:.2f}, {s['post_dq_q75']:.2f}]",
            "Missed": s["n_missed"],
        })
    df_start = pd.DataFrame(start_rows)
    print(df_start.to_string(index=False))

    print("\n=== Early CV cutoff-current sweep (without model refitting) ===")
    cv_rows = []
    for cn in CV_CUT_NODES:
        c_cut = float(c_eff_grid[cn])
        _, s = evaluate_loco_alarms(
            cv_sweep_scores[cn], cell_ids, rates, cycles, onsets, unique_cells, ledgers
        )
        med_cv_min = float(np.nanmedian(t_cv_s[:, cn]) / 60.0)
        cv_rows.append({
            "CV cutoff (C)": f"{c_cut:.3f}",
            "Median CV time (min)": f"{med_cv_min:.2f}",
            "Onset MAE All": f"{s['mae_all']:.2f}",
            "MAE SE": f"{s['mae_se']:.2f}",
            "MAE 3C": f"{s['mae_3c']:.2f}",
            "MAE 2C": f"{s['mae_2c']:.2f}",
            "Missed": s["n_missed"],
        })
    df_cv = pd.DataFrame(cv_rows)
    print(df_cv.to_string(index=False))


if __name__ == "__main__":
    main()
