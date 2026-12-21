"""Train SOAR with drug, cell or scaffold cross-validation or the NCI60 cold split."""

import argparse
import gc
import json
import math
import time
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from tqdm import tqdm
from config import DATASETS, get_architecture
from dataloader import collate_curves, load_dataset, make_loader
from ADSL import compute_loss_parts, masked_log_dose_slope_loss, masked_kl, masked_mse
from metrics import CurveMetricsAccumulator, paper_summary
from model import build_model
from scaffold_unseen import DATASETS as SCAFFOLD_DATASETS, SETTING as SCAFFOLD
from utils import (SETTINGS, append_csv_row, append_history, create_run_directory, load_config,
                   make_folds, make_cold_split, model_path, save_model_state, seed_everything,
                   training_profile, write_csv_exclusive)


# Shared AMP and full-precision recovery
# ----------------------------------------------------------------------
def _snapshot_forward_state(model, device):
    """Save the RNG and BatchNorm state a training forward can mutate."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    buffers = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            for name in ("running_mean", "running_var", "num_batches_tracked"):
                buffer = getattr(module, name)
                if buffer is not None:
                    buffers.append((buffer, buffer.detach().clone()))
    return cpu_rng, cuda_rng, buffers


def _restore_forward_state(state, device):
    cpu_rng, cuda_rng, buffers = state
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    with torch.no_grad():
        for buffer, original in buffers:
            buffer.copy_(original)


def _valid_prediction_is_finite(prediction, batch):
    return bool(torch.isfinite(prediction[batch.mask.bool()]).all())


def _training_is_finite(prediction, batch, parts):
    valid_prediction = torch.isfinite(prediction[batch.mask.bool()]).all()
    finite_losses = torch.isfinite(torch.stack(tuple(parts.values()))).all()
    return bool(valid_prediction & finite_losses)


def _recovery_record(prediction, batch, parts=None):
    losses = {}
    for name, value in (parts or {}).items():
        number = float(value.detach().item())
        losses[name] = number if math.isfinite(number) else str(number)
    return {
        "action": "retry_float32",
        "amp_losses": losses,
        "amp_valid_prediction_nonfinite_count": int(
            (~torch.isfinite(prediction.detach()[batch.mask.bool()])).sum().item()),
        "succeeded": False,
    }


def training_forward(model, batch, *, use_amp, alpha, kl_temperature, slope_weight,
                     mse_fn, kl_fn, slope_fn):
    """Return prediction/loss/parts and optional AMP recovery information.

    The caller owns backward, scaler and optimizer updates. A failed AMP forward
    restores its RNG and BatchNorm state before replaying the exact same batch.
    If the full-precision replay fails, its nonfinite values reach the caller.
    """
    device = batch.dose.device
    state = _snapshot_forward_state(model, device) if use_amp else None
    loss_options = {
        "alpha": alpha, "kl_temperature": kl_temperature, "slope_weight": slope_weight,
        "mse_fn": mse_fn, "kl_fn": kl_fn, "slope_fn": slope_fn,
    }
    with torch.autocast(device_type=device.type, enabled=use_amp):
        prediction = model(batch)
        loss, parts = compute_loss_parts(prediction, batch, **loss_options)
    if not use_amp or _training_is_finite(prediction, batch, parts):
        return prediction, loss, parts, None

    recovery = _recovery_record(prediction, batch, parts)
    _restore_forward_state(state, device)
    del prediction, loss, parts
    with torch.autocast(device_type=device.type, enabled=False):
        prediction = model(batch)
        loss, parts = compute_loss_parts(prediction, batch, **loss_options)
    recovery["succeeded"] = _training_is_finite(prediction, batch, parts)
    return prediction, loss, parts, recovery


def evaluation_forward(model, batch, *, use_amp):
    """Preserve the caller's mode and grad context while retrying bad AMP output."""
    device = batch.dose.device
    state = _snapshot_forward_state(model, device) if use_amp else None
    with torch.autocast(device_type=device.type, enabled=use_amp):
        prediction = model(batch)
    if not use_amp or _valid_prediction_is_finite(prediction, batch):
        return prediction, None

    recovery = _recovery_record(prediction, batch)
    _restore_forward_state(state, device)
    del prediction
    with torch.autocast(device_type=device.type, enabled=False):
        prediction = model(batch)
    recovery["succeeded"] = _valid_prediction_is_finite(prediction, batch)
    return prediction, recovery


# Ten-fold training
# ----------------------------------------------------------------------
FOLD_METRIC_FIELDS = (
    "fold", "MSE", "PCC", "AUC_MAE", "n_curves", "n_points", "model_path",
)


def _duration(seconds):
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _format_metric(value):
    return f"{value:.4f}" if math.isfinite(value) else "NA"


def _accumulator(cfg):
    return CurveMetricsAccumulator(
        auc_coordinate=cfg["evaluation"]["auc_coordinate"],
    )


def train_one_fold(cfg, bundle, setting, fold, train_idx, test_idx, device,
                   history_path, run_id, *, architecture=None, progress=True,
                   run_started=None):
    """Construct fresh model/optimizer/scheduler state for one held-out fold."""
    settings = cfg["training"]
    profile = training_profile(cfg, bundle.name)
    slope_weight = settings.get("slope_weight", 0.05)
    architecture = architecture or get_architecture(bundle.name)
    seed_everything(settings["seed"] + fold)
    train_loader = make_loader(
        bundle.records, train_idx, batch_size=settings["batch_size"],
        shuffle=True, num_workers=settings["num_workers"],
        drop_last=settings["drop_last"],
    )
    test_loader = make_loader(
        bundle.records, test_idx, batch_size=settings["batch_size"],
        shuffle=False, num_workers=settings["num_workers"], drop_last=False,
    )
    sample = next(iter(train_loader))
    abm_config = cfg.get("model", {}).get("drug_topology", {}).get("abm", {})
    model = build_model(architecture, sample, abm_config=abm_config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=profile["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    scheduler_cfg = settings["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=scheduler_cfg["factor"], patience=scheduler_cfg["patience"])
    use_amp = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epochs = settings["epochs"]
    run_started = run_started or time.monotonic()
    last_metrics = None
    bar = tqdm(total=epochs, desc=f"Fold {fold + 1:02d}/10", disable=not progress,
               leave=True)
    try:
        for epoch in range(epochs):
            epoch_started = time.monotonic()
            model.train()
            train_squared_error = torch.zeros((), device=device)
            train_valid_points = torch.zeros((), device=device, dtype=torch.long)
            loss_total = torch.zeros((), device=device)
            curves_seen = 0
            for batch_index, batch in enumerate(tqdm(
                    train_loader, desc=f"Train {epoch + 1:03d}/{epochs:03d}",
                    disable=not progress, leave=False, position=1,
                    dynamic_ncols=True, mininterval=1.0)):
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred, loss, loss_parts, recovery = training_forward(
                    model, batch, use_amp=use_amp, alpha=profile["alpha"],
                    kl_temperature=settings["kl_temperature"], slope_weight=slope_weight,
                    mse_fn=masked_mse, kl_fn=masked_kl, slope_fn=masked_log_dose_slope_loss)
                mse = loss_parts["MSE"]
                if not torch.isfinite(loss) or (recovery and not recovery["succeeded"]):
                    raise FloatingPointError(
                        f"Non-finite training loss: dataset={bundle.name}, "
                        f"fold={fold + 1}, epoch={epoch + 1}, batch={batch_index + 1}")
                scaler.scale(loss).backward()
                if profile["clip_norm"]:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), profile["clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                batch_curves = len(batch.drug_ids)
                loss_total += loss.detach() * batch_curves
                curves_seen += batch_curves
                valid_points = batch.mask.sum()
                train_squared_error += mse.detach() * valid_points
                train_valid_points += valid_points
            scheduler.step(float(train_squared_error / train_valid_points))
            model.eval()
            test_metrics = _accumulator(cfg)
            with torch.no_grad():
                for batch_index, batch in enumerate(tqdm(
                        test_loader, desc=f"Eval  {epoch + 1:03d}/{epochs:03d}",
                        disable=not progress, leave=False, position=1,
                        dynamic_ncols=True, mininterval=1.0)):
                    batch = batch.to(device)
                    pred, recovery = evaluation_forward(model, batch, use_amp=use_amp)
                    if recovery and not recovery["succeeded"]:
                        raise FloatingPointError(
                            f"Non-finite evaluation prediction: dataset={bundle.name}, "
                            f"fold={fold + 1}, epoch={epoch + 1}, batch={batch_index + 1}")
                    test_metrics.update(pred, batch.response, batch.dose, batch.mask)
            last_metrics = test_metrics.compute()
            epoch_time = time.monotonic() - epoch_started
            elapsed = time.monotonic() - run_started
            row = {
                "dataset": bundle.name, "setting": setting, "fold": fold + 1,
                "epoch": epoch, "loss": float(loss_total / curves_seen),
                "MSE": last_metrics["MSE"], "PCC": last_metrics["PCC"],
                "AUC_MAE": last_metrics["AUC_MAE"],
                "epoch_time_sec": epoch_time, "elapsed_time_sec": elapsed,
            }
            append_history(history_path, row)
            completed = fold * epochs + epoch + 1
            remaining = 10 * epochs - completed
            eta = elapsed / completed * remaining
            bar.set_postfix_str(
                f"MSE:{_format_metric(row['MSE'])} "
                f"PCC:{_format_metric(row['PCC'])} "
                f"AUC_MAE:{_format_metric(row['AUC_MAE'])} "
                f"loss:{_format_metric(row['loss'])} "
                f"epoch:{epoch_time:.1f}s elapsed:{_duration(elapsed)} ETA:{_duration(eta)}")
            bar.update(1)
    finally:
        bar.close()
    checkpoint = model_path(cfg["output"]["models_root"], bundle.name, setting, fold, run_id)
    save_model_state(model, checkpoint)
    last_metrics["fold"] = fold + 1
    last_metrics["model_path"] = str(checkpoint)
    del model, optimizer, scheduler, scaler, train_loader, test_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return last_metrics


def train_scaffold_fold(cfg, bundle, fold, parts, sizes, device, history_path, run_id,
                        *, architecture=None, progress=True, run_started=None):
    """Use validation during training and score the held-out scaffolds once."""
    from scaffold_unseen.split import check_metrics

    if any(len(parts[p]) != sizes[p]["curves"] for p in ("train", "valid", "test")):
        raise ValueError("Curve counts do not match split audit")
    t = cfg["training"]
    architecture = architecture or get_architecture(bundle.name)
    # train_one_fold evaluates its second index set after each epoch.
    validation = train_one_fold(
        cfg, bundle, SCAFFOLD, fold, parts["train"], parts["valid"], device,
        history_path, run_id, architecture=architecture,
        progress=progress, run_started=run_started)
    check_metrics(validation, sizes["valid"])
    checkpoint = Path(validation.pop("model_path"))
    seed_everything(t["seed"] + fold)
    sample = collate_curves([bundle.records[i] for i in parts["train"][:2]])
    abm_config = cfg.get("model", {}).get("drug_topology", {}).get("abm", {})
    model = build_model(architecture, sample, abm_config=abm_config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device)
    test = make_loader(
        bundle.records, parts["test"], batch_size=t["batch_size"],
        shuffle=False, num_workers=t["num_workers"], drop_last=False)
    scores = _evaluate(
        model, test, cfg, device, t["amp"] and device.type == "cuda",
        progress=progress, desc=f"{bundle.name} final test", dataset=bundle.name)
    check_metrics(scores, sizes["test"])
    return validation, dict(scores, fold=fold + 1, model_path=str(checkpoint))


def run_cross_validation(cfg, bundle, setting, device, *, architecture=None,
                         progress=True):
    setting = setting.replace("-", "_")
    if setting not in SETTINGS:
        raise ValueError(f"Unsupported setting: {setting}")
    training = cfg["training"]
    if setting == SCAFFOLD:
        from scaffold_unseen.split import indices, prepare_folds

        if bundle.name not in SCAFFOLD_DATASETS:
            raise ValueError(f"Scaffold CV is available for {SCAFFOLD_DATASETS}")
    else:
        folds = make_folds(bundle.records, setting, training["folds"], training["seed"])
    run_dir, run_id = create_run_directory(
        cfg["output"]["results_root"], bundle.name, setting)
    history_path = run_dir / "10fold_training_history.csv"
    if setting == SCAFFOLD:
        roles, audit = prepare_folds(cfg, bundle, run_dir)
        print(f"Verified 10 scaffold folds: {run_dir / 'scaffold_split_manifest.csv'}",
              flush=True)
    fold_metrics_path = run_dir / "10fold_final_metrics.csv"
    results = []
    started = time.monotonic()
    for fold in range(training["folds"]):
        if setting == SCAFFOLD:
            parts = indices(bundle.records, roles[fold + 1])
            validation, result = train_scaffold_fold(
                cfg, bundle, fold, parts, audit[fold]["partitions"], device,
                history_path, run_id, architecture=architecture,
                progress=progress, run_started=started)
            append_csv_row(run_dir / "10fold_validation_metrics.csv",
                           FOLD_METRIC_FIELDS[:-1], validation, excel_compatible=True)
            print(f"{bundle.name} scaffold fold {fold + 1}/10 test: "
                  f"MSE={result['MSE']:.6f} PCC={result['PCC']:.6f} "
                  f"AUC_MAE={result['AUC_MAE']:.6f}", flush=True)
        else:
            train_idx, test_idx = folds[fold]
            result = train_one_fold(
                cfg, bundle, setting, fold, train_idx, test_idx, device,
                history_path, run_id, architecture=architecture,
                progress=progress, run_started=started)
        results.append(result)
        append_csv_row(fold_metrics_path, FOLD_METRIC_FIELDS, result,
                       excel_compatible=True)
    summary = paper_summary(results)
    write_csv_exclusive(
        run_dir / "final_results.csv",
        ("metric", "mean", "std", "mean ± std", "n_folds", "direction"),
        summary,
    )
    return run_dir, results




# NCI60 cold training
# ----------------------------------------------------------------------
HISTORY_FIELDS = (
    "epoch", "train_loss", "train_MSE", "val_MSE", "val_PCC", "val_AUC_MAE",
    "val_curves", "val_points", "best_epoch", "epoch_time_sec", "elapsed_time_sec",
)


FINAL_FIELDS = (
    "best_epoch", "train_curves", "val_curves", "test_curves", "test_points",
    "val_MSE", "val_PCC", "val_AUC_MAE", "test_MSE", "test_PCC",
    "test_AUC_MAE", "model_path",
)


def _evaluate(model, loader, cfg, device, use_amp, *, progress, desc,
              epoch=None, dataset="NCI60"):
    metrics = CurveMetricsAccumulator(auc_coordinate=cfg["evaluation"]["auc_coordinate"])
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(
                loader, desc=desc, disable=not progress, leave=False,
                dynamic_ncols=True, mininterval=1.0)):
            batch = batch.to(device)
            prediction, recovery = evaluation_forward(model, batch, use_amp=use_amp)
            if recovery and not recovery["succeeded"]:
                raise FloatingPointError(
                    f"Non-finite evaluation prediction: dataset={dataset}, "
                    f"stage={desc}, epoch={epoch}, batch={batch_index + 1}")
            metrics.update(prediction, batch.response, batch.dose, batch.mask)
    return metrics.compute()


def run_cold_training(cfg, bundle, train_idx, val_idx, test_idx, split_report,
                      device, *, architecture=None, progress=True):
    """Fit once; select by validation MSE and evaluate test only at the end."""
    if bundle.name != "NCI60":
        raise ValueError("The cold holdout protocol is available only for NCI60")
    settings = cfg["training"]
    slope_weight = settings.get("slope_weight", 0.05)
    seed_everything(settings["seed"])
    run_dir, run_id = create_run_directory(
        cfg["output"]["results_root"], bundle.name, "cold")
    with (run_dir / "cold_split_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(split_report, stream, ensure_ascii=False, indent=2)
    train_loader = make_loader(
        bundle.records, train_idx, batch_size=settings["batch_size"],
        shuffle=True, num_workers=settings["num_workers"],
        drop_last=settings["drop_last"],
    )
    val_loader = make_loader(
        bundle.records, val_idx, batch_size=settings["batch_size"],
        shuffle=False, num_workers=settings["num_workers"], drop_last=False,
    )
    test_loader = make_loader(
        bundle.records, test_idx, batch_size=settings["batch_size"],
        shuffle=False, num_workers=settings["num_workers"], drop_last=False,
    )
    architecture = architecture or get_architecture(bundle.name)
    sample = next(iter(train_loader))
    abm_config = cfg.get("model", {}).get("drug_topology", {}).get("abm", {})
    model = build_model(architecture, sample, abm_config=abm_config).to(device)
    profile = training_profile(cfg, bundle.name)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=profile["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    schedule = settings["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=schedule["factor"], patience=schedule["patience"])
    use_amp = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_mse = math.inf
    best_epoch = None
    best_state = None
    best_val = None
    started = time.monotonic()
    history = run_dir / "cold_training_history.csv"
    epochs = settings["epochs"]
    bar = tqdm(total=epochs, desc="NCI60 cold", disable=not progress, leave=True)
    try:
        for epoch in range(epochs):
            epoch_started = time.monotonic()
            model.train()
            squared_error = torch.zeros((), device=device)
            valid_points = torch.zeros((), device=device, dtype=torch.long)
            loss_total = torch.zeros((), device=device)
            curves_seen = 0
            for batch_index, batch in enumerate(tqdm(
                              train_loader, desc=f"Train {epoch + 1:03d}/{epochs:03d}",
                              disable=not progress, leave=False, position=1,
                              dynamic_ncols=True, mininterval=1.0)):
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred, loss, loss_parts, recovery = training_forward(
                    model, batch, use_amp=use_amp, alpha=profile["alpha"],
                    kl_temperature=settings["kl_temperature"], slope_weight=slope_weight,
                    mse_fn=masked_mse, kl_fn=masked_kl, slope_fn=masked_log_dose_slope_loss)
                mse = loss_parts["MSE"]
                if not torch.isfinite(loss) or (recovery and not recovery["succeeded"]):
                    raise FloatingPointError(
                        f"Non-finite training loss: dataset={bundle.name}, "
                        f"setting=cold, epoch={epoch + 1}, batch={batch_index + 1}")
                scaler.scale(loss).backward()
                if profile["clip_norm"]:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), profile["clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                batch_curves = len(batch.drug_ids)
                curves_seen += batch_curves
                loss_total += loss.detach() * batch_curves
                points = batch.mask.sum()
                squared_error += mse.detach() * points
                valid_points += points
            train_mse = float(squared_error / valid_points)
            scheduler.step(train_mse)
            val = _evaluate(model, val_loader, cfg, device, use_amp, progress=progress,
                            desc=f"Val   {epoch + 1:03d}/{epochs:03d}",
                            epoch=epoch + 1)
            if not math.isfinite(val["MSE"]):
                raise FloatingPointError(f"Non-finite validation MSE at epoch {epoch + 1}")
            if val["MSE"] < best_mse:
                best_mse = val["MSE"]
                best_epoch = epoch + 1
                best_val = val
                best_state = {
                    key: value.detach().cpu().clone() if torch.is_tensor(value)
                    else deepcopy(value)
                    for key, value in model.state_dict().items()
                }
            elapsed = time.monotonic() - started
            append_csv_row(history, HISTORY_FIELDS, {
                "epoch": epoch + 1, "train_loss": float(loss_total / curves_seen),
                "train_MSE": train_mse, "val_MSE": val["MSE"],
                "val_PCC": val["PCC"], "val_AUC_MAE": val["AUC_MAE"],
                "val_curves": val["n_curves"], "val_points": val["n_points"],
                "best_epoch": best_epoch,
                "epoch_time_sec": time.monotonic() - epoch_started,
                "elapsed_time_sec": elapsed,
            }, excel_compatible=True)
            bar.set_postfix_str(
                f"val_MSE:{val['MSE']:.4f} best:{best_epoch} "
                f"elapsed:{int(elapsed)}s")
            bar.update(1)
    finally:
        bar.close()
    model.load_state_dict(best_state)
    checkpoint = (Path(cfg["output"]["models_root"]) / bundle.name / "cold" /
                  run_id / f"{bundle.name}_cold.pt")
    save_model_state(model, checkpoint)
    test = _evaluate(model, test_loader, cfg, device, use_amp,
                     progress=progress, desc="Test  best",
                     epoch=best_epoch)
    result = {
        "best_epoch": best_epoch,
        "train_curves": len(train_idx), "val_curves": len(val_idx),
        "test_curves": test["n_curves"], "test_points": test["n_points"],
        "val_MSE": best_val["MSE"], "val_PCC": best_val["PCC"],
        "val_AUC_MAE": best_val["AUC_MAE"],
        "test_MSE": test["MSE"], "test_PCC": test["PCC"],
        "test_AUC_MAE": test["AUC_MAE"], "model_path": str(checkpoint),
    }
    write_csv_exclusive(run_dir / "cold_final_metrics.csv", FINAL_FIELDS, [result])
    write_csv_exclusive(run_dir / "final_results.csv",
                        ("metric", "validation", "test", "direction"), [
                            {"metric": metric, "validation": best_val[metric],
                             "test": test[metric],
                             "direction": "higher" if metric == "PCC" else "lower"}
                            for metric in ("MSE", "PCC", "AUC_MAE")
                        ])
    del model, optimizer, scheduler, scaler, train_loader, val_loader, test_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run_dir, result


# Training command-line entry point
# ----------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="SOAR sequential ten-fold training")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--split", choices=("fold", "cold"), required=True)
    parser.add_argument("--setting", choices=tuple(SETTINGS),
                        type=lambda s: s.replace("-", "_"),
                        help="Fold setting. Hyphens and underscores are interchangeable "
                             "(e.g. scaffold-unseen or scaffold_unseen).")
    parser.add_argument("--cuda", type=int, required=True)
    parser.add_argument("--no-amp", action="store_true",
                        help="Use full precision to diagnose mixed-precision overflow")
    args = parser.parse_args(argv)
    if args.split == "fold" and args.setting is None:
        parser.error("--split fold requires --setting drug_unseen, cell_unseen or scaffold-unseen")
    if args.split == "fold" and args.setting == SCAFFOLD and args.dataset not in SCAFFOLD_DATASETS:
        parser.error("scaffold-unseen supports " + ", ".join(SCAFFOLD_DATASETS)
                     + ". Use --split cold for NCI60.")
    if args.split == "cold" and args.dataset != "NCI60":
        parser.error("--split cold is available only for NCI60")
    if args.split == "cold" and args.setting is not None:
        parser.error("--split cold does not use --setting")
    cfg = load_config(args.cfg)
    if args.no_amp:
        cfg["training"]["amp"] = False
    model_cfg = cfg.setdefault("model", {})
    slope_weight = cfg["training"]["slope_weight"]
    if not torch.cuda.is_available() or args.cuda < 0 or args.cuda >= torch.cuda.device_count():
        raise RuntimeError(f"Requested CUDA device {args.cuda} is unavailable")
    device = torch.device(f"cuda:{args.cuda}")
    bundle = load_dataset(cfg, args.dataset)
    if args.split == "fold":
        run_dir, _ = run_cross_validation(cfg, bundle, args.setting, device)
    else:
        train_idx, val_idx, test_idx, split_report = make_cold_split(
            bundle.records, seed=cfg["training"]["seed"])
        run_dir, _ = run_cold_training(cfg, bundle, train_idx, val_idx, test_idx,
                                       split_report, device)
    with (run_dir / "experiment.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "dataset": args.dataset, "split": args.split, "setting": args.setting,
            "seed": cfg["training"]["seed"], "epochs": cfg["training"]["epochs"],
            **({"split_manifest": "scaffold_split_manifest.csv",
                "history_metrics": "validation", "checkpoint_selection": "last",
                "evaluation": "8 train, 1 validation, 1 test (cyclic)"}
               if args.setting == SCAFFOLD else {}),
            "use_drug_topology": True,
            "drug_topology": model_cfg.get("drug_topology", {}),
            "fusion": "ACOT",
            "slope_weight": slope_weight,
            "amp": bool(cfg["training"]["amp"]),
        }, stream, indent=2)
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
