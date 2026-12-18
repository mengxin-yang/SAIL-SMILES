"""Equal-budget ridge probes, with train-only scaling and validation selection."""

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .encode import embed, get_encoder, tokenize
from .files import atomic_json as write
from .geometry import FINGERPRINTS, get_fingerprints
from .labeled import label_arrays_for_indices
from .prepare import DATASETS, prepared
from .protocol import ARMS, SEEDS

PROBES = ("FreeSolv", "ESOL", "QM8", "BACE")

ALPHAS = (0.1, 1.0, 10.0, 100.0)


def fingerprint_matrix(smiles, key):
    from rdkit import Chem

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    fps = get_fingerprints(mols)
    if key == "AP":
        rows = [{str(k): float(v) for k, v in fp.GetNonzeroElements().items()} for fp in fps[key]]
    else:
        rows = [{str(k): 1.0 for k in fp.GetOnBits()} for fp in fps[key]]
    vectorizer = DictVectorizer(dtype=np.float64)
    matrix = vectorizer.fit_transform(rows).tocsr()
    return matrix, vectorizer.get_feature_names_out().tolist()


def scale_features(features, train):
    active = np.ones(features.shape[1], dtype=bool)
    if sparse.issparse(features):
        active = np.asarray(features[train].getnnz(axis=0)).ravel() > 0
        assert active.any()
        features = features[:, active].tocsr()
        scaler = StandardScaler(with_mean=False).fit(features[train])
    else:
        scaler = StandardScaler().fit(features[train])
    return scaler.transform(features), scaler, active


def metric_values(y, mask, prediction, spec, selected, std):
    assert np.isfinite(prediction).all()
    result = {}
    if spec["task_type"] == "regression":
        diff = (prediction - y)[mask]
        result.update(rmse=float(np.sqrt(np.mean(diff**2))), mae=float(np.mean(abs(diff))))
        standardized = []
        for j in range(y.shape[1]):
            d = (prediction[:, j] - y[:, j])[mask[:, j]]
            assert len(d), "No labels for a predeclared regression target"
            result["mae_task_" + str(j)] = float(np.mean(abs(d)))
            result["rmse_task_" + str(j)] = float(np.sqrt(np.mean(d**2)))
            standardized.append(float(np.mean(abs(d))) / std[j])
        result["standardized_mae"] = float(np.mean(standardized))
    else:
        for j in range(y.shape[1]):
            target, score = y[mask[:, j], j], prediction[mask[:, j], j]
            if len(np.unique(target)) != 2:
                result["roc_auc_task_" + str(j)] = None
                result["prc_auc_task_" + str(j)] = None
            else:
                precision, recall, _ = precision_recall_curve(target, score)
                result["roc_auc_task_" + str(j)] = float(roc_auc_score(target, score))
                result["prc_auc_task_" + str(j)] = float(auc(recall, precision))
        for key in ("roc_auc", "prc_auc"):
            values = [result[key + "_task_" + str(j)] for j in selected]
            assert values and all(v is not None for v in values), "Undefined predeclared metric task"
            result[key] = float(np.mean(values))
        result["metric_task_count"] = len(selected)
    return result


def run_probe(features, labels, masks, spec, seed, output):
    split = spec["splits"][str(seed)]
    train, valid, test = [np.asarray(split[k], dtype=int) for k in ("train", "valid", "test")]
    assert sorted(np.concatenate([train, valid, test]).tolist()) == list(range(len(labels)))
    x, scaler, active = scale_features(features, train)
    mean, std = np.zeros(labels.shape[1]), np.ones(labels.shape[1])
    if spec["task_type"] == "regression":
        for j in range(labels.shape[1]):
            values = labels[train, j][masks[train, j]]
            assert len(values)
            mean[j], sd = values.mean(), values.std()
            std[j] = sd if sd > 1e-12 else 1.0
    target = (labels - mean) / std
    selected = spec["selected_tasks"][str(seed)]
    history, best_models, best_score, best_alpha = [], None, None, None
    for alpha in ALPHAS:
        models = []
        for j in range(labels.shape[1]):
            index = train[masks[train, j]]
            assert len(index), "No training labels; cannot silently drop target"
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-6, max_iter=5000)
            model.fit(x[index], target[index, j])
            assert np.all(model.n_iter_ < 5000), "Ridge did not converge within the fixed solver budget"
            models.append(model)
        prediction = np.column_stack([model.predict(x[valid]) for model in models]) * std + mean
        metrics = metric_values(labels[valid], masks[valid], prediction, spec, selected, std)
        score = metrics[spec["metric"]]
        history.append(dict(alpha=alpha, valid=metrics))
        improve = best_score is None or (
            score > best_score if spec["higher_is_better"] else score < best_score
        )
        if improve:
            best_score, best_alpha, best_models = score, alpha, models
    # The test predictions are produced only after validation has fixed alpha.
    prediction = np.column_stack([model.predict(x[test]) for model in best_models]) * std + mean
    metrics = metric_values(labels[test], masks[test], prediction, spec, selected, std)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "test_predictions.npz",
        predictions=prediction,
        labels=labels[test],
        masks=masks[test],
        dataset_indices=test,
    )
    np.savez_compressed(
        output / "linear_model.npz",
        coefficients=np.stack([m.coef_ for m in best_models]),
        intercepts=[m.intercept_ for m in best_models],
        label_mean=mean,
        label_std=std,
        feature_scale=scaler.scale_,
        feature_mean=scaler.mean_,
        centered=scaler.with_mean,
        active_input_columns=np.flatnonzero(active),
    )
    write(
        output / "result.json",
        dict(
            verified=True,
            seed=seed,
            best_alpha=best_alpha,
            validation_history=history,
            test=metrics,
            metric=spec["metric"],
            score=metrics[spec["metric"]],
            splits=split,
            metric_tasks=selected,
            selected_features=x.shape[1],
            train_only_scaling=True,
            training_class_counts=[
                np.unique(labels[train, j][masks[train, j]], return_counts=True)[1].tolist()
                for j in range(labels.shape[1])
            ]
            if spec["task_type"] == "classification"
            else None,
            selection="validation only; lowest alpha wins exact ties",
            classifier="ridge least-squares score, not logistic probability",
            input_sha256=spec["input_sha256"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=[*ARMS, "R", "FP"])
    parser.add_argument("dataset", choices=PROBES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    meta = DATASETS[args.dataset]
    spec = dict(
        metric=meta["metric"],
        task_type=meta["task"],
        higher_is_better=meta["task"] == "classification",
        splits={},
        selected_tasks={},
        input_sha256=meta["evaluation_sha256"],
    )
    for seed in SEEDS:
        ds, split, tasks = prepared(args.data, args.dataset, seed)
        spec["splits"][str(seed)] = split
        spec["selected_tasks"][str(seed)] = tasks or list(range(len(meta["labels"])))
    labels, masks = label_arrays_for_indices(ds, list(range(len(ds))))
    strings = [r["smiles"] for r in ds.records]
    folder = args.output / args.dataset / args.arm
    folder.mkdir(parents=True, exist_ok=False)
    if args.arm == "FP":
        if args.checkpoint:
            parser.error("Fingerprint features take no checkpoint")
        modes = FINGERPRINTS
    else:
        modes = ("encoder", "TT_plus_encoder")
        model = get_encoder(args.arm, args.checkpoint)
        h = embed(model, tokenize(strings, canonical=False), args.device)
        np.save(folder / "h.npy", h)
    for mode in modes:
        if mode == "encoder":
            features = h.astype(np.float64)
        else:
            matrix, columns = fingerprint_matrix(strings, "TT" if mode == "TT_plus_encoder" else mode)
            write(folder / (mode + "_columns.json"), columns)
            features = (
                sparse.hstack([matrix, sparse.csr_matrix(h)], format="csr")
                if mode == "TT_plus_encoder"
                else matrix
            )
        for seed in SEEDS:
            run_probe(features, labels, masks, spec, seed, folder / mode / str(seed))


if __name__ == "__main__":
    main()
