"""The 30 binary TabArena-v0.1 tasks of the paper, and the export of one task split from OpenML.

`BINARY_TASKS` is frozen from the TabArena-v0.1 task metadata (problem_type == 'binary', one row per dataset):
(dataset name, OpenML task id, target column). `export` downloads the task from OpenML (extra `tabarena`:
`pip install corewsp[tabarena]`), writes the development part (the split's official training rows) to `dev_dir` and the
split's test rows to `test_dir` only; test rows are never part of a task directory and are not redistributed.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from corewsp.data import binarize, make_meta, prepare_frame, write_task

OUTER_FOLDS = 3   # TabArena-v0.1: every repeat is a 3-fold outer cross-validation

BINARY_TASKS = (
    ("Amazon_employee_access", 363613, "ResourceApproved"),
    ("APSFailure", 363616, "AirPressureSystemFailure"),
    ("bank-marketing", 363618, "SubscribeTermDeposit"),
    ("Bank_Customer_Churn", 363619, "churn"),
    ("Bioresponse", 363620, "MoleculeElicitsResponse"),
    ("blood-transfusion-service-center", 363621, "DonatedBloodInMarch2007"),
    ("churn", 363623, "CustomerChurned"),
    ("coil2000_insurance_policies", 363624, "MobileHomePolicy"),
    ("credit-g", 363626, "good_or_bad_customer"),
    ("credit_card_clients_default", 363627, "DefaultOnPaymentNextMonth"),
    ("customer_satisfaction_in_airline", 363628, "satisfaction"),
    ("diabetes", 363629, "TestedPositiveForDiabetes"),
    ("Diabetes130US", 363630, "EarlyReadmission"),
    ("E-CommereShippingData", 363632, "ArrivedLate"),
    ("Fitness_Club", 363671, "attended"),
    ("GiveMeSomeCredit", 363673, "FinancialDistressNextTwoYears"),
    ("hazelnut-spread-contaminant-detection", 363674, "Contaminated"),
    ("heloc", 363676, "RiskPerformance"),
    ("HR_Analytics_Job_Change_of_Data_Scientists", 363679, "LookingForJobChange"),
    ("in_vehicle_coupon_recommendation", 363681, "AcceptCoupon"),
    ("Is-this-a-good-customer", 363682, "bad_client_target"),
    ("kddcup09_appetency", 363683, "appetency"),
    ("Marketing_Campaign", 363684, "Response"),
    ("NATICUSdroid", 363689, "Malware"),
    ("online_shoppers_intention", 363691, "Revenue"),
    ("polish_companies_bankruptcy", 363694, "company_bankrupt"),
    ("qsar-biodeg", 363696, "Biodegradable"),
    ("seismic-bumps", 363700, "HighEnergySeismicBump"),
    ("taiwanese_bankruptcy_prediction", 363706, "Bankrupt"),
    ("jm1", 363712, "defects"),
)


def task_key(name, split):
    """`<dataset>` for split 0, `<dataset>_split<N>` otherwise (split N = 3 * repeat + fold)."""
    return name if split == 0 else f'{name}_split{split}'


def _cache_dir():
    return os.environ.get('COREWSP_OPENML_CACHE') or os.path.expanduser('~/.cache/corewsp/openml')


def export(name, split, dev_dir, test_dir):
    """Export TabArena split `split` of task `name` -> development task dir `dev_dir/<key>` (returned) and the
    test rows to `test_dir/<key>` (X.parquet, y.npy). Folds are seeded by `wsp-dt:<key>`, as in the paper."""
    table = {n: (tid, tgt) for n, tid, tgt in BINARY_TASKS}
    if name not in table:
        raise ValueError(f'{name!r} is not one of the {len(table)} binary TabArena tasks: {sorted(table)}')
    task_id, target = table[name]
    try:
        import openml
    except ImportError as e:
        raise ImportError('TabArena export needs openml: pip install "corewsp[tabarena]"') from e
    openml.config.set_root_cache_directory(_cache_dir())
    repeat, fold = divmod(split, OUTER_FOLDS)
    key = task_key(name, split)
    task = openml.tasks.get_task(task_id, download_splits=True, download_data=True,
                                 download_qualities=False, download_features_meta_data=False)
    ds = task.get_dataset(download_data=True, download_qualities=False, download_features_meta_data=False)
    X, y, _, _ = ds.get_data(target=target, dataset_format='dataframe')
    yb, labels, positive = binarize(y)
    train, test = task.get_train_test_split_indices(repeat=repeat, fold=fold, sample=0)
    train, test = np.sort(train), np.sort(test)
    assert not set(train) & set(test) and len(train) + len(test) == len(X)
    Xa, kinds = prepare_frame(X)
    Xt = Xa.iloc[train].reset_index(drop=True)
    ytr = yb[train]
    meta = make_meta(key, target, labels, positive, Xt, ytr, kinds, openml_task_id=task_id)
    if split:
        meta |= {'dataset': name, 'split': split, 'repeat': repeat, 'fold': fold}
    out = Path(dev_dir) / key
    write_task(out, Xt, ytr, f'wsp-dt:{key}', meta)
    tdir = Path(test_dir) / key
    tdir.mkdir(parents=True, exist_ok=True)
    Xa.iloc[test].reset_index(drop=True).to_parquet(tdir / 'X.parquet', index=False)
    np.save(tdir / 'y.npy', yb[test])
    print(f"{key}: {len(ytr)} rows, {len(kinds)} columns "
          f"({sum(v == 'categorical' for v in kinds.values())} categorical), positive '{positive}' "
          f"rate {ytr.mean():.3f}", flush=True)
    return out
