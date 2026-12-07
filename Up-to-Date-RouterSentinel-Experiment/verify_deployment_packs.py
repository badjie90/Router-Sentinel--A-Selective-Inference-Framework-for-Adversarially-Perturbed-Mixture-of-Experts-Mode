"""Read-only validation of the Router-Sentinel deployment materials."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

DEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEP / "export"))
from adversarial_pack_io import validate_pixels, validate_outputs, attack_outcome

CONFIGS = (
    ("baseline", "square", "router"),
    ("baseline", "square", "fused"),
    ("baseline", "hopskipjump", "router"),
    ("baseline", "transfer_pgd", "fused"),
    ("full", "square", "router"),
    ("full", "square", "fused"),
    ("full", "hopskipjump", "router"),
    ("full", "transfer_pgd", "fused"),
    ("full", "square", "policy"),
    ("full", "hopskipjump", "policy"),
    ("full", "adaptive_pgd", "policy"),
)
EPS = 8 / 255

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def check_hash(path, digest):
    require(sha(path) == digest, f"Checksum mismatch: {path}")

def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)

def check_files(folder, files):
    for name, digest in files.items():
        check_hash(folder / name, digest)

def verify():
    totals = {"models": 0, "clean_images": 0, "clean_reference_cases": 0,
              "adversarial_packs": 0, "adversarial_cases": 0}
    rows = []
    for dataset in ("bdd100k", "nuimages"):
        base = DEP / "packs" / dataset
        cp = base / "clean"
        cm = read(cp / "manifest.json")
        check_files(cp, cm["files"])
        x, ids, y = (load(cp / name) for name in
                     ("pixels.npy", "image_ids.npy", "labels.npy"))
        require(x.shape == (1000, 3, 224, 224) and x.dtype == np.float32
                and ids.shape == (1000,) and len(set(ids.tolist())) == 1000
                and y.shape == (1000, 3) and y.dtype == np.int8
                and np.isin(y, [0, 1]).all(), "Invalid clean cohort")
        for pixel in x:
            validate_pixels(pixel, pixel, EPS, 0, 1000)
        sub = read(base / "adversarial_subset.json")
        ix = np.sort(np.random.default_rng(20261204).choice(1000, 200, replace=False))
        require(sub["selection_seed"] == 20261204 and sub["n_images"] == 200
                and sub["indices"] == ix.tolist() and sub["image_ids"] == ids[ix].tolist()
                and sub["clean_manifest_sha256"] == sha(cp / "manifest.json"),
                "Subset mismatch")
        totals["clean_images"] += len(ids)
        models = {}
        for variant in ("baseline", "advtrain", "sentinel", "full"):
            folder = DEP / "models" / dataset / variant
            m = read(folder / "manifest.json")
            require(m["dataset"] == dataset and m["variant"] == variant
                    and m["training_seed"] == 42 and m["precision"] == "FP32"
                    and m["opset"] == 17 and m["input_shape"] == [1,3,224,224]
                    and m["split_sha256"] == cm["split_sha256"]
                    and m["config_sha256"] == cm["config_sha256"], "Model metadata mismatch")
            check_hash(folder / "model.onnx", m["onnx_sha256"])
            if variant in ("sentinel", "full"):
                check_hash(folder / "calibration.json", m["calibration_sha256"])
            require(read(folder / "cpu_parity.json")["passed"], "CPU pilot not passed")
            ref = DEP / "reference" / dataset / variant
            r = read(ref / "clean.json")
            check_hash(ref / "clean.npz", r["npz_sha256"])
            p = r["provenance"]
            require(p["checkpoint_sha256"] == m["checkpoint_sha256"]
                    and p["onnx_sha256"] == m["onnx_sha256"]
                    and p["pack_manifest_sha256"] == sha(cp / "manifest.json"),
                    "Clean reference provenance mismatch")
            with np.load(ref / "clean.npz", allow_pickle=False) as z:
                require(np.array_equal(z["image_ids"], ids)
                        and np.array_equal(z["labels"], y), "Clean reference identities mismatch")
                data = {k: z[k] for k in m["output_names"]}
                require(all(v.shape[0] == 1000 for v in data.values()), "Clean reference count mismatch")
                validate_outputs(data)
            models[variant] = m
            totals["models"] += 1
            totals["clean_reference_cases"] += 1000
        expected = {f"{v}__{a}__{t}__seed42" for v,a,t in CONFIGS}
        found = {p.parent.name for p in (base / "adversarial").glob("*/manifest.json")}
        require(found == expected, f"{dataset}: missing or extra packs: {expected ^ found}")
        for variant, attack, target in CONFIGS:
            folder = base / "adversarial" / f"{variant}__{attack}__{target}__seed42"
            manifest = read(folder / "manifest.json")
            p = manifest["provenance"]
            require(manifest["completed"] is True and manifest["final_evaluation_artifact"] is True
                    and manifest["n_images"] == p["n_images"] == 200 and not p["pilot"]
                    and (p["dataset"], p["variant"], p["attack"], p["target"]) == (dataset, variant, attack, target)
                    and p["train_seed"] == p["attack_seed"] == 42
                    and p["epsilon"] == EPS and p["query_budget"] == 1000
                    and p["pgd_steps"] == 100 and p["pgd_restarts"] == 3
                    and p["precision"] == "FP32" and p["ground_truth_used_for_attack"] is False
                    and p["software"]["tf32"] is False
                    and p["source_indices"] == ix.tolist()
                    and p["clean_manifest_sha256"] == sha(cp / "manifest.json")
                    and p["subset_sha256"] == sha(base / "adversarial_subset.json")
                    and p["model"] == models[variant]
                    and p["exported_manifest_sha256"] == sha(DEP / "models" / dataset / variant / "manifest.json"),
                    f"Provenance mismatch: {folder}")
            names = models[variant]["output_names"]
            expected_arrays = {"pixels.npy"} | {
                f"reference_{state}/{name}.npy" for state in ("clean","adv") for name in names}
            required = expected_arrays | {"image_ids.npy", "labels.npy", "source_indices.npy",
                       "progress.json", "metrics.json", "historical_comparison.json"}
            require(set(manifest["files"]) == required, "Pack inventory mismatch")
            check_files(folder, manifest["files"])
            require(np.array_equal(load(folder/"source_indices.npy"), ix)
                    and np.array_equal(load(folder/"image_ids.npy"), ids[ix])
                    and np.array_equal(load(folder/"labels.npy"), y[ix]), "Pack identity mismatch")
            state = read(folder / "progress.json")
            records = state["records"]
            require(state["initialized"] and state["provenance"] == p and len(records) == 200
                    and set(state["arrays"]) == expected_arrays, "Invalid progress record")
            arrays = {name: load(folder / name) for name in expected_arrays}
            for name, arr in arrays.items():
                spec = state["arrays"][name]
                require(list(arr.shape) == spec["shape"] and str(arr.dtype) == spec["dtype"]
                        and arr.shape[0] == 200, "Array schema mismatch")
            require(arrays["pixels.npy"].shape == (200,3,224,224), "Invalid adversarial shape")
            max_linf = 0.0
            n_eligible = n_success = 0
            for i, record in enumerate(records):
                h = hashlib.sha256()
                for name in sorted(arrays):
                    h.update(name.encode())
                    h.update(np.asarray(arrays[name][i]).tobytes())
                require(record["row_sha256"] == h.hexdigest()
                        and record["source_index"] == int(ix[i])
                        and record["image_id"] == str(ids[ix[i]])
                        and record["labels"] == y[ix[i]].tolist(), "Row integrity mismatch")
                linf, l2 = validate_pixels(x[ix[i]], arrays["pixels.npy"][i],
                                          EPS, record["queries"], 1000)
                c, a = ({name: np.asarray(arrays[f"reference_{s}/{name}.npy"][i])
                         for name in names} for s in ("clean", "adv"))
                eligible, success = attack_outcome(target, c, a)
                require(linf == record["linf"] and np.isclose(l2, record["l2"], atol=1e-6, rtol=1e-5)
                        and eligible == record["eligible"] and success == record["attack_success"]
                        and (linf > 1e-7) == record["adversarial_state"]
                        and (eligible or (linf == 0 and record["queries"] == 0)), "Attack record mismatch")
                max_linf = max(max_linf, linf)
                n_eligible += int(eligible)
                n_success += int(success)
            metrics = read(folder / "metrics.json")
            require(metrics["n_images"] == 200, "Metric count mismatch")
            hist = read(folder / "historical_comparison.json")
            row = dict(dataset=dataset, variant=variant, attack=attack, target=target,
                       n_images=200, eligible=n_eligible, successful=n_success,
                       success_among_eligible=n_success/n_eligible if n_eligible else None,
                       max_linf=max_linf, historical_allclose=hist.get("allclose"),
                       historical_attack_records_allclose=hist.get("attack_records_allclose"))
            rows.append(row)
            totals["adversarial_packs"] += 1
            totals["adversarial_cases"] += 200
            print("PASS", json.dumps(row), flush=True)
    require(totals == {"models":8,"clean_images":2000,"clean_reference_cases":8000,
                       "adversarial_packs":22,"adversarial_cases":4400}, "Unexpected totals")
    print("ALL PACKS VERIFIED", json.dumps(totals), flush=True)

if __name__ == "__main__":
    verify()
