"""Compare the tables baseline, pointwise engine, and sncosmo on fixed simulations."""

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sncosmo

BANDS = ["bessellb", "bessellv", "bessellr"]
PHASE_RANGE = [-25.0, 55.0]
CASES = {
    "single": (1, True),
    "shared20": (20, False),
    "different20": (20, True),
    "tmax": (1, True),
}
ENGINES = ["baseline", "pointwise", "sncosmo"]
ROOT = Path(__file__).resolve().parents[1]
BASELINE_SRC = Path("/tmp/opencode/saltjax-base/src")


def simulate(n, per_sn):
    rng = np.random.default_rng(42)
    z = rng.uniform(0.02, 0.08, n)
    targets = pd.DataFrame(
        {
            "z": z,
            "t0": rng.uniform(59000, 59100, n),
            "x0": 2e-3 * (0.03 / z) ** 2,
            "x1": rng.normal(0, 1, n),
            "c": rng.normal(0, 0.1, n),
            "mwebv": rng.uniform(0.0, 0.3, n),
        },
        index=pd.Index(np.arange(n), name="index"),
    )
    lcs = []
    bandpasses = {}
    source = sncosmo.get_source("salt2")
    for i, row in targets.iterrows():
        model = sncosmo.Model(
            source,
            effects=[sncosmo.CCM89Dust()],
            effect_names=["mw"],
            effect_frames=["obs"],
        )
        model.set(
            z=row["z"],
            t0=row["t0"],
            x0=row["x0"],
            x1=row["x1"],
            c=row["c"],
            mwebv=row["mwebv"],
        )
        time_ = np.sort(row["t0"] + rng.uniform(-20, 50, 60))
        row_bands = []
        for k, band in enumerate(BANDS):
            if per_sn:
                bp_rng = np.random.default_rng(1000 + 10 * i + k)
                base = sncosmo.get_bandpass(band)
                wave = base.wave + bp_rng.uniform(-50, 50)
                trans = np.clip(
                    np.interp(wave, base.wave, base.trans) * bp_rng.uniform(0.8, 1.2),
                    0,
                    None,
                )
                bp = sncosmo.Bandpass(wave, trans, name=f"sn{i}_{band}")
                bandpasses[bp.name] = bp
                row_bands.append(bp)
            else:
                row_bands.append(band)
        band = rng.choice(len(BANDS), len(time_))
        flux = np.zeros(len(time_))
        for k, band_name in enumerate(BANDS):
            selected = band == k
            if per_sn:
                flux[selected] = model.bandflux(
                    row_bands[k], time_[selected], zp=25.0, zpsys="ab"
                )
            else:
                flux[selected] = model.bandflux(
                    band_name, time_[selected], zp=25.0, zpsys="ab"
                )
        fluxerr = 0.03 * flux.max() + 0.02 * np.abs(flux)
        labels = np.array(
            [row_bands[k].name if per_sn else BANDS[k] for k in band]
        )
        lcs.append(
            pd.DataFrame(
                {
                    "time": time_,
                    "band": labels,
                    "zp": 25.0,
                    "zpsys": "ab",
                    "flux": flux + rng.normal(0, fluxerr),
                    "fluxerr": fluxerr,
                }
            )
        )
    data = pd.concat(lcs, keys=targets.index, names=["index", "index_obs"])
    return data, targets, bandpasses or None


def sncosmo_lightcurve(data, index, bandpasses):
    lc = data.xs(index)
    bands = np.array(
        [bandpasses[b] if bandpasses is not None else b for b in lc["band"]],
        dtype=object,
    )
    return {
        "time": lc["time"].to_numpy(float),
        "band": bands,
        "flux": lc["flux"].to_numpy(float),
        "fluxerr": lc["fluxerr"].to_numpy(float),
        "zp": lc["zp"].to_numpy(float),
        "zpsys": lc["zpsys"].to_numpy(str),
    }


def bounds_for(row):
    return {
        "t0": (row["t0"] - 15.0, row["t0"] + 15.0),
        "x1": (row["x1"] - 5.0, row["x1"] + 5.0),
        "c": (row["c"] - 1.0, row["c"] + 1.0),
    }


def fit_sncosmo_one(lc, row, vary):
    model = sncosmo.Model(
        sncosmo.get_source("salt2"),
        effects=[sncosmo.CCM89Dust()],
        effect_names=["mw"],
        effect_frames=["obs"],
    )
    model.set(
        z=row["z"],
        t0=row["t0"],
        x0=row["x0"],
        x1=row["x1"],
        c=row["c"],
        mwebv=row["mwebv"],
    )
    bounds = {key: value for key, value in bounds_for(row).items() if key in vary}
    return sncosmo.fit_lc(lc, model, vary, bounds=bounds, modelcov=True)


def sncosmo_values(results):
    values = {"chi2": [float(result.chisq) for result in results]}
    for parameter in ["t0", "x0", "x1", "c"]:
        values[parameter] = [
            float(result.parameters[result.param_names.index(parameter)])
            for result in results
        ]
    return values


def saltjax_values(result):
    values = {
        "chi2": [float(value) for value in result["chi2"]],
        "valid": [bool(value) for value in result["valid"]],
    }
    for parameter in ["t0", "x0", "x1", "c"]:
        values[parameter] = [float(value) for value in result[parameter]]
    if "nrefit" in result:
        values["nrefit"] = [int(value) for value in result["nrefit"]]
    return values


def load_payload(workdir, case):
    with (workdir / f"{case}.pkl").open("rb") as stream:
        return pickle.load(stream)


def prepare_case(case, workdir):
    n, per_sn = CASES[case]
    data, targets, bandpasses = simulate(n, per_sn)
    grid = None
    center = None
    if case == "tmax":
        lc = sncosmo_lightcurve(data, 0, bandpasses)
        result, _ = fit_sncosmo_one(
            lc, targets.loc[0], ["t0", "x0", "x1", "c"]
        )
        center = float(result.parameters[result.param_names.index("t0")])
        grid = np.linspace(center - 3.0, center + 3.0, 50)
    payload = {
        "data": data,
        "targets": targets,
        "bandpasses": bandpasses,
        "grid": grid,
        "center": center,
    }
    with (workdir / f"{case}.pkl").open("wb") as stream:
        pickle.dump(payload, stream)
    return {
        "case": case,
        "targets": n,
        "points_per_target": 60,
        "bandpasses": "per-SN effective" if per_sn else "shared registered",
        "grid_center": center,
        "grid_points": None if grid is None else len(grid),
    }


def install_compile_timer(fit_module):
    original = fit_module.compile_all
    state = {"seconds": 0.0}

    def timed(tasks, *args, **kwargs):
        start = time.perf_counter()
        try:
            return original(tasks, *args, **kwargs)
        finally:
            state["seconds"] += time.perf_counter() - start

    fit_module.compile_all = timed
    return state


def run_saltjax(payload, engine, uncertainties, warm_runs):
    import saltjax
    import saltjax.fit as fit_module
    from saltjax import fitter

    data = payload["data"]
    targets = payload["targets"]
    bandpasses = payload["bandpasses"]
    grid = payload["grid"]
    kwargs = {
        "bandpasses": bandpasses,
        "modelcov": True,
        "phase_range": PHASE_RANGE,
        "guess": "truth",
    }
    if engine == "pointwise":
        kwargs["uncertainties"] = uncertainties
    timer = install_compile_timer(fit_module)
    if grid is None:
        start = time.perf_counter()
        first = saltjax.fit_lc(data, targets, **kwargs)
        cold = time.perf_counter() - start
        warm = []
        for _ in range(warm_runs):
            start = time.perf_counter()
            saltjax.fit_lc(data, targets, **kwargs)
            warm.append(time.perf_counter() - start)
        return {
            "cold_s": cold,
            "compile_s": timer["seconds"],
            "warm_s": warm,
            "warm_mean_s": float(np.mean(warm)),
            "compiled": fitter.get_ncompiled(),
            "values": saltjax_values(first),
        }
    loop_times = []
    first_fit = None
    chi2_loops = []
    for _ in range(2):
        loop_targets = targets.copy()
        loop_chi2 = []
        start_loop = time.perf_counter()
        for node in grid:
            loop_targets["t0"] = node
            start = time.perf_counter()
            result = saltjax.fit_lc(
                data,
                loop_targets,
                vary=["x0", "x1", "c"],
                **kwargs,
            )
            elapsed = time.perf_counter() - start
            if first_fit is None:
                first_fit = elapsed
            loop_chi2.append(float(result["chi2"].iloc[0]))
        loop_times.append(time.perf_counter() - start_loop)
        chi2_loops.append(loop_chi2)
    return {
        "cold_s": loop_times[0],
        "compile_s": timer["seconds"],
        "first_fit_s": first_fit,
        "warm_s": loop_times[1:],
        "warm_mean_s": float(np.mean(loop_times[1:])),
        "warm_per_fit_s": float(np.mean(loop_times[1:]) / len(grid)),
        "compiled": fitter.get_ncompiled(),
        "grid": [float(value) for value in grid],
        "chi2": chi2_loops[0],
        "warm_chi2": chi2_loops[1],
    }


def run_sncosmo(payload, warm_runs):
    data = payload["data"]
    targets = payload["targets"]
    bandpasses = payload["bandpasses"]
    grid = payload["grid"]
    if grid is None:
        lcs = [sncosmo_lightcurve(data, index, bandpasses) for index in targets.index]

        def one_loop():
            results = []
            for index, lc in zip(targets.index, lcs):
                results.append(fit_sncosmo_one(lc, targets.loc[index], ["t0", "x0", "x1", "c"])[0])
            return results

        start = time.perf_counter()
        first = one_loop()
        cold = time.perf_counter() - start
        warm = []
        for _ in range(warm_runs):
            start = time.perf_counter()
            one_loop()
            warm.append(time.perf_counter() - start)
        return {
            "cold_s": cold,
            "compile_s": 0.0,
            "warm_s": warm,
            "warm_mean_s": float(np.mean(warm)),
            "compiled": 0,
            "values": sncosmo_values(first),
        }
    lc = sncosmo_lightcurve(data, 0, bandpasses)
    loop_times = []
    first_fit = None
    chi2_loops = []
    for _ in range(2):
        loop_chi2 = []
        start_loop = time.perf_counter()
        for node in grid:
            row = targets.loc[0].copy()
            row["t0"] = node
            start = time.perf_counter()
            result, _ = fit_sncosmo_one(lc, row, ["x0", "x1", "c"])
            elapsed = time.perf_counter() - start
            if first_fit is None:
                first_fit = elapsed
            loop_chi2.append(float(result.chisq))
        loop_times.append(time.perf_counter() - start_loop)
        chi2_loops.append(loop_chi2)
    return {
        "cold_s": loop_times[0],
        "compile_s": 0.0,
        "first_fit_s": first_fit,
        "warm_s": loop_times[1:],
        "warm_mean_s": float(np.mean(loop_times[1:])),
        "warm_per_fit_s": float(np.mean(loop_times[1:]) / len(grid)),
        "compiled": 0,
        "grid": [float(value) for value in grid],
        "chi2": chi2_loops[0],
        "warm_chi2": chi2_loops[1],
    }


def worker(args):
    payload = load_payload(args.workdir, args.case)
    if args.engine == "sncosmo":
        result = run_sncosmo(payload, args.warm_runs)
    else:
        uncertainties = args.uncertainties == "true"
        result = run_saltjax(payload, args.engine, uncertainties, args.warm_runs)
    result.update(
        {
            "case": args.case,
            "engine": args.engine,
            "uncertainties": args.uncertainties if args.engine == "pointwise" else None,
        }
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")


def run_all(args):
    args.workdir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        if not (args.workdir / f"{case}.pkl").exists():
            prepare_case(case, args.workdir)
    configs = []
    for case in args.cases:
        for engine in args.engines:
            modes = [None] if engine != "pointwise" else ["true", "false"]
            for mode in modes:
                configs.append((case, engine, mode))
    results = []
    for case, engine, mode in configs:
        name = f"{case}__{engine}__{mode or 'default'}"
        output = args.workdir / f"{name}.json"
        log = args.workdir / f"{name}.log"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--case",
            case,
            "--engine",
            engine,
            "--workdir",
            str(args.workdir),
            "--output",
            str(output),
            "--warm-runs",
            str(args.warm_runs),
        ]
        if mode is not None:
            command.extend(["--uncertainties", mode])
        env = os.environ.copy()
        if engine == "baseline":
            env["PYTHONPATH"] = str(args.baseline_src)
        elif engine == "pointwise":
            env["PYTHONPATH"] = str(ROOT / "src")
        else:
            env["PYTHONPATH"] = ""
        env["JAX_ENABLE_X64"] = "1"
        with log.open("w") as stream:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=900,
            )
        if completed.returncode:
            raise RuntimeError(f"{name} failed; see {log}")
        results.append(json.loads(output.read_text()))
        print(f"finished {name}", flush=True)
    (args.workdir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--workdir", type=Path, required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--workdir", type=Path, required=True)
    run_parser.add_argument("--warm-runs", type=int, default=2)
    run_parser.add_argument("--baseline-src", type=Path, default=BASELINE_SRC)
    run_parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    run_parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--case", choices=CASES, required=True)
    worker_parser.add_argument("--engine", choices=ENGINES, required=True)
    worker_parser.add_argument("--uncertainties", choices=["true", "false"], default="true")
    worker_parser.add_argument("--workdir", type=Path, required=True)
    worker_parser.add_argument("--output", type=Path, required=True)
    worker_parser.add_argument("--warm-runs", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        args.workdir.mkdir(parents=True, exist_ok=True)
        metadata = [prepare_case(case, args.workdir) for case in CASES]
        (args.workdir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    elif args.command == "run":
        run_all(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
