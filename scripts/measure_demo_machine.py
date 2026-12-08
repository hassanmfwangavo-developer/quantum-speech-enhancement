"""Measure timing on the machine that will run the demo.

Run this ON the demo laptop, plugged in, with the service started the way it will be on
stage (scripts/run.ps1 plus the QUANTUM_ASR_MODEL you will use). It records:

  1. the machine: CPU, cores, RAM, power source, background CPU load (no hostname or user name);
  2. engine timing in this process (evaluation/benchmark.py, one core, warm-up excluded):
     10 ms streaming call P50/P95/P99, file and sustained-stream throughput, and the
     maximum observed capture-to-output latency for each model;
  3. service timing over HTTP, as the dashboard experiences it: health, enhance on the
     demo clip (first request and repeats), enhance on a 30 s clip (long voice notes),
     and transcribe before & after (first request includes the Whisper load).

It then checks the targets (latency < 30 ms, RTF <= 0.2, transcription well inside the
service timeout) and writes summary.json + summary.md. Uses only the public demo clip.

Examples:
  python scripts/measure_demo_machine.py --label demo-laptop
  python scripts/measure_demo_machine.py --label demo-laptop --models deepfilter_runb --no-service
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_k, "1")   # same as scripts/run.ps1

import argparse
import datetime as dt
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil

from audio_pipeline.ingestion import read_wav
from evaluation.live_client import LiveService, to_api_wav
from training.eval.evaluate import TARGETS

DEMO_CLIP = ROOT / "samples" / "development_noisy.wav"
LONG_SECONDS = 30
ASR_TIMEOUT_S = float(os.getenv("QUANTUM_ASR_TIMEOUT", "90"))


# --------------------------------------------------------------------------- machine
def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def power_plan() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5).stdout
        return out.split("(")[-1].rstrip(")\n ") if "(" in out else out.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def machine_info() -> dict:
    vm = psutil.virtual_memory()
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    freq = psutil.cpu_freq()
    return {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
            "cpu_freq_mhz_current": round(freq.current) if freq else None, "cpu_freq_mhz_max": round(freq.max) if freq else None,
            "ram_gb_total": round(vm.total / 2**30, 1), "ram_gb_available": round(vm.available / 2**30, 1),
            "os": platform.platform(), "python": platform.python_version(),
            "power_plugged": None if battery is None else battery.power_plugged,
            "battery_percent": None if battery is None else battery.percent, "power_plan": power_plan(),
            "background_cpu_percent": psutil.cpu_percent(interval=2.0),
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")}}


# --------------------------------------------------------------------------- engine (in process)
def engine_timing(model: str, samples: np.ndarray, repeats: int) -> dict:
    from evaluation.benchmark import benchmark
    t0 = time.perf_counter()
    r = benchmark(samples, model, repeats)
    causal = r["causal_latency"]
    observed = causal.get("latency_from_sample_capture") or {}
    return {"model": model, "status": "ok", "wall_s": round(time.perf_counter() - t0, 1),
            "stream_call_ms": {k: round(r["stream_call"][k], 3) for k in ("median_ms", "p95_ms", "p99_ms", "max_ms")},
            "file_throughput_x": round(r["throughput_x"], 2), "file_rtf": round(r["real_time_factor"], 4),
            "sustained_stream_throughput_x": round(r["sustained_stream_throughput_x"], 2),
            "fixed_delay_ms": r["latency_components"]["worst_case_added_ms_excluding_compute"],
            "latency_max_observed_ms": observed.get("max_ms"), "latency_p95_observed_ms": observed.get("p95_ms"),
            "latency_target": r["latency_target"], "alignment_verified": causal.get("alignment", {}).get("verified"),
            "one_core_affinity": r["environment"]["affinity_verified"]}


# --------------------------------------------------------------------------- service (HTTP)
def stats(values) -> dict:
    v = sorted(values)
    return {"n": len(v), "median": round(statistics.median(v), 3), "p95": round(float(np.percentile(v, 95)), 3),
            "max": round(v[-1], 3)}


def service_timing(service: LiveService, model: str, wet: float, repeats: int, asr_repeats: int,
                   language: str, samples: np.ndarray, log=print) -> dict:
    out = {}
    t0 = time.perf_counter(); health = service.health(); out["health_s"] = round(time.perf_counter() - t0, 3)
    out["asr_model"] = health["asr"]["model"]; out["asr_ready"] = health["asr"]["ready"]
    out["asr_loaded_before_run"] = health["asr"]["loaded"]
    service.require_model(model)
    short = to_api_wav(samples)
    dur = len(samples) / 8000

    runs = [service.enhance(short, model, wet) for _ in range(repeats)]
    req = [r.request_seconds for r in runs]
    out["enhance_short"] = {"clip_seconds": round(dur, 2), "first_request_s": round(req[0], 3),
                            "request_s": stats(req[1:] or req),
                            "request_rtf_median": round(statistics.median(req[1:] or req) / dur, 3),
                            "model_throughput_x_median": round(statistics.median(r.metadata["throughput_x"] for r in runs), 2),
                            "fallbacks": sum(r.fell_back for r in runs)}
    log(f"  enhance {dur:.1f} s clip: first {req[0]:.2f} s, median {out['enhance_short']['request_s']['median']:.2f} s")

    long = np.tile(samples, int(np.ceil(LONG_SECONDS / dur)))[: LONG_SECONDS * 8000]
    long_runs = [service.enhance(to_api_wav(long), model, wet) for _ in range(2)]
    lr = [r.request_seconds for r in long_runs]
    out["enhance_30s"] = {"clip_seconds": LONG_SECONDS, "request_s": stats(lr),
                          "request_rtf_median": round(statistics.median(lr) / LONG_SECONDS, 3),
                          "model_throughput_x_median": round(statistics.median(r.metadata["throughput_x"] for r in long_runs), 2),
                          "fallbacks": sum(r.fell_back for r in long_runs)}
    log(f"  enhance 30 s clip: median {out['enhance_30s']['request_s']['median']:.2f} s")

    if health["asr"]["ready"]:
        after = runs[-1].audio
        asr = [service.transcribe(short, after, language)[1] for _ in range(asr_repeats)]
        out["transcribe_both"] = {"clip_seconds": round(dur, 2), "language": language, "first_request_s": round(asr[0], 2),
                                  "first_includes_model_load": not health["asr"]["loaded"],
                                  "warm_request_s": stats(asr[1:] or asr)}
        log(f"  transcribe both: first {asr[0]:.1f} s, warm median {out['transcribe_both']['warm_request_s']['median']:.1f} s")
    else:
        out["transcribe_both"] = {"status": f"ASR not ready: {health['asr'].get('detail')}"}
    return out


# --------------------------------------------------------------------------- checks + report
def checks(machine: dict, engines: list[dict], service: dict | None) -> dict:
    c = {}
    if machine["power_plugged"] is False:
        c["on_mains_power"] = False
    c["background_cpu_below_25pct"] = machine["background_cpu_percent"] < 25
    for e in engines:
        if e.get("status") != "ok":
            c[f"{e['model']}_engine_ran"] = False
            continue
        lat = e["latency_max_observed_ms"]
        c[f"{e['model']}_latency_below_{TARGETS['latency_ms_max']:.0f}ms"] = None if lat is None else lat < TARGETS["latency_ms_max"]
        c[f"{e['model']}_file_rtf_le_{TARGETS['rtf_max']}"] = e["file_rtf"] <= TARGETS["rtf_max"]
        c[f"{e['model']}_stream_keeps_up"] = e["sustained_stream_throughput_x"] >= 1
    if service:
        es, el = service["enhance_short"], service["enhance_30s"]
        c["service_no_fallbacks"] = es["fallbacks"] == 0 and el["fallbacks"] == 0
        c["service_30s_clip_faster_than_real_time"] = el["request_rtf_median"] < 1
        c[f"service_30s_clip_rtf_le_{TARGETS['rtf_max']}"] = el["request_rtf_median"] <= TARGETS["rtf_max"]
        tb = service.get("transcribe_both", {})
        if "warm_request_s" in tb:
            c["transcribe_first_within_half_timeout"] = tb["first_request_s"] <= ASR_TIMEOUT_S / 2
    return c


def _v(x, suffix=""):
    return "–" if x is None else f"{x}{suffix}"


def to_markdown(r: dict) -> str:
    m = r["machine"]
    power = {True: "mains", False: "battery"}.get(m["power_plugged"], "desktop / unknown")
    if m["battery_percent"] is not None:
        power += ", battery %s%%" % m["battery_percent"]
    if m["power_plan"]:
        power += ", plan: " + m["power_plan"]
    L = [f"# Demo machine timing — {r['label']}", "", f"Measured {r['created']}.", "",
         "## Machine", "", "| | |", "|---|---|",
         f"| CPU | {m['cpu']} ({m['physical_cores']} cores / {m['logical_cpus']} threads, {_v(m['cpu_freq_mhz_max'], ' MHz')} rated) |",
         f"| RAM | {m['ram_gb_total']} GB ({m['ram_gb_available']} GB free) |",
         f"| OS / Python | {m['os']} / {m['python']} |",
         f"| Power | {power} |",
         f"| Background CPU load | {m['background_cpu_percent']}% |", ""]
    if r["engines"]:
        L += ["## Engine (in process, one core, warm)", "",
              "| Model | 10 ms call P50 / P95 / P99 | Max observed latency | File speed | Stream speed | Target |",
              "|---|---|---|---|---|---|"]
        for e in r["engines"]:
            if e.get("status") != "ok":
                L.append(f"| {e['model']} | {e.get('status')} | | | | |")
                continue
            s = e["stream_call_ms"]
            L.append(f"| {e['model']} | {s['median_ms']:.2f} / {s['p95_ms']:.2f} / {s['p99_ms']:.2f} ms | "
                     f"{_v(e['latency_max_observed_ms'] and round(e['latency_max_observed_ms'], 1), ' ms')} | "
                     f"{e['file_throughput_x']}× | {e['sustained_stream_throughput_x']}× | {e['latency_target']} |")
        L.append("")
    s = r.get("service")
    if s:
        es, el, tb = s["enhance_short"], s["enhance_30s"], s.get("transcribe_both", {})
        L += [f"## Service over HTTP ({r['model']}, ASR {s['asr_model']})", "",
              "| Step | First | Median | P95 | Real-time factor |", "|---|---|---|---|---|",
              f"| Enhance {es['clip_seconds']} s demo clip | {es['first_request_s']} s | {es['request_s']['median']} s | "
              f"{es['request_s']['p95']} s | {es['request_rtf_median']} |",
              f"| Enhance 30 s clip | – | {el['request_s']['median']} s | {el['request_s']['p95']} s | {el['request_rtf_median']} |"]
        if "warm_request_s" in tb:
            L.append(f"| Transcribe before & after | {tb['first_request_s']} s"
                     f"{' (incl. model load)' if tb['first_includes_model_load'] else ''} | "
                     f"{tb['warm_request_s']['median']} s | {tb['warm_request_s']['p95']} s | – |")
        else:
            L.append(f"| Transcribe before & after | {tb.get('status')} | | | |")
        L += ["", f"Health check: {s['health_s']} s. Model speed reported by the service: "
                  f"{es['model_throughput_x_median']}× (demo clip), {el['model_throughput_x_median']}× (30 s clip).", ""]
    L += ["## Checks", ""] + [f"- {k}: {'PASS' if v else 'FAIL' if v is False else 'n/a'}" for k, v in r["checks"].items()]
    L += ["", "Real-time factor = processing time ÷ audio length (lower is better; target ≤ "
              f"{TARGETS['rtf_max']}). Latency target: maximum observed capture-to-output delay < "
              f"{TARGETS['latency_ms_max']:.0f} ms, for this finite run only.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="demo-machine", help="name for this machine in the report")
    ap.add_argument("--api", default=os.getenv("QUANTUM_API", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default="deepfilter_runb", help="model the demo uses (service timing)")
    ap.add_argument("--wet", type=float, default=1.0)
    ap.add_argument("--models", nargs="*", default=["deepfilter_runb", "rnnoise"], help="engines to time in process")
    ap.add_argument("--engine-repeats", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10, help="enhance requests on the demo clip")
    ap.add_argument("--asr-repeats", type=int, default=3)
    ap.add_argument("--language", choices=("auto", "sw", "en"), default="en")
    ap.add_argument("--no-service", action="store_true", help="skip the HTTP measurements")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo_machine")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    samples = read_wav(DEMO_CLIP).samples
    print("Machine...", flush=True)
    machine = machine_info()
    if machine["power_plugged"] is False:
        print("WARNING: running on battery; plug in for representative timing.", flush=True)

    engines = []
    for model in a.models:
        print(f"Engine {model}...", flush=True)
        try:
            engines.append(engine_timing(model, samples, a.engine_repeats))
        except Exception as exc:  # a missing model must not hide the others
            engines.append({"model": model, "status": f"failed: {type(exc).__name__}: {exc}"})

    service = None
    if not a.no_service:
        print(f"Service {a.api}...", flush=True)
        client = LiveService(a.api)
        try:
            service = service_timing(client, a.model, a.wet, max(2, a.repeats), max(2, a.asr_repeats), a.language, samples)
        except Exception as exc:
            raise SystemExit(f"Service timing failed ({exc}). Start the service first, or use --no-service.")
        finally:
            client.close()

    report = {"label": a.label, "created": dt.datetime.now().isoformat(timespec="seconds"), "model": a.model,
              "wet": a.wet, "machine": machine, "engines": engines, "service": service}
    report["checks"] = checks(machine, engines, service)
    out = a.out / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = to_markdown(report)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {out / 'summary.json'} and summary.md")
    return 0 if all(v is not False for v in report["checks"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
