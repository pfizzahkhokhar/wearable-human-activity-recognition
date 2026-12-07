"""receive sensor data, classify activity, and update the live dashboard"""

import argparse
import asyncio
import csv
import json
import math
import os
import importlib.util
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
missing = [name for name in ("numpy", "scipy", "tensorflow", "bleak")
           if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(
        f"Missing dependencies: {', '.join(missing)}.\n"
        "Activate iab330-venv, then run: python -m pip install -r requirements.txt"
    )
import numpy as np
from scipy import signal
import tensorflow as tf

from technique_models import load_technique_model, predict_feature_csv
from sample_timing import SampleTimeline, sample_time, utc_iso
from db_config import database_url

ROOT = Path(__file__).resolve().parent
ARDUINO_DIR = ROOT / "arduino"
ML_DIR = ROOT / "ML"
DATA_DIR = ARDUINO_DIR / "data"
from arduino import har_receiver as receiver


# store the latest readings and predictions for the dashboard
FRONTEND_DIR = ROOT / "frontend"
LIVE_JSON = FRONTEND_DIR / "live_data.json"

LIVE_STATE = {
    "activity": "Waiting for both IMUs",
    "confidence": 0.0,
    "probs": {
        "jogging": 0.0,
        "marathon": 0.0,
        "sprinting": 0.0,
    },
    "knee_angle": 0.0,
    "gait_phase": "Waiting",
    "latency_ms": 0.0,
    "feedback_main": "Waiting for live technique output",
    "feedback_sub": (
        "Live sensor data will appear as soon as the thigh and shin nodes connect."
    ),
    "corrections": {
        "hip_flexion": 0.0,
        "hip_extension": 0.0,
        "knee_flexion": 0.0,
        "knee_extension": 0.0,
    },
    "thigh": {
        "ax": 0.0, "ay": 0.0, "az": 0.0,
        "gx": 0.0, "gy": 0.0, "gz": 0.0,
    },
    "shin": {
        "ax": 0.0, "ay": 0.0, "az": 0.0,
        "gx": 0.0, "gy": 0.0, "gz": 0.0,
    },
}


NODE_NAMES = receiver.NODE_NAMES
RUN_ID = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
QUEUE = asyncio.Queue(maxsize=5000)
FS = 80
WINDOW = 160
HOP = 80

STILL_ACCEL_THRESHOLD = 0.5
STILL_GYRO_THRESHOLD = 5.0
EXPERIMENTAL_JOGGING = os.getenv("IAB330_EXPERIMENTAL_JOGGING", "0") == "1"
MATCH_THRESHOLD = 0.65
PHASES = ("toe_off", "knee_lift", "ground_contact", "pre_contact")
CORRECTIONS = (
    "thigh_below_reference", "thigh_above_reference",
    "knee_below_reference", "knee_above_reference",
)
LOW_PASS_SOS = signal.butter(4, 15, fs=FS, btype="lowpass", output="sos")


# send database writes through a separate worker process
import queue
import subprocess
import threading

DATABASE_URL = database_url()
PARTICIPANT_ID = os.getenv("IAB330_PARTICIPANT_ID", "demo")
SESSION_ACTIVITY = "live"
DB_LOGGER = ROOT / "db_logger2.py"
DB_QUEUE = queue.Queue(maxsize=200000)
DB_STATE = {"proc": None, "thread": None, "enabled": False}


def db_imu(name, wall_time, reading):
    if not DB_STATE["enabled"]:
        return
    row = [None] * 12
    offset = 0 if "thigh" in name.lower() else 6
    row[offset:offset + 6] = [float(v) for v in list(reading)[:6]]
    try:
        DB_QUEUE.put_nowait(["imu", wall_time, *row])
    except queue.Full:
        pass


def db_prediction(window_start_wall, label, score):
    if not DB_STATE["enabled"]:
        return
    try:
        DB_QUEUE.put_nowait(["pred", window_start_wall, label[:20], float(score)])
    except queue.Full:
        pass


def format_feedback(phase, match_score, scores, technique_model):
    """format technique scores as feedback text and a severity score"""
    clean = {str(k): float(v) for k, v in scores.items()}
    if not clean:
        return None, None
    top = max(clean, key=clean.get)
    detail = ", ".join(f"{k}={v:.3f}" for k, v in clean.items())
    text = (f"[UNVALIDATED] {technique_model} {phase}: {top} "
            f"(stride match={float(match_score):.3f}; scores: {detail})")
    return text, clean[top]


def db_feedback(phase_start_wall, phase, match_score, scores, technique_model,
                phase_end_wall, prediction_start_wall):
    if not DB_STATE["enabled"]:
        return
    text, confidence = format_feedback(phase, match_score, scores, technique_model)
    if text is None:
        return
    text += (f"; phase_end={utc_iso(phase_end_wall)}"
             f"; activity_window_start={utc_iso(prediction_start_wall)}")
    try:
        DB_QUEUE.put_nowait(["feedback", phase_start_wall, text, confidence])
    except queue.Full:
        pass


def _db_pipe():
    proc = DB_STATE["proc"]
    while True:
        item = DB_QUEUE.get()
        if item is None:
            break
        try:
            line = json.dumps(item)
        except (TypeError, ValueError) as ex:
            print(f"[DB] Unserialisable row skipped: {ex}")
            continue
        try:
            proc.stdin.write(line + "\n")
        except (BrokenPipeError, OSError, ValueError):
            DB_STATE["enabled"] = False
            print("[DB] Logger process stopped; database logging disabled")
            break


def db_start():
    if not DATABASE_URL:
        print("[DB] IAB330_DATABASE_URL is not set; database logging disabled")
        return
    if not DB_LOGGER.is_file():
        print(f"[DB] {DB_LOGGER.name} not found; database logging disabled")
        return
    env = dict(os.environ, IAB330_DATABASE_URL=DATABASE_URL)
    DB_STATE["proc"] = subprocess.Popen(
        [sys.executable, str(DB_LOGGER), PARTICIPANT_ID, str(FS),
         "running_activity_classifier", SESSION_ACTIVITY],
        stdin=subprocess.PIPE, text=True, env=env,
    )
    DB_STATE["thread"] = threading.Thread(target=_db_pipe, daemon=True)
    DB_STATE["thread"].start()
    DB_STATE["enabled"] = True


def db_stop():
    if DB_STATE["proc"] is None:
        return
    DB_STATE["enabled"] = False
    try:
        DB_QUEUE.put(None, timeout=5)
    except queue.Full:
        pass
    DB_STATE["thread"].join(timeout=15)
    try:
        DB_STATE["proc"].stdin.close()
    except Exception:
        pass
    try:
        DB_STATE["proc"].wait(timeout=30)
    except subprocess.TimeoutExpired:
        DB_STATE["proc"].kill()


def required_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Copy the exported model checkpoints and preprocessing "
            "artifacts into ML/ before running this application."
        )
    return path


# load model checkpoints and their matching input contracts
def load_models(jogging_variant="four_phase"):
    activity_dir = ML_DIR / "activity_classification"
    contract = json.loads(required_file(activity_dir / "runtime_contract.json").read_text())
    assert (contract["sampling_hz"], contract["window_samples"],
            contract["window_stride_samples"]) == (FS, WINDOW, HOP), (
        "Classifier sampling settings differ from runtime configuration."
    )
    channels = required_file(activity_dir / "channel_order.txt").read_text().splitlines()
    if channels != contract["channel_order"]:
        raise ValueError("channel_order.txt differs from runtime_contract.json")

    classes = required_file(activity_dir / "class_names.txt").read_text().splitlines()
    if classes != contract["class_order"]:
        raise ValueError("class_names.txt differs from runtime_contract.json")
    mean = np.load(required_file(activity_dir / "channel_mean.npy")).reshape(12)
    std = np.maximum(
        np.load(required_file(activity_dir / "channel_std.npy")).reshape(12), 1e-6
    )
    classifier = tf.keras.models.load_model(
        required_file(activity_dir / "running_activity_classifier.keras"),
        compile=False,
    )
    if tuple(classifier.input_shape[1:]) != (WINDOW, 12):
        raise ValueError(f"Unexpected activity classifier input: {classifier.input_shape}")
    if classifier.output_shape[-1] != len(classes):
        raise ValueError("Number of class names does not match classifier outputs")
    print(f"[ML] Activity classifier loaded, classes: {classes}")

    techniques = {}
    for activity in ("jogging", "sprinting", "endurance"):
        try:
            techniques[activity] = load_technique_model(ML_DIR, activity, jogging_variant)
            print(f"[TECH] {activity}: model and preprocessing loaded; "
                  f"phases={techniques[activity].trained_phases}")
        except Exception as ex:
            print(f"[TECH] {activity}: unavailable: {ex}")

    jogging = None
    if "jogging" in techniques:
        try:
            jogging = {"library": json.loads(
                (ML_DIR / "jogging" / "jogging_phase_library.json").read_text())}
            print("[TECH] Jogging experimental phase reference loaded")
        except (OSError, ValueError) as ex:
            print(f"[TECH] Jogging reference could not be loaded: {ex}")

    return classifier, classes, mean, std, techniques, jogging


def resample_rows(values, length):
    src = np.linspace(0.0, 1.0, len(values))
    dst = np.linspace(0.0, 1.0, length)
    return np.column_stack([np.interp(dst, src, values[:, j])
                            for j in range(values.shape[1])]).astype(np.float32)


# align both sensor streams onto a shared sample window
def window_from_buffers(buffers, end, count):
    grid = end - (count - 1 - np.arange(count)) / FS
    streams = []
    for name in NODE_NAMES:
        rows = list(buffers[name])
        times = np.asarray([row[0] for row in rows], dtype=float)
        vals = np.asarray([row[1] for row in rows], dtype=float)
        if len(times) < 2 or times[0] > grid[0] or times[-1] < grid[-1]:
            raise ValueError(f"{name}: missing overlapping sample history")
        select = (times >= grid[0] - .1) & (times <= grid[-1] + .1)
        times, vals = times[select], vals[select]
        if len(times) < count * .65 or np.max(np.diff(times)) > .18:
            raise ValueError(f"{name}: insufficient data or sampling gap")
        streams.append(np.column_stack(
            [np.interp(grid, times, vals[:, channel]) for channel in range(6)]
        ))
    x = np.column_stack(streams)
    return signal.sosfiltfilt(LOW_PASS_SOS, x, axis=0).astype(np.float32)


# skip inference when both sensors show little movement
def is_low_motion(x, accel_threshold=STILL_ACCEL_THRESHOLD,
                  gyro_threshold=STILL_GYRO_THRESHOLD):
    """check for low motion in physical units before normalization"""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != 12 or not np.isfinite(x).all():
        raise ValueError("Motion check requires finite samples with 12 IMU channels")
    for offset in (0, 6):
        accel = x[:, offset:offset + 3]
        gyro = x[:, offset + 3:offset + 6]
        accel_motion = np.sqrt(np.mean(np.sum((accel - accel.mean(axis=0)) ** 2, axis=1)))
        gyro_motion = np.sqrt(np.mean(np.sum(gyro ** 2, axis=1)))
        if accel_motion > accel_threshold or gyro_motion > gyro_threshold:
            return False
    return True


# estimate experimental joint motion from the assumed sagittal axis
def estimate_uncalibrated_kinematics(x):

    def segment_tilt(s):
        tilt_acc = np.rad2deg(np.arctan2(
            s[:, 0], np.sqrt(s[:, 1] ** 2 + s[:, 2] ** 2) + 1e-9
        ))
        tilt = np.empty(len(s))
        tilt[0] = tilt_acc[0]
        for i in range(1, len(s)):
            tilt[i] = .98 * (tilt[i - 1] + s[i, 4] / FS) + .02 * tilt_acc[i]
        return tilt
    thigh = segment_tilt(x[:, :6])
    shank = segment_tilt(x[:, 6:])
    knee = shank - thigh
    return np.column_stack([
        thigh, np.gradient(thigh, 1 / FS),
        shank, np.gradient(shank, 1 / FS),
        knee, np.gradient(knee, 1 / FS),
    ]).astype(np.float32)


def experimental_jogging_predictions(x, jogging, technique):
    """estimate unvalidated technique scores from a candidate stride"""
    lib = jogging["library"]
    reference = np.asarray(lib["template_mean"], dtype=float)
    reference = (reference - reference.mean(axis=0)) / np.maximum(reference.std(axis=0), 1e-6)
    magnitudes = np.column_stack([
        np.linalg.norm(x[:, 3:6], axis=1),
        np.linalg.norm(x[:, 9:12], axis=1),
    ])
    best = None
    for duration in (.5, .6, .7, .8, .9, 1.0, 1.1, 1.2):
        width = round(duration * FS)
        for start in range(0, len(x) - width + 1, 8):
            candidate = resample_rows(magnitudes[start:start + width], 100)
            candidate = (candidate - candidate.mean(axis=0)) / np.maximum(
                candidate.std(axis=0), 1e-6
            )
            corr = [np.corrcoef(candidate[:, j], reference[:, j])[0, 1] for j in range(2)]
            score = float(np.mean(corr))
            if np.isfinite(score) and (best is None or score > best[0]):
                best = (score, start, start + width)
    if best is None or best[0] < MATCH_THRESHOLD:
        return [], best[0] if best else float("nan")
    score, start, stop = best
    features = estimate_uncalibrated_kinematics(x)
    results = []
    for phase in technique.trained_phases:
        if phase not in lib.get("phase_bounds", {}):
            continue
        lo, hi = lib["phase_bounds"][phase]
        begin = start + round(lo * (stop - start))
        end = start + round(hi * (stop - start))
        if end - begin < 4:
            continue
        sequence = resample_rows(features[begin:end], technique.samples)
        scores = technique.predict(sequence, phase)

        results.append((phase, {name: round(float(value), 3) for name, value in scores.items()},
                        begin, end))
    return results, score


def route_activity(name):
    n = name.lower().strip().replace("-", "_").replace(" ", "_")
    if "sprint" in n:
        return "sprinting"
    if "endurance" in n or "marathon" in n or n == "running":
        return "endurance"
    if "jog" in n:
        return "jogging"
    return None


# record sensor packets and queue readings for inference
async def capture_node(name, stats):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{RUN_ID}_{name}.csv"
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(receiver.CSV_HEADER)
        file.flush()
        last_flush = time.monotonic()
        while True:
            connected = False
            try:
                async with receiver.connected_node(name, stats) as client:
                    connected = True
                    QUEUE.put_nowait((name, None, None, None))

                    def on_data(_, packet):
                        nonlocal last_flush
                        try:
                            node_us, reading = receiver.parse_packet(packet)
                        except ValueError as ex:
                            stats.invalid += 1
                            print(f"[{name}] Sample skipped: {ex}")
                            return
                        try:
                            stats.update()
                            pi_time, wall_time = time.monotonic(), time.time()
                            writer.writerow([f"{wall_time:.6f}", node_us, *reading])
                            db_imu(name, wall_time, reading)
                            values = np.asarray(reading, dtype=float)

                            values[3:6] = np.rad2deg(values[3:6])


                            if "thigh" in name.lower():
                                sensor_key = "thigh"
                            elif "shin" in name.lower():
                                sensor_key = "shin"
                            else:
                                sensor_key = None

                            if sensor_key is not None:
                                LIVE_STATE[sensor_key] = {
                                    "ax": float(values[0]),
                                    "ay": float(values[1]),
                                    "az": float(values[2]),
                                    "gx": float(values[3]),
                                    "gy": float(values[4]),
                                    "gz": float(values[5]),
                                }


                            QUEUE.put_nowait((name, pi_time, values, wall_time))
                            if pi_time - last_flush > 1:
                                file.flush()
                                last_flush = pi_time
                        except asyncio.QueueFull as ex:
                            print(f"[{name}] Sample skipped: {ex}")

                    stats.state = "waiting for data"
                    await client.start_notify(receiver.CHAR_UUID, on_data)
                    print(f"[{name}] Notifications enabled")
                    while client.is_connected:
                        await asyncio.sleep(.5)
                        file.flush()
                print(f"[{name}] Disconnected")
            except Exception as ex:
                stats.state = "retrying"
                print(f"[{name}] BLE error: {ex!r}")
            if connected:
                try:
                    QUEUE.put_nowait((name, None, None, None))
                except asyncio.QueueFull:
                    pass
            await asyncio.sleep(2)


# classify overlapping windows and route supported technique predictions
async def inference_loop(classifier, classes, mean, std, techniques, jogging,
                         accel_threshold=STILL_ACCEL_THRESHOLD,
                         gyro_threshold=STILL_GYRO_THRESHOLD,
                         jogging_variant="four_phase"):
    buffers = {name: deque(maxlen=1600) for name in NODE_NAMES}
    timeline = SampleTimeline()
    next_end = None
    last_route = None
    last_experiment_at = -float("inf")
    technique_label = f"jogging/{jogging_variant}"
    print("[ML] Waiting for both IMUs")
    while True:
        name, t, values, wall_time = await QUEUE.get()
        if t is None:
            for b in buffers.values():
                b.clear()
            timeline.clear()
            next_end, last_route = None, None
            print("[ML] Sensor buffers reset")
            continue
        buffers[name].append((t, values))
        timeline.record(t, wall_time)
        if not all(buffers.values()):
            continue
        common_start = max(buffers[n][0][0] for n in NODE_NAMES)
        common_end = min(buffers[n][-1][0] for n in NODE_NAMES)
        if next_end is None:
            if common_end - common_start < WINDOW / FS:
                continue
            next_end = common_start + WINDOW / FS
        if common_end < next_end:
            continue
        try:
            x = window_from_buffers(buffers, next_end, WINDOW)
            if is_low_motion(x, accel_threshold, gyro_threshold):
                print("[ACTIVITY] stationary_or_low_motion (heuristic) | Running classification withheld")
                LIVE_STATE["activity"] = "Stationary / low motion"
                LIVE_STATE["confidence"] = 0.0
                LIVE_STATE["probs"] = {
                    "jogging": 0.0,
                    "marathon": 0.0,
                    "sprinting": 0.0,
                }
                LIVE_STATE["gait_phase"] = "Waiting"
                LIVE_STATE["feedback_main"] = "Running classification withheld"
                LIVE_STATE["feedback_sub"] = (
                    "Both sensors are currently below the low-motion thresholds."
                )
                last_route = None
                continue

            x_norm = ((x - mean) / std).astype(np.float32)
            inference_start = time.perf_counter()
            prob = await asyncio.to_thread(
                lambda: classifier(x_norm[None, ...], training=False).numpy().reshape(-1)
            )
            latency_ms = (time.perf_counter() - inference_start) * 1000.0

            index = int(prob.argmax())
            label, score = classes[index], float(prob[index])
            print(f"[ACTIVITY] {label} | Model score (uncalibrated): {score:.1%}")
            prediction_start_wall = timeline.wall_time_at(sample_time(next_end, WINDOW, 0, FS))
            db_prediction(prediction_start_wall, label, score)

            LIVE_STATE["window_start"] = utc_iso(prediction_start_wall)
            LIVE_STATE["window_end"] = utc_iso(timeline.wall_time_at(next_end))

            dashboard_probs = {
                "jogging": 0.0,
                "marathon": 0.0,
                "sprinting": 0.0,
            }
            for class_name, probability in zip(classes, prob):
                mapped = route_activity(class_name)
                if mapped == "jogging":
                    dashboard_probs["jogging"] = float(probability)
                elif mapped == "endurance":
                    dashboard_probs["marathon"] = float(probability)
                elif mapped == "sprinting":
                    dashboard_probs["sprinting"] = float(probability)

            LIVE_STATE["activity"] = str(label)
            LIVE_STATE["confidence"] = score
            LIVE_STATE["probs"] = dashboard_probs
            LIVE_STATE["latency_ms"] = round(latency_ms, 1)


            try:
                kinematics = estimate_uncalibrated_kinematics(x)
                LIVE_STATE["knee_angle"] = round(float(kinematics[-1, 4]), 1)
            except Exception:
                pass

            route = route_activity(label)
            if route != last_route:
                print(f"[TECH] Selected: {route}; loaded={route in techniques}")
                if route not in techniques:
                    print("[TECH] No usable technique model for this activity")
                elif route == "sprinting":
                    print("[TECH] Live inference withheld: calibrated hip/knee stance inputs missing")
                elif route == "endurance":
                    print("[TECH] Live inference withheld: foot acceleration inputs missing")
                elif route == "jogging" and not EXPERIMENTAL_JOGGING:
                    print("[TECH] Jogging experiment disabled; set IAB330_EXPERIMENTAL_JOGGING=1")
                last_route = route
            if (route == "jogging" and EXPERIMENTAL_JOGGING and jogging is not None
                    and "jogging" in techniques and next_end - last_experiment_at >= 2.0):
                length = min(8.0, next_end - common_start - .1)
                count = int(length * FS)
                if count >= 240:
                    recent = window_from_buffers(buffers, next_end, count)
                    try:
                        results, score = await asyncio.to_thread(
                            experimental_jogging_predictions, recent, jogging, techniques["jogging"]
                        )
                        if results:
                            for phase, scores, begin, end in results:
                                print(f"[UNVALIDATED] {phase}; match={score:.3f}; scores={scores}")
                                phase_start_wall = timeline.wall_time_at(
                                    sample_time(next_end, count, begin, FS))
                                phase_end_wall = timeline.wall_time_at(
                                    sample_time(next_end, count, end - 1, FS))
                                db_feedback(phase_start_wall, phase, score, scores, technique_label,
                                            phase_end_wall, prediction_start_wall)

                                LIVE_STATE["feedback_timestamp"] = utc_iso(phase_start_wall)
                                LIVE_STATE["feedback_phase_end"] = utc_iso(phase_end_wall)
                                phase_label = phase.replace("_", " ").title()
                                LIVE_STATE["gait_phase"] = phase_label
                                if scores:
                                    top = max(scores, key=scores.get)
                                    LIVE_STATE["feedback_main"] = top.replace("_", " ").title()
                                    LIVE_STATE["feedback_sub"] = (
                                        f"Experimental {phase_label} technique output; "
                                        f"stride match={float(score):.3f}. This output is unvalidated."
                                    )
                        else:
                            print(f"[TECH] No experimental match (best similarity={score:.3f})")
                    except Exception as ex:
                        print(f"[TECH] Experimental jogging inference failed: {ex}")
                    last_experiment_at = next_end
        except ValueError as ex:
            print(f"[ML] Skipping window: {ex}")
        finally:

            next_end += HOP / FS
            if next_end < common_end - 3:
                next_end = common_end


async def dashboard_writer():
    """write the latest sensor and prediction state for the dashboard"""

    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = FRONTEND_DIR / "live_data.tmp"

    while True:
        try:
            temp_file.write_text(
                json.dumps(LIVE_STATE, allow_nan=False),
                encoding="utf-8",
            )
            temp_file.replace(LIVE_JSON)
        except (OSError, TypeError, ValueError) as ex:
            print(f"[DASHBOARD] Could not write live data: {ex}")


        await asyncio.sleep(0.2)


# start the receivers and inference tasks or run the model check
async def main(check_only=False, accel_threshold=STILL_ACCEL_THRESHOLD,
               gyro_threshold=STILL_GYRO_THRESHOLD, jogging_variant="four_phase",
               technique_csv=None, technique_activity=None, technique_phase=None):
    if technique_csv is not None:
        technique = load_technique_model(ML_DIR, technique_activity, jogging_variant)
        scores = predict_feature_csv(technique_csv, technique, technique_phase)
        print(f"[UNVALIDATED] {technique_activity}/{technique_phase}; scores={scores}")
        return
    classifier, classes, mean, std, techniques, jogging = load_models(jogging_variant)
    if check_only:

        probe = np.zeros((1, WINDOW, len(mean)), dtype=np.float32)
        prediction = classifier(probe, training=False).numpy()
        if prediction.shape != (1, len(classes)) or not np.isfinite(prediction).all():
            raise ValueError("Activity model returned invalid output for the startup check")
        print("[CHECK] Activity model loaded and synthetic inference passed")
        missing = {"jogging", "sprinting", "endurance"} - techniques.keys()
        if missing:
            raise ValueError(f"Technique startup check failed; unavailable: {sorted(missing)}")
        for activity, technique in techniques.items():
            for phase in technique.trained_phases:
                technique.predict(np.tile(technique.mean, (technique.samples, 1)), phase)
            print(f"[CHECK] {activity} preprocessing and synthetic inference passed")
        if jogging is None:
            raise ValueError("Jogging live phase reference is unavailable")
        print(f"[CHECK] Sensor order: {', '.join(NODE_NAMES)}; packet size: 16 bytes")
        print(f"[CHECK] Database logging configured: {bool(DATABASE_URL)}; "
              f"logger present: {DB_LOGGER.is_file()}")
        print("[CHECK] Bluetooth and live sensor timing have not been tested")
        return
    print(f"[IAB330] Live receiver | experimental jogging={EXPERIMENTAL_JOGGING}")
    print("[ML] Running-only model: scores are not validated probabilities of correctness")
    print(f"[ML] Low-motion gate: both sensors below {accel_threshold:g} m/s^2 "
          f"acceleration variation and {gyro_threshold:g} deg/s angular speed")
    db_start()
    stats = {n: receiver.NodeStats() for n in NODE_NAMES}
    await asyncio.gather(
        *(capture_node(n, stats[n]) for n in NODE_NAMES),
        inference_loop(classifier, classes, mean, std, techniques, jogging,
                       accel_threshold, gyro_threshold, jogging_variant),
        receiver.report(stats),
        dashboard_writer(),
    )


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive, finite number")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="Check activity and technique models with synthetic inference without BLE")
    parser.add_argument("--jogging-model", choices=("four_phase", "ground_contact"),
                        default="four_phase", help="Select the jogging checkpoint and preprocessing")
    parser.add_argument("--technique-csv", type=Path,
                        help="Infer from one prepared phase/cycle feature CSV without BLE")
    parser.add_argument("--technique-activity", choices=("jogging", "sprinting", "endurance"))
    parser.add_argument("--technique-phase", choices=(*PHASES, "full_cycle"))
    parser.add_argument("--still-accel-threshold", type=positive_float,
                        default=STILL_ACCEL_THRESHOLD,
                        help="Low-motion acceleration variation limit in m/s^2 (default: 0.5)")
    parser.add_argument("--still-gyro-threshold", type=positive_float,
                        default=STILL_GYRO_THRESHOLD,
                        help="Low-motion angular-speed limit in deg/s (default: 5)")
    args = parser.parse_args()
    if args.technique_csv:
        if args.check or not args.technique_activity or not args.technique_phase:
            parser.error("--technique-csv requires --technique-activity and --technique-phase, "
                         "and cannot be combined with --check")
    elif args.technique_activity or args.technique_phase:
        parser.error("--technique-activity and --technique-phase require --technique-csv")
    try:
        asyncio.run(main(check_only=args.check,
                         accel_threshold=args.still_accel_threshold,
                         gyro_threshold=args.still_gyro_threshold,
                         jogging_variant=args.jogging_model,
                         technique_csv=args.technique_csv,
                         technique_activity=args.technique_activity,
                         technique_phase=args.technique_phase))
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        db_stop()
