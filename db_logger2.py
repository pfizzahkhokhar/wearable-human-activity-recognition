"""save sensor readings, predictions, and feedback from the database pipe"""

import json
import os
import signal
import sys
import time
from sample_timing import utc_datetime
from db_config import database_url

import psycopg

# prepare inserts for sensor readings and model output
IMU_SQL = ("INSERT INTO imu_sample (session_id, timestamp, "
           "thigh_ax, thigh_ay, thigh_az, thigh_gx, thigh_gy, thigh_gz, "
           "shin_ax, shin_ay, shin_az, shin_gx, shin_gy, shin_gz) "
           "VALUES (" + ", ".join(["%s"] * 14) + ")")
PRED_SQL = ("INSERT INTO ml_prediction (session_id, window_start, activity_type, confidence) "
            "VALUES (%s, %s, %s, %s)")
FEEDBACK_SQL = ("INSERT INTO feedback (session_id, timestamp, recommendation, severity_confidence) "
                "VALUES (%s, %s, %s, %s)")
BATCH_ROWS = 1000
FLUSH_SECONDS = 1.0


def ts(seconds):
    return utc_datetime(seconds)


# open a recording session and consume rows from the parent process
def main():


    signal.signal(signal.SIGINT, signal.SIG_IGN)
    url = database_url()
    participant_id, sampling_rate = sys.argv[1], int(sys.argv[2])
    model_version, session_activity = sys.argv[3], sys.argv[4]

    conn = psycopg.connect(url, options="-c timezone=UTC")
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO running_session (participant_id, start_time, activity_type, "
            "sampling_rate, model_version) VALUES (%s, %s, %s, %s, %s) RETURNING session_id",
            (participant_id, ts(time.time()), session_activity[:20], sampling_rate,
             model_version[:50]),
        )
        session_id = cur.fetchone()[0]
    conn.commit()
    print(f"[DB] Logging to Neon, session_id={session_id}", flush=True)

    imu, pred, feedback = [], [], []

    def pending():
        return len(imu) + len(pred) + len(feedback)

    # write pending rows together and recover from connection errors
    def flush():
        nonlocal conn
        if not pending():
            return
        try:
            with conn.cursor() as cur:
                if imu:
                    cur.executemany(IMU_SQL, imu)
                if pred:
                    cur.executemany(PRED_SQL, pred)
                if feedback:
                    cur.executemany(FEEDBACK_SQL, feedback)
            conn.commit()
        except Exception as ex:
            print(f"[DB] Insert failed, {pending()} rows dropped: {ex!r}", flush=True)
            try:
                conn.close()
            except Exception:
                pass
            try:
                conn = psycopg.connect(url, options="-c timezone=UTC")
            except Exception as ex2:
                print(f"[DB] Reconnect failed: {ex2!r}", flush=True)
        imu.clear()
        pred.clear()
        feedback.clear()

    # flush incoming rows in batches or at regular intervals
    last_flush = time.monotonic()
    for line in sys.stdin:
        try:
            kind, *row = json.loads(line)
            if kind == "imu":
                imu.append((session_id, ts(row[0]), *row[1:13]))
            elif kind == "pred":
                pred.append((session_id, ts(row[0]), row[1], row[2]))
            elif kind == "feedback":
                feedback.append((session_id, ts(row[0]), str(row[1]), row[2]))
            else:
                raise ValueError(f"unknown row type {kind!r}")
        except (ValueError, IndexError, TypeError) as ex:
            print(f"[DB] Bad row skipped: {ex}", flush=True)
            continue
        if pending() >= BATCH_ROWS or time.monotonic() - last_flush >= FLUSH_SECONDS:
            flush()
            last_flush = time.monotonic()
    flush()

    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE running_session SET end_time = %s WHERE session_id = %s",
                        (ts(time.time()), session_id))
        conn.commit()
        conn.close()
        print("[DB] Session closed", flush=True)
    except Exception as ex:
        print(f"[DB] Could not close session: {ex!r}", flush=True)


if __name__ == "__main__":
    main()
