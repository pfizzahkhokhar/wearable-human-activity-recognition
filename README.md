# Wearable Human Activity Recognition

IAB330 Applied IoT Project | Queensland University of Technology | 2026

A group engineering project exploring running activity recognition and technique feedback using two wearable inertial sensors, a Raspberry Pi edge gateway, machine learning and a browser dashboard.

## Dashboard preview

![Dashboard preview with synthetic example readings](screenshots/dashboard.png)

Open `demo/index.html` in a browser for an interactive portfolio demonstration. Its readings and scores are synthetic examples, not measurements or live model inference. The original dashboard remains in `frontend/`.

## System architecture

```mermaid
flowchart TD
  A[Arduino Nano 33 IoT thigh sensor] -->|BLE| C[Raspberry Pi edge gateway]
  B[Arduino Nano 33 IoT shin sensor] -->|BLE| C
  C --> D[IMU packet decoding and filtering]
  D --> E[Activity classification and technique models]
  E --> F[Local JSON state]
  F --> G[Browser dashboard]
  C --> H[Optional PostgreSQL logger]
  E --> H
```

The configured classifier uses 12 sensor channels, 80 Hz sampling, a 160-sample window and an 80-sample hop. The backend includes a fourth-order 15 Hz low-pass Butterworth filter and a 16-byte BLE packet decoder. The JSON writer and browser poll run at configured intervals of 200 ms and 500 ms respectively; these are not measured end-to-end latency.

## My contribution

Pfizzah Khokhar: frontend dashboard development and integration with the team's backend data interface, including visualisation of activity classification, model scores, thigh and shin IMU readings and technique feedback. I also contributed to discussions about the edge processing pipeline and system integration.

The BLE receiver, models, database logger and other backend components are collective group work, not claimed as my individual implementation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py` | Live data acquisition, inference and dashboard state |
| `arduino/` | Python BLE receiver and binary packet decoder (not microcontroller firmware) |
| `technique_models.py` | Technique model loading and inference |
| `sample_timing.py` | Sample timestamp utilities |
| `ML/` | Original team model artifacts and preprocessing references |
| `db_config.py`, `db_logger2.py` | Optional PostgreSQL configuration and logger |
| `frontend/` | Original HTML/CSS/JavaScript dashboard |
| `demo/` | Added standalone synthetic-data dashboard preview |

## Running the project

Use a Python environment compatible with the dependencies in `requirements.txt` (including TensorFlow). On a compatible Linux computer or Raspberry Pi:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --check
```

The original `--check` option is designed to exercise model loading and synthetic inference without Bluetooth hardware. It does not establish model accuracy or validate live timing. This portfolio packaging has not been tested against physical hardware or the database.

For live mode, the two compatible BLE sensors must advertise the names and packet format defined in `arduino/imu_protocol.py`. Arduino firmware sketches were not included in the supplied archive. Start `python main.py`, then in a second terminal run:

```sh
python3 -m http.server 8000 --directory frontend
```

Open `http://localhost:8000/IAB330_HAR_Dashboard_Demo_Mode.html`.

Database logging is disabled unless `IAB330_DATABASE_URL` is set in the environment. Use only a database you are authorised to access, with the required schema already provisioned. Set `IAB330_PARTICIPANT_ID` to an authorised pseudonymous participant identifier if logging is enabled. Do not commit secrets or recorded participant data. The database schema migration is not included.

## Limitations and credits

The original model metadata identifies limitations in technique validation and sensor synchronisation. This is an educational prototype, not a validated medical or coaching tool. No live accuracy, reliability or latency claims are made here.

Developed collectively by the IAB330 project group at QUT. The public portfolio packaging removes the original hard-coded database connection and adds the synthetic demo and documentation. Model metadata includes references to external datasets, including Zandbergen et al. marathon data. Publication of model artifacts and data-derived reference files is subject to the relevant dataset permissions and university requirements; no new licence is granted by this README.
