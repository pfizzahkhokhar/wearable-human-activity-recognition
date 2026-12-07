"""load technique models for prepared kinematic feature sequences"""

import csv
import json
from dataclasses import dataclass

import numpy as np
import tensorflow as tf


# validate and normalize feature sequences before prediction
@dataclass
class TechniqueModel:
    model: object
    feature_names: list
    output_names: list
    mean: np.ndarray
    std: np.ndarray
    samples: int
    phase_order: list
    trained_phases: list

    def predict(self, sequence, phase):
        if phase not in self.trained_phases:
            raise ValueError(f"Unsupported phase {phase!r}; supported: {self.trained_phases}")
        sequence = np.asarray(sequence, dtype=np.float32)
        if (sequence.ndim != 2 or sequence.shape != (self.samples, len(self.feature_names))
                or not np.isfinite(sequence).all()):
            raise ValueError(
                f"Expected finite ({self.samples}, {len(self.feature_names)}) features "
                f"in order {self.feature_names}; got {sequence.shape}"
            )
        batch = ((sequence - self.mean) / self.std)[None, ...]
        inputs = batch
        if self.phase_order:
            onehot = np.zeros((1, len(self.phase_order)), dtype=np.float32)
            onehot[0, self.phase_order.index(phase)] = 1
            inputs = [batch, onehot]
        scores = np.asarray(self.model(inputs, training=False))
        if scores.shape != (1, len(self.output_names)) or not np.isfinite(scores).all():
            raise ValueError("Technique model returned invalid scores")
        return dict(zip(self.output_names, map(float, scores[0])))


# match each checkpoint with its metadata and preprocessing
def load_technique_model(root, activity, jogging_variant="four_phase"):
    directory = root / activity

    def metadata(name):
        return json.loads((directory / name).read_text())

    phase_order = []
    if activity == "jogging":
        base = metadata("metadata.json")
        features = base["feature_names"]
        if jogging_variant == "four_phase":
            meta = metadata("multiphase_metadata.json")
            checkpoint = "jogging_four_phase_experimental_model.keras"
            prefix = "multiphase_"
            outputs = meta["output_order"]
            phases = meta["trained_phases"]
        elif jogging_variant == "ground_contact":
            meta = base
            checkpoint = "jogging_ground_contact_model.keras"
            prefix = ""
            outputs = meta["output_names"]
            phases = [meta["trained_phase"]]
        else:
            raise ValueError(f"Unknown jogging variant: {jogging_variant}")
        samples, channels = meta["input_shape"]
        if channels != len(features):
            raise ValueError("Jogging feature metadata does not match input shape")
        phase_order = meta["phase_order"]
    elif activity == "sprinting":
        meta = metadata("label_thresholds.json")
        capabilities = metadata("sprint_phase_capabilities.json")
        features, outputs = meta["feature_columns"], meta["correction_names"]
        phase_order = meta["phase_order"]
        phases = capabilities["trained_phases"]
        samples, prefix = 50, ""
        checkpoint = "sprint_ground_contact_technique_model.keras"
        if features != capabilities["reference_feature_names"]:
            raise ValueError("Sprint feature metadata differs from its reference")
    elif activity == "endurance":
        meta = metadata("training_metadata.json")
        features, outputs = meta["feature_names"], meta["target_names"]
        samples, phases = meta["cycle_samples"], ["full_cycle"]
        checkpoint = "endurance_knee_reference_model.keras"
    else:
        raise ValueError(f"No technique model for {activity!r}")

    if activity == "endurance":
        with np.load(directory / "preprocessing_reference.npz", allow_pickle=False) as data:
            mean, std = data["feature_mean"], data["feature_std"]
    else:
        mean = np.load(directory / f"{prefix}feature_mean.npy", allow_pickle=False)
        std = np.load(directory / f"{prefix}feature_std.npy", allow_pickle=False)
    mean = mean.reshape(len(features)).astype(np.float32)
    std = std.reshape(len(features)).astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid technique normalization artifacts")
    model = tf.keras.models.load_model(directory / checkpoint, compile=False)
    sequence_shape = (None, samples, len(features))
    expected = [sequence_shape, (None, len(phase_order))] if phase_order else sequence_shape
    if model.input_shape != expected or model.output_shape != (None, len(outputs)):
        raise ValueError(f"{checkpoint}: model shapes do not match metadata")
    if phase_order and not set(phases).issubset(phase_order):
        raise ValueError("Trained phases do not match phase input order")
    return TechniqueModel(model, features, outputs, mean, std, samples, phase_order, phases)


# load prepared feature columns in the order expected by the model
def predict_feature_csv(path, technique, phase):
    """read one segmented phase or cycle using named physical feature columns"""
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        missing = set(technique.feature_names) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing technique feature columns: {sorted(missing)}")
        sequence = [[float(row[name]) for name in technique.feature_names] for row in reader]
    return technique.predict(sequence, phase)
