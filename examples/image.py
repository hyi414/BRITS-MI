"""Predict fibrosis stage from masked laboratory histories and ultrasound images."""

import numpy as np
from sklearn.model_selection import train_test_split

from brits_mi.image_fusion import BRITSMIImage, ImageFusionConfig, image_inputs
from longitudinal_sim.config import ExperimentConfig
from longitudinal_sim.data import generate_dataset


def main():
    d = generate_dataset(
        ExperimentConfig(
            n_subjects=150,
            seed=217,
            n_classes=3,
            dgp_profile="paper_britsadv_img065_altus",
            image_size=24,
        )
    )
    train, test = train_test_split(
        np.arange(len(d.labels)), stratify=d.labels, random_state=218
    )
    model = BRITSMIImage(ImageFusionConfig(seed=219, cell_trees=20, fusion_trees=20))
    model.fit(*image_inputs(d, train), d.labels[train])
    query = image_inputs(d, test)
    completed = model.complete(*query)
    print("Imputed biomarker array:", completed.shape)
    print("F0-F1, F2, F3-F4 probabilities:", model.predict_proba(*query)[0])


if __name__ == "__main__":
    main()
