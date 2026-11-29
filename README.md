# Pet Adoption Speed Prediction

Predicting **how quickly a shelter pet will be adopted** using the [PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) dataset. The task is 5-class classification of `AdoptionSpeed`, from adopted on the same day (0) to not adopted after 100 days (4). The project compares a model on **tabular data** with a model on **pet photos**.

## What's inside

`pet_adoption.ipynb` (runs on Google Colab with a GPU):

1. **Exploratory analysis**: class imbalance in `AdoptionSpeed`, age vs. adoption speed (older pets are adopted more slowly), photo statistics (2.37 photos per pet on average, 96% of pets have at least one photo), and statistical moments of the numeric features.
2. **Tabular model (PyTorch)**: missing-value imputation, one-hot encoding of categorical features, scaling, and a stratified train/val/test split. The network is an MLP (256 → 128 → 64 → 5) with dropout and **class-weighted cross-entropy** to counter the imbalance.
3. **Image model (TensorFlow/Keras)**: a **shared-weight CNN** encodes up to three photos per pet (128×128). The embeddings are combined and classified, with checkpointing on validation accuracy.
4. **Evaluation**: accuracy, a per-class classification report, and a comparison of the two approaches.

`docs/report.pdf` is the written report with the data analysis and conclusions.

## Results

On a 2,000-sample subset (fixed seed), the image model reaches **31% test accuracy** across 5 classes (chance level is about 20%). It does best on the "slow" classes (2 and 4). The middle classes are hard to tell apart from a single snapshot, which matches what other approaches to this dataset report. Combining the tabular and image signals in one multimodal model is the natural next step.

## Tech stack

Python · PyTorch · TensorFlow/Keras · pandas · scikit-learn · seaborn/matplotlib · Google Colab

## Running

The dataset is not included. Download it from Kaggle and point `DATA_DIR` in the notebook to the folder that contains `train.csv` and `train_images/`.

---

Project for the *Deep Learning* course at the School of Computing (RAF), Belgrade.
