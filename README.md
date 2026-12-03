# Plant Species Detection with CNNs

A deep learning project that classifies flower images into five categories using a custom CNN and MobileNetV2 transfer learning.

## Classes

- Daisy
- Dandelion
- Roses
- Sunflowers
- Tulips

## Models

- **Baseline CNN:** A convolutional neural network trained from scratch.
- **MobileNetV2:** A pre-trained model adapted to flower classification through transfer learning and fine-tuning.

## Features

- Image preprocessing and data augmentation.
- Model evaluation using accuracy, a confusion matrix, and a classification report.
- Streamlit interface for uploading an image and viewing the top three predictions.
- Low-confidence warning for uncertain predictions.

## Project Structure

```text
.
├── train_species_lab.py
├── app.py
├── best_plant_species_model.keras
├── species_labels.json
└── requirements.txt
```

## Installation

Use Python 3.12 for compatibility with TensorFlow 2.19.

```bash
pip install -r requirements.txt
```

## Train the Models

```bash
python train_species_lab.py
```

The training script evaluates the models and saves the selected model and class labels.

## Run the Web App

```bash
streamlit run app.py
```

Upload a flower image to see the predicted class, confidence score, and top three predictions.

## Deployment

The app can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/). Push the app files, trained model, labels, and `requirements.txt` to GitHub, then create a Streamlit app pointing to `app.py`.

Set the deployment Python version to **3.12**.

## Requirements

```text
streamlit==1.67.0
tensorflow-cpu==2.19.0
pillow==11.1.0
numpy==2.1.3
```

## Notes

- Keep the validation and test datasets unaugmented.
- The model always predicts one of its five known classes. Predictions on non-flower images may be unreliable.
- Add your actual test accuracy, training time, and confusion-matrix observations here after running the experiments.
