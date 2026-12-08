# Blood Vessel Segmentation using Deep Learning

Retinal blood vessel segmentation using an encoder-decoder CNN that combines a ResNet50 feature encoder with a U-Net-style decoder.

## Resume-reported results
The resume lists **0.80 training Dice** and **0.73 validation Dice**. These are reported project figures, not results freshly reproduced by this repository yet. Run the training pipeline on the intended dataset and record the new metrics before treating them as reproducible benchmark results.

## Workflow
1. Prepare retinal fundus images and binary vessel masks.
2. Load and resize paired images and masks.
3. Normalize image pixels and binarize masks.
4. Extract multi-scale features using ResNet50.
5. Reconstruct a vessel probability map using U-Net-style skip connections.
6. Train with binary cross-entropy plus Dice loss.
7. Evaluate using Dice coefficient and save predictions.

## Dataset layout
This repository does not include medical images. Arrange a dataset you are permitted to use as:
```
data/
  train/
    images/
    masks/
  val/
    images/
    masks/
```
Each image must have a corresponding mask with the same filename. Masks should represent vessel pixels as white (or nonzero) and background as black.

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
```

## Train
```bash
python src/train.py --data data --epochs 30 --batch-size 4
```

## Predict
```bash
python src/predict.py --image path/to/fundus_image.png --output prediction.png
```

## Notes
- The default encoder uses ResNet50 ImageNet weights; first execution may download weights.
- Use a dataset-specific split and avoid leakage between training and validation sets.
- This is a research/educational image-segmentation project, not a clinical diagnostic tool.
- No new accuracy or Dice score is claimed until training is run on a documented dataset.

## Technologies
Python, TensorFlow/Keras, OpenCV, NumPy.

## License
MIT
