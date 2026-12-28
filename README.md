# Vehicle damage classification from photos

This model looks at a photo of a damaged car and sorts it into one of 8 damage classes. It uses transfer learning, because the dataset is small.

**Result:** 88.7% accuracy on 318 validation photos.

| Metric, best epoch (17 of 20) | Value |
|---|---|
| Validation accuracy | 88.7% |
| Validation loss | 0.379 |
| Training accuracy | 90.1% |

The training and validation scores are close, so there is little sign of overfitting.

## How it works

- **Data:** [Car Damage Assessment](https://www.kaggle.com/datasets/hamzamanssor/car-damage-assessment) from Kaggle, with 1,276 training photos and 318 validation photos.
- **Model:** EfficientNetB0 trained on ImageNet, with its layers frozen. Only a new final layer for the 8 classes is trained.
- **Augmentation:** small rotations, shifts, zooms and horizontal flips on the training photos only.
- **Training:** up to 20 epochs. The notebook keeps the weights with the best validation accuracy.

## Limits

- The same 318 photos were used to choose the best epoch and to report the score. A separate test set would probably give a slightly lower number.
- With 318 photos, the 95% interval on the accuracy is about 85% to 92%.
- Accuracy hides differences between classes. Scores for each class are the next step.
- The horizontal flip can confuse classes if they name the left or right side of the car.

## Run it

Open `Salvage_Vehicle_Damage_Classification(CNN).ipynb` in Google Colab with a GPU. The notebook downloads the photos. To test your own photo, save it as `test_crash.jpg`.
