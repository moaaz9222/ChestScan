# Model Checkpoints

ChestScan automatically loads the upgraded **Heterogeneous Dual-Backbone Ensemble** when both checkpoints are present in `models/`, with graceful fallback to the baseline ResNet50 model:

| Checkpoint File | Architecture | Input Size | Full Held-Out Test (`n=3,175`) | Training Notebook |
|---|---|---:|---|---|
| `best_convnextv2_base.pth` | ConvNeXtV2-Base (`fcmae_ft_in22k_in1k_384`) | 288×288 + CLAHE | 96.13% Acc / 96.61% Macro F1 | [`03_Ensemble_ConvNeXtV2_DenseNet201.ipynb`](../notebooks/03_Ensemble_ConvNeXtV2_DenseNet201.ipynb) |
| `best_densenet201.pth` | DenseNet201 | 288×288 + CLAHE | 95.94% Acc / 96.54% Macro F1 | [`03_Ensemble_ConvNeXtV2_DenseNet201.ipynb`](../notebooks/03_Ensemble_ConvNeXtV2_DenseNet201.ipynb) |
| **Calibrated Ensemble (0.40 + 0.60)** | **ConvNeXtV2-Base + DenseNet201 + TTA** | **288×288 + CLAHE** | **96.13% Acc / 96.63% Macro F1 / 92.13% Lung_Opacity Rec** | [`03_Ensemble_ConvNeXtV2_DenseNet201.ipynb`](../notebooks/03_Ensemble_ConvNeXtV2_DenseNet201.ipynb) |
| `best_resnet50.pth` *(baseline)* | ResNet50 (`layer4+fc`) | 224×224 | 93.83% Acc / 94.40% Macro F1 | [`01_CNN_EDA_and_Training.ipynb`](../notebooks/01_CNN_EDA_and_Training.ipynb) |

> Binary `.pth` checkpoints are ignored by Git (`models/*.pth`) due to GitHub's 100 MB file limit. Reproduce them directly on free Google Colab T4 GPU using the notebooks above.
