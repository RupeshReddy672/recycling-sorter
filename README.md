# Recycling Sorter: transfer learning on 400 photos

**Live demo:** https://recycling-sorter-rr672.streamlit.app

Point a phone at household waste and the app says which bin it belongs in (cardboard, glass, metal, paper or plastic), with a Grad-CAM heatmap showing where the model looked.

![The live app classifying a glass bottle, with its Grad-CAM heatmap](images/app_screenshot.png)

## The question

With only a few hundred photos, how much does a model pretrained on ImageNet beat training from scratch, and how many photos per class do you actually need?

## Data

- **400 phone photos** from [TrashNet](https://github.com/garythung/trashnet) (Gary Thung and Mindy Yang, Stanford CS 229), 80 per class, sampled with a fixed seed by `scripts/make_sample.py`. Every photo shows one item on a white poster board.
- Split once, stratified, saved to `data/splits.csv`: **240 train / 80 validation / 80 test**.
- **100 real-world photos** from [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) (Single, Iranmanesh and Raad, 2023; CC BY-NC-SA 4.0), 20 per class, sampled by `scripts/make_real_world_sample.py`: waste on a landfill's concrete floor. A separate test set, never used for training or model selection.

![Sample photos](images/sample_photos.png)

## Results

### Picking a backbone (linear probe on frozen embeddings, validation set)

| Backbone | Parameters | Val accuracy |
| --- | --- | --- |
| ResNet-18 (`resnet18.a1_in1k`) | 11.2 M | 76.2% |
| MobileNetV3-Large | 4.2 M | 87.5% |
| **EfficientNet-B0** (`efficientnet_b0.ra_in1k`) | 4.0 M | **90.0%** |

The largest model transferred worst. Measure; do not assume.

### Three approaches (validation set)

| Approach | Weights trained | Val accuracy | Train time (Apple GPU, MPS) |
| --- | --- | --- | --- |
| Small CNN from scratch | 1.17 M | 55.0% | 1.3 min |
| EfficientNet-B0, fully fine-tuned (discriminative learning rates) | 4.01 M | 73.8% | 0.9 min |
| **EfficientNet-B0 frozen + logistic regression** | 6,405 | **90.0%** | seconds |

![Learning curves](images/learning_curves.png)

With 48 photos per class, fine-tuning 4 million weights overfits (95% train vs 74% validation). Freezing the backbone and training only a linear classifier on its embeddings wins by 16 points. The logistic regression is then folded into the network's final `nn.Linear` layer, so the deployed model is a single PyTorch network.

### How many photos do you need?

![Photos needed](images/photos_needed.png)

Five photos per class with a pretrained backbone (71.8%) beat 48 per class from scratch (55.0%). Accuracy is still rising at 48.

### Test set (used once)

**85.0% (68 of 80).** Recall: cardboard 100%, metal 93.8%, paper 93.8%, plastic 75.0%, glass 62.5%.

![Confusion matrix](images/confusion_matrix.png)

Glass is the hard class: clear jars get called plastic and dark bottles with metal caps get called metal. Clear plastic on a white background is sometimes called paper.

![Mistakes](images/mistakes.png)

### Where the model looks (Grad-CAM)

![Grad-CAM](images/gradcam.png)

On correct predictions the heat sits on the object. On a clear jar misclassified as plastic, it sits on the red lid.

### Real-world test (RealWaste landfill photos)

| Test set | Accuracy |
| --- | --- |
| TrashNet test set (white poster board) | 85.0% |
| RealWaste photos (landfill concrete floor) | **48.0%** |
| Other half of RealWaste, after adding 50 RealWaste photos to training | 54.0% -> **76.0%** |

![Real-world confusion matrix](images/confusion_real_world.png)

The model loses 37 points outside its training conditions. Paper holds up (90%) and metal partly (70%), but cardboard (15%), glass (20%) and plastic (45%) collapse; most errors become "paper". Crushed, dirty items on concrete look nothing like clean items on white. Because the backbone is frozen, adding 50 landfill photos to training took seconds and lifted accuracy on the other 50 from 54% to 76%, while TrashNet validation stayed at 90%. Collecting data from the real setting matters more than model tuning.

## Deployment

The live app is `streamlit_app.py` on Streamlit Community Cloud, with CPU-only PyTorch from `requirements.txt`. The model is a single 8.2 MB file: EfficientNet-B0 with the logistic regression folded into its final `nn.Linear`, stored in float16. The app reuses `eval_transform` from training, so preprocessing in production is identical to evaluation. A Gradio version (`app.py`) is included for Hugging Face Spaces, which was not used because free accounts currently get no CPU quota there. A test runs the app code with matplotlib and scikit-learn blocked, to catch missing deployment dependencies.

## What did not work

- Full fine-tuning, even with lower learning rates, milder augmentation, 30 epochs, frozen batch norm, or LP-FT (initialize from the linear probe, then fine-tune): 74% to 89% validation, never above the frozen model's 90%.
- Training the frozen model's head with AdamW and augmentation for 15 to 40 epochs reached 79% to 82%; logistic regression on precomputed embeddings did better in seconds.

## How to run

```bash
pip install -r requirements-notebook.txt
python scripts/make_sample.py ~/Downloads/trashnet/dataset-resized --per-class 80
python scripts/make_real_world_sample.py ~/Downloads/realwaste/RealWaste --per-class 20
jupyter notebook recycling_sorter.ipynb   # Restart and Run All
streamlit run streamlit_app.py            # http://localhost:8501 (the deployed version)
python app.py                             # Gradio version, http://127.0.0.1:7860
pytest tests                              # 8 tests
```

## Project structure

```
src/data.py        photo scanning, saved split, transforms, Dataset
src/model.py       small CNN, pretrained timm models, embeddings
src/engine.py      training loop (AdamW, one-cycle, label smoothing, best epoch)
src/gradcam.py     Grad-CAM with forward and backward hooks
src/inference.py   load the bundle, classify, explain (used by the app)
streamlit_app.py   Streamlit app (deployed on Streamlit Community Cloud)
app.py             Gradio version of the same app
tests/             8 pytest tests
```

## Next steps

- Train on TrashNet and RealWaste together, and test on photos from a third place (my own kitchen).
- Add an "other / not recyclable" class so the app can say no.
- Try fine-tuning again once there are several hundred photos per class.

Built with PyTorch 2.15, timm 1.0, scikit-learn 1.9, Streamlit and Gradio. TrashNet is MIT-licensed ([repository](https://github.com/garythung/trashnet)). RealWaste is CC BY-NC-SA 4.0: S. Single, S. Iranmanesh and R. Raad, "RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning", *Information* 14(12), 633, 2023.
