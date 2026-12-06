# Recycling Sorter: transfer learning on 400 photos

**Live demo:** https://huggingface.co/spaces/RupeshReddy672/recycling-sorter

Point a phone at household waste and the app says which bin it belongs in (cardboard, glass, metal, paper or plastic), with a Grad-CAM heatmap showing where the model looked.

![App](images/app_screenshot.png)

## The question

With only a few hundred photos, how much does a model pretrained on ImageNet beat training from scratch, and how many photos per class do you actually need?

## Data

- **400 phone photos** from [TrashNet](https://github.com/garythung/trashnet) (Gary Thung and Mindy Yang, Stanford CS 229), 80 per class, sampled with a fixed seed by `scripts/make_sample.py`. Every photo shows one item on a white poster board.
- Split once, stratified, saved to `data/splits.csv`: **240 train / 80 validation / 80 test**.
- **100 photos I took at home** (20 per class): a real-world test set, never used for training or model selection.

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

| Approach | Weights trained | Val accuracy | Train time (2-core CPU) |
| --- | --- | --- | --- |
| Small CNN from scratch | 1.17 M | 56.2% | 14.6 min |
| EfficientNet-B0, fully fine-tuned (discriminative learning rates) | 4.01 M | 71.2% | 4.1 min |
| **EfficientNet-B0 frozen + logistic regression** | 6,405 | **90.0%** | 4 s |

![Learning curves](images/learning_curves.png)

With 48 photos per class, fine-tuning 4 million weights overfits (95% train vs 71% validation). Freezing the backbone and training only a linear classifier on its embeddings wins by 19 points. The logistic regression is then folded into the network's final `nn.Linear` layer, so the deployed model is a single PyTorch network.

### How many photos do you need?

![Photos needed](images/photos_needed.png)

Five photos per class with a pretrained backbone (71.5%) beat 48 per class from scratch (56.2%). Accuracy is still rising at 48.

### Test set (used once)

**85.0% (68 of 80).** Recall: cardboard 100%, metal 93.8%, paper 93.8%, plastic 75.0%, glass 62.5%.

![Confusion matrix](images/confusion_matrix.png)

Glass is the hard class: clear jars get called plastic and dark bottles with metal caps get called metal. Clear plastic on a white background is sometimes called paper.

![Mistakes](images/mistakes.png)

### Where the model looks (Grad-CAM)

![Grad-CAM](images/gradcam.png)

On correct predictions the heat sits on the object. On a clear jar misclassified as plastic, it sits on the red lid.

### My own photos (real-world test)

| | Accuracy |
| --- | --- |
| TrashNet test set | 85.0% |
| My 100 photos | _fill in_ |
| Other half of my photos, after adding 50 of them to training | _fill in_ |

## What did not work

- Full fine-tuning, even with lower learning rates, milder augmentation, 30 epochs, frozen batch norm, or LP-FT (initialize from the linear probe, then fine-tune): 74% to 89% validation, never above the frozen model's 90%.
- Training the frozen model's head with AdamW and augmentation for 15 to 40 epochs reached 79% to 82%; logistic regression on precomputed embeddings did better in seconds.

## How to run

```bash
pip install -r requirements-notebook.txt
python scripts/make_sample.py ~/Downloads/trashnet/dataset-resized --per-class 80
# put your own photos in data/my_photos/<class>/
jupyter notebook recycling_sorter.ipynb   # Restart and Run All
python app.py                             # http://127.0.0.1:7860
pytest tests                              # 6 tests
```

## Project structure

```
src/data.py        photo scanning, saved split, transforms, Dataset
src/model.py       small CNN, pretrained timm models, embeddings
src/engine.py      training loop (AdamW, one-cycle, label smoothing, best epoch)
src/gradcam.py     Grad-CAM with forward and backward hooks
src/inference.py   load the bundle, classify, explain (used by the app)
app.py             Gradio app
tests/             6 pytest tests
```

## Next steps

- Take more photos on everyday backgrounds; add them to training (seconds with a frozen backbone).
- Add an "other / not recyclable" class so the app can say no.
- Try fine-tuning again once there are several hundred photos per class.

Built with PyTorch 2.15, timm 1.0, scikit-learn 1.9 and Gradio 6. TrashNet is MIT-licensed; please cite the [TrashNet repository](https://github.com/garythung/trashnet) if you use it.
