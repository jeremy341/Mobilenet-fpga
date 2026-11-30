# MobileNetV1 vs. MobileNetV2

I implemented MobileNetV1 and MobileNetV2 in Keras to see what changes when two small classifiers are trained the same way and converted to full-integer INT8. Despite the repository name, this project does not implement or measure an FPGA design.

Both models use CIFAR-10, with 45,000 training images, 5,000 validation images and 10,000 test images. The input is resized to 128 × 128, and the width multiplier is 0.5, including the 16-filter stem. [V1 and V2 are defined in code](src/models.py): V1 uses depthwise and pointwise convolutions; V2 uses inverted residual blocks with linear bottlenecks.

## What the corrected run found

| Metric | V1 Float32 | V1 INT8 | V2 Float32 | V2 INT8 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 test accuracy | 76.72% | 76.35% | 77.93% | 77.94% |
| TFLite file size | 3.29 MB | 986 KB | 2.35 MB | 845 KB |
| Parameters in the training architecture | 834,666 | 834,666 | 604,234 | 604,234 |

V1 lost 0.37 percentage points after conversion. V2’s 0.01-point increase is the difference of one image out of 10,000, not evidence that INT8 improves accuracy. V2 had fewer parameters and the smaller INT8 file in this run. Both histories show overfitting: training accuracy approached 100% while validation accuracy stopped improving. The recorded training environment was a Kaggle GPU notebook; its exact Python and TensorFlow versions were not retained.

Both quantized files have INT8 inputs and outputs. Bias and accumulator arithmetic use INT32. For exact tensor counts and file sizes, see the [comparison](results/comparison.md), [Netron inspection](results/netron_inspection.md), [tensor metadata](results/tflite_inspection.json) and [accumulator calculation](results/bit_width_analysis.md).

## Reproduce or inspect

Python 3.12 is recommended. From the repository root:

```bash
uv sync
uv run python check_dataset.py
uv run python src/train_v1.py
uv run python src/train_v2.py
uv run python src/quantize.py
uv run python src/evaluate.py
```

The dataset check may download CIFAR-10. Training writes the two local Keras checkpoints needed by quantization and the full evaluation script. All four Float32 and INT8 TFLite exports are already in [models/](models/), so you can inspect them in Netron without retraining. The [tests](tests/) check model shapes and the expected artifact locations:

```bash
uv run python -m unittest discover -s tests
```

[Project specification](PROJECT_AIMS.md) · [Experiment notes](NOTES.md) · [Presentation guide in German](PRESENTATION_GUIDE_DE.md) · [MIT license](LICENSE)
