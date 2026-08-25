# SAFC-Net

PyTorch reference implementation of **SAFC-Net: Structure-Aware Frequency
Coordination Network for Medical Image Segmentation**.

SAFC-Net uses a progressive structure map to guide pixel-wise coordination of
low-frequency regional information and high-frequency boundary details during
decoding.

## Current release

This repository currently provides the network architecture and auxiliary
outputs described in the manuscript. The training and dataset preprocessing
pipelines are not included in this release.

## Requirements

- Python 3.9 or later
- PyTorch 2.0 or later

Install the dependency with:

```bash
pip install -r requirements.txt
```

## Usage

```python
import torch

from safc_net import SAFCNet

model = SAFCNet(
    in_channels=3,
    num_classes=1,
    base_channels=32,
    return_aux=True,
)

x = torch.randn(1, 3, 256, 256)
outputs = model(x)

print(outputs["logits"].shape)  # (1, 1, 256, 256)
```

For grayscale inputs, set `in_channels=1`. For ACDC, set `num_classes=4`.
When `return_aux=False`, the model returns only the segmentation logits.

Run the built-in shape check with:

```bash
python safc_net.py
```

With the reported configuration (`base_channels=32`), the model contains
approximately 14.90 million trainable parameters.

