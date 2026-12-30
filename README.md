# MiniSOC

Model definitions and five-fold validation splits for estimating soil organic carbon from visible and near-infrared spectra.

| File | Contents |
| --- | --- |
| `models.py` | MiniSOC, a six-block 1D CNN, partial least squares regression (PLSR) and a random forest |
| `splits.py` | Random and spatial splits, including the validation rows used for early stopping |

## Setup

From the repository directory, install the Python dependencies.

```bash
python -m pip install numpy scikit-learn threadpoolctl torch
```

Obtain the [LUCAS 2009 topsoil data](https://esdac.jrc.ec.europa.eu/content/lucas-2009-topsoil-data) from the European Soil Data Centre (ESDAC) under its data access terms. Align the spectra, organic carbon measurements (g/kg) and coordinates by sampling point. Keep the same row order in all three arrays.

## Generate splits

Save the projected coordinates as `xy.npy`, an N × 2 NumPy array of easting and northing in metres (EPSG:3035). Use a fresh output filename for each command.

```bash
python splits.py xy.npy random5 random5.npz
python splits.py xy.npy spatial5 spatial5.npz
```

Random folds use shuffled rows. Spatial folds use k-means on standardized coordinates with ten initializations. Both use seed 42. The stopping set samples individual rows for random validation and whole 100 km grid cells for spatial validation.

Each archive contains four zero-based row index arrays per fold, numbered 0 through 4. For fold 0, use `inner_0` and `stop_0` to choose the training duration, refit on `train_0`, then evaluate on `test_0`.

## Use the models

Prepare `spectra.npy` as an N × 4,200 array on the 400–2,499.5 nm grid at 0.5 nm intervals. Save organic carbon measurements as a one-dimensional array in `soc.npy`.

| Wavelength range | Python slice | Input width |
| --- | --- | ---: |
| 400–1,000 nm | `spectra[:, :1201]` | 1,201 |
| 640–1,050 nm | `spectra[:, 480:1301]` | 821 |

This example runs a forward pass on the first eight training spectra using newly initialized models.

```python
import numpy as np
import torch
from models import MiniSOC, CNNBaseline

spectra = np.load("spectra.npy", mmap_mode="r")
window = spectra[:, 480:1301]
with np.load("spatial5.npz") as split:
    rows = split["inner_0"][:8]

batch = torch.tensor(window[rows], dtype=torch.float32)
for model in (MiniSOC(821), CNNBaseline(821)):
    model.eval()
    with torch.no_grad():
        output = model(batch).reshape(-1)
    print(type(model).__name__, output.shape)
```

For the wider window, use 1,201 input bands in both constructors. The CNN also accepts the full 4,200-band spectrum. Its architecture follows [Ke et al. (2024)](https://doi.org/10.1016/j.geoderma.2024.117006).

For PLSR, pass the outer fold labels and the test fold index. The function chooses the component count using the remaining folds and returns predictions in test-row order.

```python
from models import pls, forest
from splits import partitions

xy = np.load("xy.npy")
y = np.load("soc.npy")
folds = partitions(xy, "spatial5")
k = 0
predictions, components = pls(window, y, folds, k)

wide = spectra[:, :1201]
rf = forest(seed=42 + k)
rf.fit(wide[folds != k], y[folds != k])
rf_predictions = rf.predict(wide[folds == k])
```
