# Steel Grain-Size Estimation

I built a prototype that segments steel micrographs with a U-Net and estimates the ASTM E112 grain-size number $G$ from the connected grain interiors. The network predicts a foreground probability for every pixel; the counting step thresholds it, cleans it with a morphological opening, labels the connected regions and converts their number per unit area into $G$.

With the saved weights in this repository, the default image gives 17 regions and $G$ = 7.07, the same as the archived result.

![Reproduced inference for two tiles: micrograph, dataset mask, network prediction and the mask after opening](docs/images/reproduced-inference.png)

*Reproduced inference for tiles RG1_1_1 (top) and RG35_3_2 (bottom). White marks grain interiors; the rightmost column is the mask used for counting.*

## Data

The model was trained on the 480 micrograph and mask pairs of the **Real Grains** set in Peter Warren's Kaggle dataset [Artificial Grains and Real Grains](https://www.kaggle.com/datasets/peterwarren/voronoi-artificial-grains-gen): optical micrographs of additively manufactured 316L stainless steel at 500×, with manually segmented masks (white grain interiors, black boundaries). The dataset is described in Warren et al., [Grain and Grain Boundary Segmentation using Machine Learning with Real and Generated Datasets](https://arxiv.org/abs/2307.05911) (2023). The images are not redistributed here.

To run the code, download the dataset and put the two folders here:

```
steel_data/
├── images/   RG1_1_1.jpg ... RG40_3_4.jpg   (480 micrographs, 400 × 400 px)
└── masks/    the matching masks, in the same sorted order
```

The loader sorts each folder and pairs files by position, so the masks must sort in the same order as the images. The names form 40 groups of 12 tiles.

## Method

- **Preparation.** Images and masks are read in grayscale and resized from 400 × 400 to 256 × 256 pixels; masks use nearest-neighbor interpolation and a 0.5 threshold.
- **Network.** A U-Net with three downsampling and three upsampling stages and skip connections at matching resolutions returns one logit per pixel.
- **Training.** 384 pairs for training and 96 held back, 15 epochs, batches of four, binary cross-entropy with logits and Adam with a learning rate of 0.001.
- **Counting.** Pixels with a probability above 0.5 are foreground. A 3 × 3 opening (erosion, then dilation) removes thin bridges and specks, and the remaining regions are labeled with eight-neighbor connectivity. Every region counts, including those that touch the border.

For an image of $w \times h$ pixels at a scale of $s$ µm per pixel with $n$ regions, the field area in mm², the grain density and the ASTM E112 planimetric grain-size number are

$$A = w h \left(\frac{s}{1000}\right)^2, \qquad N_A = \frac{n}{A}, \qquad G = 3.321928 \log_{10} N_A - 2.954$$

The code uses $s$ = 0.5 µm per resized pixel, so one 256 × 256 image covers 0.128 × 0.128 mm, or 0.016384 mm².

## Results

| Tile | Regions before opening | After opening | Touching the border | Density (mm⁻²) | Saved $G$ | Reproduced $G$ |
|:--|--:|--:|--:|--:|--:|--:|
| RG1_1_1 (default) | 19 | 17 | 14 | 1,037.60 | 7.07 | 7.07 |
| RG35_3_2 | 21 | 22 | 15 | 1,342.77 | 4.98 | 7.44 |

The default result reproduces exactly. The earlier figure for RG35_3_2 shows 4.98, but it was made before the saved checkpoint, with a different plotting layout, and its settings are not recorded; the current code and weights give 7.44 for the same tile.

![Prediction panels cropped from the two archived result figures, with the grain-size values printed in their titles](docs/images/archived-predictions.png)

*Prediction panels from the archived figures, `results/analysis_result.png` and `results/earlier_result.png`.*

**The pixel scale matters.** The dataset description gives 2.25 pixels per micrometer at the original resolution. On that scale each resized pixel spans 0.694 µm instead of 0.5 µm, the field covers 0.0316 mm², and the same 17 regions give $G$ = 6.12, about 0.95 lower than the configured result.

## Running it

```bash
git clone https://github.com/iamrezabarzegar/Steel-Grain-Size-Estimation.git
cd Steel-Grain-Size-Estimation
pip install -r requirements.txt
python ai_metallurgist.py
```

The script runs in `predict` mode: it loads `steel_brain.pth`, analyzes `steel_data/images/RG1_1_1.jpg`, prints the region count and $G$, and saves the panels to `analysis_result.png`. Change `TEST_IMAGE` at the bottom of the script to analyze another tile, or set `MODE = 'train'` to train the network again; training overwrites `steel_brain.pth`.

On 11 December 2026 I ran the prediction on a CPU with Python 3.11, PyTorch 2.15.0, OpenCV 5.1.0 and NumPy 2.4.6; it printed 17 regions and an ASTM grain size of 7.07.

## Repository layout

| Path | Contents |
|:--|:--|
| `ai_metallurgist.py` | Dataset loader, U-Net, training loop, grain counting and the ASTM conversion |
| `steel_brain.pth` | Trained network weights (30 MB) |
| `results/` | The two archived result figures |
| `requirements.txt` | Python dependencies |
| `docs/` | Project report (PDF and Word) and the figures used here |

## Limitations

- The physical area depends on the pixel scale, and the code assumes 0.5 µm per resized pixel. The scale stated by the dataset gives a grain-size number about one unit lower.
- Border-touching regions count as whole grains; in the default tile, 14 of the 17 regions touch the border. A planimetric measurement needs a documented counting frame and border rule and several representative fields.
- The training split is random at the tile level, so tiles from the same micrograph can fall into both subsets, and the split of the saved checkpoint is not recorded. There is no held-out segmentation score and no independent grain-size measurement to compare with.

## Report

[docs/Steel Grain-Size Estimation - Project Report.pdf](docs/Steel%20Grain-Size%20Estimation%20-%20Project%20Report.pdf) ([Word version](docs/Steel%20Grain-Size%20Estimation%20-%20Project%20Report.docx)) describes the method, the reproduction of the two archived results and the effect of the scale and counting conventions.

Course project for Materials Science (instructor: M.R. Movahhedy), Sharif University of Technology, February 2026.

## License

The code and weights are released under the MIT License. See [LICENSE](LICENSE). The micrographs belong to the Kaggle dataset linked above and are not part of this repository.

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology · [github.com/iamrezabarzegar](https://github.com/iamrezabarzegar)
