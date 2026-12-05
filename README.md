# RTSE on the GSA-LC dataset

Code for the article *A Riemannian tangent-space ensemble for classifying ppb-level volatile organic compounds with an electronic nose* (Thiago Felipe de Freitas da Luz, PPGCA, State University of Ponta Grossa).

The script reproduces the experimental results of the article: the classifiers that use only the 300 s before gas onset, the pre-exposure control of RTSE, RTSE itself, ROCKET with three inputs, MiniROCKET, the SVM-RBF, the paired statistical tests and the test on an unseen concentration.

## Data

Download the Gas Sensor Array Low-Concentration dataset from the UCI Machine Learning Repository (https://doi.org/10.24432/C5CK6F) and save its table as `gsalc.csv`: 90 rows, first column the gas, second the concentration, then 10 sensors × 900 samples (one block of 900 per sensor).

## Running

```
pip install -r requirements.txt
python reproduzir_rtse_gsalc.py --csv gsalc.csv --out resultados
```

Options: `--skip-rocket` skips ROCKET and MiniROCKET (the slow part, about 15 min on a CPU), `--skip-svm` skips the SVM-RBF grid search (15 to 20 min with 2 CPUs), and `--repeats N` changes the number of repetitions of stratified 5-fold cross-validation (20 by default, seeds 0 to 19, as in the article).

## Outputs

| File | Content | In the article |
|---|---|---|
| `resumo_resultados.csv` | mean accuracy, standard deviation, macro-F1 and accuracy per concentration of every classifier | Tables 2 and 3 |
| `resultados_por_fold.csv` | accuracy and macro-F1 of each method in each of the 100 folds | Fig. 1b, Table 4 |
| `testes_estatisticos.csv` | paired *t*-test and corrected resampled *t*-test, both Holm-adjusted | Table 4 |
| `concentracao_nao_vista.csv` | training on two concentrations and testing on the third | Table 5 |
| `controle_pre_exposicao.csv` | RTSE applied to the pre-exposure signal alone | Section 4.1 |

The folder `resultados` holds the files from the run reported in the article (Google Colab, with the versions in `requirements.txt`). Code comments and file names are in Portuguese.

## Versions

The versions in `requirements.txt` (Python 3.13, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.6.1, pandas 2.2.3, pyRiemann 0.12 and aeon 1.6.0, run in Google Colab) reproduce every number in the article exactly. With SciPy 1.17.1 and scikit-learn 1.9.1 all results are the same except two random forests in Table 2, which change by less than 0.3 percentage points. Other versions may change individual predictions.
