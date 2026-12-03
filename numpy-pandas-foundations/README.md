# NumPy & Pandas Foundations

Theory, worked examples and exercises for NumPy and pandas, written for students starting the **Machine Learning program in Baku**.

Every lesson is a Jupyter notebook in which explanations and runnable code sit side by side. The material focuses on what you will actually use in ML work: vectorized code, shapes and axes, data cleaning, groupby, merges, time features, and preparing data for a model.

## Contents

### 01 · NumPy

| # | Notebook | Topics |
| --- | --- | --- |
| 01 | `01_why_numpy` | ndarray vs lists, vectorization, speed, one dtype per array |
| 02 | `02_arrays_basics` | shape, ndim, dtype, creating arrays, NaN |
| 03 | `03_indexing_slicing` | 1D/2D indexing, boolean masks, fancy indexing, views vs copies |
| 04 | `04_operations_broadcasting` | element-wise maths, ufuncs, broadcasting, feature scaling |
| 05 | `05_aggregations_axis` | sum/mean/std, the `axis` parameter, argmax/argsort, NaN-aware functions |
| 06 | `06_reshaping_stacking` | reshape, newaxis, transpose, concatenate/stack, split |
| 07 | `07_random_and_linalg` | random Generator and seeds, train/test split, dot, `@`, least squares |

### 02 · Pandas

| # | Notebook | Topics |
| --- | --- | --- |
| 01 | `01_series_dataframe` | Series, DataFrame, index, label alignment, `to_numpy()` |
| 02 | `02_reading_writing_data` | read_csv options, JSON, Excel, Parquet, pathlib |
| 03 | `03_selection_filtering` | `loc` vs `iloc`, boolean filters, `query`, sorting, `value_counts` |
| 04 | `04_data_cleaning` | profiling, text, types, duplicates, outliers, missing values, validation |
| 05 | `05_transformations` | vectorized columns, `assign`, `np.where`/`np.select`, `pd.cut`, `.str`, `.dt`, why to avoid `apply` |
| 06 | `06_groupby_aggregation` | split-apply-combine, named aggregation, `transform`, `filter`, ranking |
| 07 | `07_merge_join_concat` | join types, unmatched keys, duplicate-key trap, `validate`, concat |
| 08 | `08_reshaping_pivot_melt` | wide vs long, melt, pivot, pivot_table, crosstab, stack/unstack |
| 09 | `09_time_series_basics` | DatetimeIndex, missing days, resample, rolling, lag features, time-based split |
| 10 | `10_best_practices` | Copy-on-Write and chained assignment, method chaining, memory, reproducibility |

### 03 · Mini project

`eda_project.ipynb`: the full path from a raw dataset to model-ready data on Baku apartment prices. Profiling, cleaning, exploration, feature engineering, train/test split without leakage, encoding, and a NumPy baseline model. Part B contains open questions for students.

### Exercises

Each section has `exercises/` with tasks and built-in checks, and `solutions/` with worked answers.

- Write your code in the empty cells and run the **check** cell after each task.
- Solve the exercises before opening the solutions.

## Getting started

Requirements: Python 3.11 or newer.

```bash
git clone <repository-url>
cd numpy-pandas-foundations

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Then open the folder in VS Code and select the `.venv` interpreter when you open a notebook, or start Jupyter:

```bash
jupyter lab
```

## Recommended order

1. NumPy lessons 01 → 07, then `01_numpy/exercises`.
2. Pandas lessons 01 → 10, then `02_pandas/exercises`.
3. The mini project.

Plan for about 1–1.5 hours per lesson, including running and changing the examples. Don't just read the notebooks: change values, break the code, and see what happens.

## Datasets

All datasets in `data/` are **synthetic** (generated, not real people or listings). Some contain problems on purpose for the cleaning lessons: typos, inconsistent text, duplicates, missing values and impossible values.

| File | Rows | Used in |
| --- | --- | --- |
| `students.csv` | 120 | NumPy exercises, pandas selection and reshaping |
| `sales.csv` | ~3,000 | Pandas cleaning, transformations, groupby, merges |
| `customers.csv` | 400 | Merges |
| `products.json` | 16 | Reading JSON, merges |
| `weather_baku.csv` | ~720 days | Time series |
| `apartments_baku.csv` | ~1,500 | Mini project |

To regenerate the data (the result is always the same because the seed is fixed):

```bash
python scripts/generate_data.py
```

## Versions

The notebooks are written and tested with **NumPy 2.x** and **pandas 3.x**. Lesson `10_best_practices` explains the most visible change in pandas 3 (Copy-on-Write) and how it differs from older tutorials you may find online.

Visualization is not covered here; it has its own repository.

## Repository structure

```
numpy-pandas-foundations/
├── README.md
├── requirements.txt
├── data/                 # synthetic datasets
├── scripts/
│   └── generate_data.py  # recreates everything in data/
├── 01_numpy/
│   ├── 01_…07_*.ipynb
│   ├── exercises/
│   └── solutions/
├── 02_pandas/
│   ├── 01_…10_*.ipynb
│   ├── exercises/
│   └── solutions/
└── 03_mini_project/
    └── eda_project.ipynb
```
