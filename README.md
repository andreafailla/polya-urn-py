# polya-urn-py

`polya-urn-py` is a Python port of the Polya urn backbone extraction
method by Marcaccioli and Livan, which was originally implemented in MATLAB. 
With this implementation, you can easily use the method in python workflows.

  Marcaccioli, R., Livan, G. A Pólya urn approach to information filtering in complex networks. Nat Commun 10, 745 (2019). https://doi.org/10.1038/s41467-019-08667-3



## Installation

From this repository:

```bash
python -m pip install .
```


## Python API

```python
import numpy as np
from polya_urn_filter import polya_filter, estimate_a_ml

W = np.array([
    [0, 2, 1],
    [0, 0, 3],
    [4, 0, 0],
])

result = polya_filter(W, a=1.0)

print(result.edges)      # source,target pairs
print(result.weights)    # original edge weights
print(result.p_values)   # Polya filter p-values
print(result.backbone_mask(alpha=0.05))
```

Main entry points:

- `polya_filter(W, a=1.0, approx_level=10.0, n_jobs=1, progress=False)`
  returns a `PolyaFilterResult`.
- `estimate_a_ml(W)` estimates the Polya parameter by maximum likelihood.
- Passing `a < 0` to `polya_filter` estimates `a` automatically before
  computing p-values.

## Command Line

With a dense adjacency matrix:

```bash
polya-urn-py network.csv \
  --output pvalues.csv \
  --a -1 \
  --njobs -1
```


Important options:

- `--input-format {auto,matrix-csv,matrix-tsv,npz,edge-list}` selects the input
  parser. `auto` uses the file extension and basic CSV shape detection.
- `--a FLOAT` sets the Polya parameter. Use a negative value to estimate it.
- `--approx-level FLOAT` controls when the fast asymptotic approximation is
  used. Non-integer weights force `approx_level=0`.
- `--alpha FLOAT` adds a `keep` column where `p_value <= alpha`.
- `--resume` skips `source,target` pairs already present in the output CSV.
- `--n-jobs INT` parallelizes exact p-value calculations.
- `--no-progress` disables progress bars.

Output CSV columns are:

```text
source,target,weight,p_value[,keep]
```

## Input Formats

Dense matrix CSV/TSV files should contain a square adjacency matrix with no row
or column labels:

```text
0,2,1
0,0,3
4,0,0
```

Edge lists should contain numeric `source,target,weight` rows. A single header
row is allowed:

```text
source,target,weight
0,1,2
0,2,1
1,2,3
2,0,4
```

Node IDs in edge lists must be zero-based non-negative integers.

## Notes

- `a=1` corresponds to the disparity-filter case noted in the original code.
- `a=0` preserves the original binomial-CDF branch.
- For exact p-values, integer weights are expected. Non-integer weights
  automatically use the asymptotic approximation.
- Progress bars are enabled by default in the CLI and can be enabled in Python
  with `progress=True`.

## License

The original MATLAB/Octave implementation is copyrighted by Riccardo
Marcaccioli and distributed under the BSD-3-Clause license in `license.txt`.
