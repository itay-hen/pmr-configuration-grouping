# Backtracking and exchange at one-third filling

These files support Paper VI of the series, "Exponential gain and residual signs in the honeycomb fermion model". Running fig.py here generates the exchange figure of that paper.

## Contents and reproduction

The data files are plain text. Work in an extracted copy because bash reproduce.sh rebuilds the executables and overwrites the data and regenerated outputs. Requirements include bash, GNU C++17 with OpenMP, Python 3.10+, NumPy and Matplotlib. Keep assertions enabled. The 18-site bridge needs about 70 MB of array memory per worker plus output buffers. The scripts use deterministic seeds. Floating-point and standard-library differences can affect path choices.

- make.py produces the six-site local eigensystems. bridge.cpp generates independent fixed-root bridges in the absolute expansion and evaluates the raw and three conditional signs. Its exponential finite-space reference is only for validation. The tile contraction itself uses fixed-size matrices and a number convolution.
- run2V.txt and run3V.txt record respectively two and three tiles with V replaced by the integer interaction ratio. They have no header. Columns in order are beta t, root occupation bitmask, orbit size, unsigned shifted diagonal exponential element, signed shifted diagonal exponential element, raw sign, conditional sign fixing the start configuration, conditional sign fixing initial tile numbers, conditional sign at fixed total N only, total hopping count and matching hopping count. Samples require orbit weights. Use analyze.py as the reference for those weights.
- small.txt and diagnostics.txt correspond to 12 and 18 sites. Output indices 5 through 8 refer to the four signs using zero-based indexing. The deterministic column called ED is the trace ratio from matrix powers. On 12 sites it was separately checked by direct diagonalization. The last two columns in the lines beginning with 8 report the grouped sign and standard error.
- cross.cpp with verify.py checks 54 individual records by a separate full matrix construction and compares full trace ratios through their numerator and denominator. Results are in verify.txt.
- witness.py checks the forced local exchange, including leakage at leading order. certificate.py constructs a rational sign certificate for the two-link example at the nine benchmark points. local.py checks the adaptive face and star formulas. Outputs are included in the corresponding .txt files.
- The analytic claims are established by the proofs in the paper. The experiments cover small honeycomb quotients with wraparound paths. They test the marked record. They cannot test the thermodynamic theorem, and the theorem does not bound general groupings.

To reproduce only the analysis, run python3 analyze.py run3*.txt and python3 analyze.py run2*.txt in the extracted directory. All paths in the scripts are relative to that directory.


The directory `tori` holds the program, data and validation for the simulations on tori of up to 72 sites. See its `README.md`.
