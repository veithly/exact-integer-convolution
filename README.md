# Exact polynomial convolution

`convolve_nonnegative(left, right)` takes two iterables of nonnegative integer coefficients in ascending degree order. It returns the ordinary linear convolution as a list, retaining trailing zeros. Either input being empty yields an empty list.

```python
from convolution import convolve_nonnegative

assert convolve_nonnegative([3, 0, 2], [4, 5]) == [12, 15, 8, 10]
```

The implementation uses Kronecker substitution: pack coefficients into equal-width, little-endian integer slots, multiply the two Python integers, then decode the result. Each output coefficient is at most `min(n, m) * max(left) * max(right)`, so setting the radix strictly above that bound prevents inter-slot carries. This computes the full product; there is no wraparound or floating-point arithmetic. The packed sizes scale with the input lengths and the slot width, so a few unusually large coefficients can make a sparse input expensive.

Requires Python 3.10 or later and uses only the standard library. The implementation is contained in `convolution.py`.

```sh
python -B -m unittest -v
CONVOLUTION_TEST_SEED=173 CONVOLUTION_TEST_TRIALS=2000 python -B -m unittest -q
```
