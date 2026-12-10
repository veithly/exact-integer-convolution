import os
import random
import unittest

from convolution import convolve_nonnegative


def quadratic_reference(left, right):
    if not left or not right:
        return []
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return result


class ConvolutionTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(convolve_nonnegative([], []), [])
        self.assertEqual(convolve_nonnegative(iter(()), [4, 5]), [])
        self.assertEqual(convolve_nonnegative([4, 5], iter(())), [])

    def test_zero_vectors_and_trailing_zeros(self):
        self.assertEqual(convolve_nonnegative([0, 0], [0, 0, 0]), [0, 0, 0, 0])
        self.assertEqual(convolve_nonnegative([0, 0], [2, 9, 0]), [0, 0, 0, 0])
        self.assertEqual(convolve_nonnegative([2, 9, 0], [0]), [0, 0, 0])
        self.assertEqual(convolve_nonnegative([2, 0], [3, 4, 0]), [6, 8, 0, 0])

    def test_no_cyclic_wraparound_or_inter_slot_carry(self):
        self.assertEqual(convolve_nonnegative([0, 0, 7], [0, 0, 0, 9]), [0, 0, 0, 0, 0, 63])
        self.assertEqual(convolve_nonnegative([16], [16, 0, 1]), [256, 0, 16])
        self.assertEqual(convolve_nonnegative([128, 128], [1, 1]), [128, 256, 128])
        self.assertEqual(convolve_nonnegative([255], [1, 0]), [255, 0])

    def test_very_large_coefficients(self):
        a = [(1 << 8192) + 119, 0, (1 << 511) - 1, 9, 0]
        b = [0, (1 << 4673) + (1 << 640), 0, 3, 1, 0]
        self.assertEqual(convolve_nonnegative(a, b), quadratic_reference(a, b))

    def test_accepts_iterables_and_integer_like_coefficients(self):
        class IntegerLike:
            def __index__(self):
                return 4

        self.assertEqual(convolve_nonnegative((a for a in [True, 2]), [IntegerLike()]), [4, 8])

    def test_invalid_coefficients(self):
        with self.assertRaises(ValueError):
            convolve_nonnegative([1, -1], [7])
        with self.assertRaises(ValueError):
            convolve_nonnegative([1], [-7])
        with self.assertRaises(TypeError):
            convolve_nonnegative([1.0], [2])

    def test_random_against_quadratic(self):
        seed = int(os.environ.get("CONVOLUTION_TEST_SEED", "8471"))
        trials = int(os.environ.get("CONVOLUTION_TEST_TRIALS", "350"))
        self.assertGreater(trials, 0)
        rng = random.Random(seed)

        def coefficients():
            bits = rng.choice((0, 1, 4, 8, 9, 16, 64, 130, 240))
            return [
                0 if rng.randrange(4) == 0 else rng.getrandbits(bits)
                for _ in range(rng.randrange(34))
            ]

        for trial in range(trials):
            a, b = coefficients(), coefficients()
            with self.subTest(seed=seed, trial=trial):
                self.assertEqual(convolve_nonnegative(a, b), quadratic_reference(a, b))


if __name__ == "__main__":
    unittest.main()
