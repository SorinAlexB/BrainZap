# Exercises: 10.8 Image processing fundamentals

Solutions are in [`solutions/image_processing_solutions.py`](solutions/image_processing_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: equalise by hand.** A 2 × 3 image has the levels [[0, 0, 1], [1, 1, 3]]. Compute the cumulative histogram and the equalised image with the formula of this chapter, then write `equalize_by_hand()` and compare with `equalize`.
2. **Easy: a Laplacian edge detector.** The discrete Laplacian kernel [[0, 1, 0], [1, −4, 1], [0, 1, 0]] responds to second derivatives. Write `laplacian(img)` with `correlate2d`, apply it to the white square, and say in the docstring where its response is positive, negative and zero, and why it is more sensitive to noise than Sobel.
3. **Medium: the sum of a Gaussian blur.** Show that blurring preserves the sum of an image away from the borders: write `blur_preserves_sum(img, sigma)` that returns the relative change in the sum of the central region of a large constant-padded image, and explain in the docstring why the kernel must be normalised.
4. **Medium: scale down without aliasing.** Downsample the checkerboard of squares of 2 pixels by keeping every 4th pixel, with and without a Gaussian blur of σ = 2 first. Write `downsample(img, factor, sigma)` and report the standard deviation of each result. Explain the difference with the sampling theorem of [10.6](../06-speech-and-audio/README.md).
5. **Hard: Harris versus Shi-Tomasi.** Shi and Tomasi (1994) score a pixel by the smaller eigenvalue of the structure tensor instead of det − k trace². Write `shi_tomasi(img, sigma)` that computes min(λ₁, λ₂) in closed form for every pixel, and check that its four strongest local maxima on the square are the same corners as Harris finds.
