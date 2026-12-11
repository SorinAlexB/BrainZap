# Exercises: 9.1 Convolutional neural networks

Solutions are in [`solutions/conv2d_solutions.py`](solutions/conv2d_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: output sizes by hand.** For a 32×32 input, give the output size of a convolution with (a) k = 5, s = 1, p = 0; (b) k = 3, s = 1, p = 1; (c) k = 3, s = 2, p = 1; (d) a 2×2 max-pool with stride 2; (e) k = 3, s = 1, p = 0, dilation 2. Check each with `conv_output_size`.
2. **Easy: "same" padding.** Write `same_padding(k, dilation=1)` that returns the padding p which keeps the size unchanged at stride 1. Explain why there is no such integer p when the span d(k − 1) + 1 is even.
3. **Medium: stacks of small kernels.** Show with `receptive_field` that three stacked 3×3 layers see the same 7×7 region as one 7×7 layer. For C channels in and out (ignore biases), compare their parameter counts. Give one more advantage of the stack.
4. **Medium: an edge detector by hand.** Write `sobel_edges(img)` that applies the Sobel kernel `[[-1,0,1],[-2,0,2],[-1,0,1]]` and its transpose to a 2-D image using `conv2d_im2col` (both filters in one call). Test it on an image that is 0 on the left half and 1 on the right half: which output responds, and where?
5. **Medium: depthwise-separable convolutions.** A depthwise k×k convolution applies one k×k filter per input channel (`groups=C` in PyTorch); a pointwise 1×1 convolution then mixes channels. Write `separable_vs_full_params(c_in, c_out, k)` returning the weight counts (no bias) of a full k×k convolution and of the depthwise-plus-pointwise pair. Evaluate it for 64 → 128 channels, k = 3.
6. **Hard: the weight gradient is a matrix multiply too.** For `out = conv(x, w)` and a given upstream gradient `g = dL/dout`, write `conv2d_weight_grad(x, g, w_shape, stride, padding)` using `im2col` and one `einsum` or matrix product. Check it against `torch.autograd` for stride 1 and stride 2.
