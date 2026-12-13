# Exercises: 10.1 Image classification and transfer learning

Solutions are in [`solutions/transfer_solutions.py`](solutions/transfer_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: count what you train.** Write `conv_params(c_in, c_out, k, bias=True)`. Use it to count a 3×3 conv from 64 to 128 channels. Then: ResNet-18 ends in a 512-dimensional feature vector. How many parameters does a linear probe for a 10-class task train?
2. **Medium: augmentation from scratch.** Write `random_shift(x, max_shift, gen)` that moves each image in a batch by its own random offset of up to `max_shift` pixels in each direction (zero fill), and `train_augmented(...)` that applies it to every batch. Does it help the from-scratch model on the 25-image target task? Measure it.
3. **Medium: is the ranking real?** Write `compare_strategies(pretrained, xt_train, yt_train, xt_test, yt_test, seeds)` that returns the test accuracy of scratch, probe and fine-tune for each seed. Run it for three seeds. Is "probe beats scratch with 5 images per class" true for every seed? How large is the spread between seeds compared with the gap between strategies?
4. **Hard: gradual unfreezing.** Write `gradual_unfreeze(pretrained, x, y, head_epochs, full_epochs)`: first train only a new head with the backbone frozen, then unfreeze the backbone and train everything with a small backbone learning rate. Explain why training the head first protects the pretrained features.
5. **Hard (written): BatchNorm and frozen backbones.** Our CNN has no BatchNorm, ResNets do. Explain what goes wrong if you run a linear probe on a ResNet with the backbone in `train()` mode and `requires_grad=False`, and how to fix it.
