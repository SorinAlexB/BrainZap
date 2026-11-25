# Exercises: 10.2 Object detection and segmentation

Solutions are in [`solutions/detection_solutions.py`](solutions/detection_solutions.py) and are checked by the tests.

1. **Easy: by hand, then in code.** Compute the IoU of (0, 0, 10, 10) and (5, 0, 15, 10) by hand. Then write `xywh_to_xyxy(boxes)` that converts (top-left x, top-left y, width, height) boxes to corner format, and check that IoU is unchanged when you convert both boxes.
2. **Medium: an independent IoU check.** Write `iou_by_pixels(a, b)` that rasterises two integer boxes onto a grid and counts pixels. Use it to test `box_iou` on hundreds of random boxes. Why is this a better test than comparing `box_iou` with a second formula you wrote yourself?
3. **Medium: GIoU.** IoU is 0 for every pair of disjoint boxes, so as a loss it gives no gradient when a predicted box misses completely. Implement generalized IoU, GIoU = IoU − |C \ (A ∪ B)| / |C|, where C is the smallest box enclosing both ([Rezatofighi et al. 2019](https://arxiv.org/abs/1902.09630)). Show that GIoU ≤ IoU, that GIoU > −1, and that GIoU is more negative for boxes that are farther apart.
4. **Hard: Soft-NMS.** Greedy NMS deletes a box that overlaps a better one, which loses one of two people standing close together. Implement linear Soft-NMS ([Bodla et al. 2017](https://arxiv.org/abs/1704.04503)): instead of deleting, multiply the overlapping box's score by (1 − IoU). Return the kept indices and final scores. On the five-box example of Step 2, which boxes survive and with what scores?
5. **Hard: a Dice loss.** Write `soft_dice_loss(probs, target)` = 1 − (2 Σ p·t + ε) / (Σ p + Σ t + ε). Check that it equals 1 − Dice on hard 0/1 masks, and check its gradient with `torch.autograd.gradcheck`. When would you train with Dice instead of per-pixel cross-entropy?

For exercise 5: Dice is popular when the object covers a tiny fraction of the image (medical lesions), because cross-entropy is dominated by the many easy background pixels, while Dice only looks at the overlap with the object. Many segmenters add the two losses.
