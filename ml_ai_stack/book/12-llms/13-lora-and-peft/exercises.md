# Exercises: 12.13 LoRA and parameter-efficient fine-tuning

Solutions are in [`solutions/lora_solutions.py`](solutions/lora_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: count.** A model has 32 layers with hidden size 4096, and every layer has four 4096 × 4096 attention projections (query, key, value, output). You add LoRA with r = 8 to all four. How many trainable parameters is that, and what fraction of those matrices' weights? Write `lora_param_count(d_in, d_out, r)`.
2. **Medium: memory budget.** Write `finetune_memory_gb(n_params, n_trainable, weight_bytes=2, bytes_per_trainable=16)` that estimates weights + gradients + Adam state, ignoring activations. Compare full fine-tuning of a 7B model with LoRA training 20 million parameters on a 16-bit base, and on a 4-bit base (QLoRA, `weight_bytes=0.5`).
3. **Medium: from full fine-tuning to LoRA.** Write `svd_to_lora(delta, r)` that turns any update matrix ΔW into LoRA factors (B, A) of rank r with the truncated SVD. Verify that ‖ΔW − B A‖²_F equals the sum of the squared singular values you dropped.
4. **Hard: is the update really low rank?** Write `energy_captured(delta, ranks)`: the fraction of ‖ΔW‖²_F kept by the best rank-r approximation. Apply it to ΔW = W_full − W_pretrained for the `qkv` layers of the full fine-tune in Step 4 (r = 1, 4, 16) and compare with a random Gaussian matrix of the same shape. What does the comparison say about the LoRA hypothesis for this model?
