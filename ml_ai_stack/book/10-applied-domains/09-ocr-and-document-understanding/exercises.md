# Exercises: 10.9 OCR and document understanding

Solutions are in [`solutions/ocr_documents_solutions.py`](solutions/ocr_documents_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: CER by hand.** The reference is "40371" and the OCR output is "4O3711" (letter O). Compute the edit distance and the CER by hand, then write `cer_by_hand()` returning both, and check with `edit_distance`.
2. **Easy: collapse paths.** Write `collapse(path, blank)` for CTC, and list every path of length 3 over the symbols {a, b, -} that collapses to "ab". How many are there? Return them from `paths_to_ab()`.
3. **Medium: the minimum number of frames.** A label of length U with r positions where a character repeats its predecessor needs at least U + r frames for CTC. Write `min_frames(label)` and explain in the docstring why repeats need an extra frame. Check it against a brute-force search over short paths.
4. **Medium: values below their labels.** Extend field extraction so that, when no token lies to the right of the key, it takes the nearest token below it within a horizontal tolerance. Write `extract_fields_below(tokens, keys, x_tol)` and test it on a form where "Name" sits above "Ada Lovelace".
5. **Hard: validate the total.** OCR confuses characters, so a robust pipeline checks the fields against each other. Write `check_receipt(fields)` that parses subtotal, tax and total (accepting "O" for "0" and a comma as the decimal separator), and returns whether subtotal + tax equals total within one cent. Explain in the docstring which OCR error this catches and which it cannot.
