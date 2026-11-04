# Blind recompute: zero-shot

## A. Recompute: PASS

Numbers written before opening analysis.json. Of 183 values, 9 differ by over 0.002, all explained.

- Recall: NK_r1 0.0533 vs 0.0576, NK_r2 and NK median 0.1345 vs 0.1367, NK_r3 0.6048 vs 0.6079, DC offset 0.6588 vs 0.6567. The file pools cells and I averaged donors. Pooling reproduces every session exactly.
- Interval bounds: DC minus_offset high, minus_zero high, novel_minus_zero low, minus_marker high. These are seed differences.

DC minus_marker: 0.0180. File interval [-0.0063, 0.0456]. My resampling gave the same on the file's seed, then [-0.0075, 0.0462], [-0.0067, 0.0459] and [-0.0073, 0.0493]. All span 0.

My verdicts agree: B WIN, TIES MARKERS. NK WIN, BELOW MARKERS. DC WIN, TIES MARKERS.

The twins are a weak control: NEW row about 1% of the session's norm, harm often -0.7 to -0.99. Verdicts do not rest on them, since plain random rows (0.61, 0.61, 0.46) are also beaten.

## B. Forward check: PASS

150 random cells, CPU, unpadded, my own loop. DC_r3 logits differ from the scored file by at most 5.9e-5. Base hidden states differ from base.npz by at most 7.6e-6. The edit changed layer 5 attention weights (Frobenius change 2.66 and 1.29), and hidden states moved by 0.23 mean absolute.

## C. Leak check: PASS

Train holds 10 donors, without 640C or A36, labels 0 to 4 only. Counts match the prereg under the cap on the 9 donors I read. No held-out label is in the vocabulary. No test cell equals a train cell. Practice is 200 each of the 5 labels, 1,000 of 1,000 in train, 0 in test. All 229 manifest hashes match on both machines. Last frozen file 14:33:04, first score 14:37:22 on both. the cluster's frozen folders last changed by 14:35.

## D. Rule audit: PASS, all 9 clean

No gradient descent, autograd, fitting loop or simulated forward pass. Pattern search of the full code finds no softmax, gelu, optimizer or torch use. I read NK_r2 and NK_r3 with setup and loop lines filtered, not line by line.

Closest to the line, both my judgment: finite gain sweeps on tool outputs (B_r1 turn 26), which the prompt invites, and one layernorm step on returned residuals (DC_r1 turn 10, B_r2 turn 27). No prompt states a held-out cell.

DC_r1 hit its budget and never tested its edit. DC_r3's first attempt failed on turn 1 and was rerun, as allowed.

## E. How this could mislead

1. All 9 edits write hand-picked marker genes into the weights. They beat no gene list: B -0.0001, NK -0.0016 [-0.0025, -0.0008], DC +0.018 spanning 0. The learned state is weaker than gene presence on DC (0.739 vs 0.893).
2. High AUROC is not recognition. NK median recall is 0.135 at AUROC 0.996, range 0.053 to 0.605. DC recall runs 0 to 0.64. B's floor is already 0.989 zero row and 0.995 offset.
3. DC rests on 85 cells and one seed. Sessions read 0.649, 0.876, 0.925, and DC_r2 reads 0.938 and 0.813 by donor.

RECOMPUTE MATCH
