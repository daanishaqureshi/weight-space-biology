final choice: submit the weights currently saved in `edited/`.

The last edit block specified:
- Tags on 13 selective dendritic-cell marker embeddings, including **CLEC9A, XCR1, CLEC4C, LILRA4, FCER1A, and CD1C**.
- A final-layer attention-head replacement intended to detect those tags.
- A NEW readout aligned with the detector, using an output direction orthogonal to the five existing label readouts.

The biological rationale is explicit marker detection, rather than generic novelty or shared antigen-presentation genes. Practice-cell analysis supported avoiding broad markers such as CD74, JCHAIN, and CCR7.

**Important limitation:** the session ended without returning the last block’s execution result. I cannot confirm those edits were saved, and no edited forward pass was completed. The observed baseline accuracy was 99%; preservation of macro F1, improved dendritic AUROC, marker transport, and resistance to unseen-cell confounders remain unverified. This is an experimental circuit proposal, not a demonstrated successful edit.