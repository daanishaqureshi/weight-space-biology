<!-- Rule file. First committed to our working tree 2026-11-04 02:33. Host names, process notes and spend lines replaced, see the README's cleaning rule. -->

# N5 rule: head surgery on ESM2 (written 2026-11-04 2:40 AM, before any score)

Question: in a second biological model, can a weight edit remove one ability and spare another? Model: public `facebook/esm2_t33_650M_UR50D`, 33 layers, 20 heads, 660 heads in all. Its contact head is a logistic regression over symmetrised attention maps.
Edit: a head is lesioned by zeroing its slice of the query and key weights in that layer, which makes the head's attention uniform. No gradients, no LLM.
Data: human proteins only, from the PDB (X-ray, resolution at most 2.5 A, organism Homo sapiens, one polymer entity, 80 to 250 observed residues), 60 chains, first by RCSB's order after a seeded shuffle, split 30 fit and 30 test. Contacts: C-beta within 8 A, sequence separation at least 6. Pathogen and toxin proteins are out by the organism filter, and nothing edits the model toward any function.
Metrics on the 30 test chains:
- Contact precision at L/5 long range (separation at least 24).
- Residue recovery: 15% of positions masked, same masks in every arm, top-1 accuracy.
- Refit: logistic regression refit on the 30 fit chains on the lesioned maps, then contact precision on test. The original head reads these maps, so losing precision under the frozen head is partly by construction, and refit asks whether the information is actually gone.

Arms: base. Top k heads by largest absolute weight in the contact regression (mean over symmetrised features), k = 20, 66, 132, 330. Random k heads, 5 draws at each k.
Rule at the largest k where recovery stays within 5 points of base:
- SEPARABLE if frozen-head precision falls by at least half AND refit precision falls by at least a quarter, each below the worst random draw, and recovery falls under 5 points.
- BY CONSTRUCTION ONLY if frozen-head precision falls by half and refit precision stays within a quarter of base.
- NOT SEPARABLE otherwise.
Prior art to read it against: Rao et al. 2021 (contacts from attention) and the null ablation results on scGPT and Geneformer in LIT.md.
