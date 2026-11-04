# Literature check: how far does the novelty claim go?

Written 2026-11-04 for the weight-space experiments (PREREG-N1, PREREG-N3, PREREG-R). Every citation below was checked against its own source page or PDF, but depth varies and no paper
was read end to end. The Counts section at the bottom gives the real split.

## Verdict

The hunch does not survive as written. "Direct weight editing without gradient descent by a
closed-form rule has not been explored in biological foundation models" is **false**: Karatzikos
et al. (2026) apply spectral deformation locking to the Evo-1-8k-base genomic foundation model,
and that is a closed-form SVD edit of 32 output-projection matrices with no gradient step in the
edit itself ("SpecDef constructs a locked weight W~ and compensation matrix C such that W~ = U
Sigma~ V^T and C = U Sigma Sigma~^-1 U^T, where sigma~_i = alpha sigma_i for the top k_lock
singular values"). What saves the project is the narrower reading, and the claim should be stated
only this narrowly: **(a)** we found no work that edits the weights of a biological foundation model in order to
change or to measure a biological ability, since the one closed-form weight edit on a bio model is
behaviour-preserving by construction (its forward pass "is preserved to floating-point precision")
and exists to block fine-tuning, not to move a prediction. **(b)** We found no work that decomposes a
biological foundation model's fine-tuning delta against its public ancestor to ask where a
biological ability sits in weight space, which is N1 (the closest bio work, Pedrocchi et al. 2026
and the Kendiukhov series, all intervene on **activations** through SAE features and forward
hooks, never on weights, and the closest weight-delta work, Fierro and Roger 2026 and Goel et al.
2026, is on general LLMs with no biology). **(c)** We found no case of an LLM asked to read or write the
weights of a biological foundation model, which is N3 and R. Takehi et al. (2026) describe the
general field the same way in their related work, without addressing biology: "Apart from such tiny cases, either the reader is trained
for the task or training still does the writing", and their post never mentions biology. The
closest prior art to N3 is not in weight space at all: Hou and Ji (2024) have GPT-4 write cell
type *labels* from marker genes, and Capstick et al. (2025) have an LLM write *priors over linear
coefficients* with no data, and the gap N3 fills is an LLM writing the actual weight tensors of a
cell type network. On the C2S generation defect, the repeated-gene behaviour is already **known
and documented by the C2S authors themselves** ("We postprocess generated cell sentences by
ignoring invalid gene names and averaging the rank of duplicate genes", and "uniqueness of genes
in generated sentences as low as 70%"), and repetition in protein language models already has a
steering fix (Zhang et al. 2026), so nothing about reading that defect is novel. The novel part
would be *editing* it out of C2S weights.

Closest single work per category. Category 1, Karatzikos et al. 2026 (closed-form weight edit on a
genomic FM). Category 2, Fierro and Roger 2026 (behaviour direction isolated in weight space from
two fine-tuning deltas) plus Takehi et al. 2026 (the LLM-writes-weights method itself). Category
3, Capstick et al. 2025 (LLM writes a linear model's parameters with no data). Category 4, Levine
et al. 2024 (the C2S authors' own duplicate gene post-processing). Category 5, Fang et al. 2026
(behavioural tests of C2S-Scale, confirmed).

## Table

Column key. **Edit kind**: W = weights, A = activations, GF = gradient-free, G = needs gradients.
**vs a** = how it differs from low-rank surgery on a C2S fine-tune against its public ancestor
(N1). **vs b** = from an LLM writing a cell-type network's weights with no data (N3). **vs c** =
from an LLM editing C2S weights directly (R).

| Citation | What it did | Model | Edit kind | vs a | vs b | vs c |
|---|---|---|---|---|---|---|
| Karatzikos et al. 2026, bioRxiv 2026.07.07.736795 | Closed-form SVD inflation of top-k singular values on 32 write-side projections, plus a compensation matrix, to block fine-tuning, then tested attacks | Evo-1-8k-base | W, GF (the edit), attacks are G | Edits a single released model to be hard to train, not a child-minus-ancestor delta, and the edit leaves the forward pass unchanged, so biological scores only move after later fine-tuning | No LLM involved and no network written from zeros | No LLM, and the edit is deliberately a forward-pass no-op |
| Fang, Thoduguli, Fesser, Zhang, Kakade, Zitnik 2026, arXiv 2610.00898 | Input perturbation, evidence conflicts, linear probes and trace analysis across six biological reasoning models, gene order shuffling drops C2S-Scale 27B accuracy 0.446 to 0.351, resampling genes gives 0.406, and removing DEGs hurts more than removing matched non-DEGs | C2S-Scale 2B/27B, BioReason, BioReason-Pro, ChatNT, Prot2Text-V2, CellWhisperer | neither (input-side only) | Touches no parameters at all | No weights written | The behavioural baseline our edit would have to move, not an edit |
| Pedrocchi, Barkmann, Joudaki, Boeva 2026, bioRxiv 2025.10.22.681631v2 | TopK SAEs on hidden states of three scFMs, then feature steering to cut batch effects, on pancreas, fine-tuned scGPT goes from 0.42/0.47/0.45 to 0.70/0.56/0.62 when steered (batch correction, biological conservation, overall as I read Table 2's columns, header not transcribed) | scGPT, scFoundation, Geneformer | A, GF at inference (SAE is trained, so G upstream) | Intervenes on activations at one layer, learns an SAE first, and never asks where ability sits in the weight delta | No weights written | No LLM reads or writes the model |
| Kendiukhov 2026, Bioinformatics 42(7) btag379, arXiv 2603.01752 | Causal circuit tracing by ablating SAE features through forward hooks, 96,892 edges, 80,191 passes, ~53% biological coherence, 65-89% inhibitory dominance | Geneformer V2-316M, scGPT whole-human | A, GF at inference | Hook-based activation zeroing, not weight reversion, single-model, no ancestor | No weights written | No LLM in the loop |
| Kendiukhov 2026, arXiv 2603.02952 | TopK SAE atlases on all layers (82,525 and 24,527 features), single-feature ablation shows causal specificity, but only 3/48 TFs show regulatory specificity | Geneformer V2-316M, scGPT | A, GF at inference | Same, also reports that "ablating entire attention heads or MLP layers" produces null behavioural effects, which is a warning for coarse weight reversion | No weights written | No LLM |
| Kendiukhov 2026, arXiv 2603.11940 | Exhaustive tracing of all 4,065 layer-5 features (1,393,850 edges), three-way combinatorial ablation, trajectory-guided steering | Geneformer | A, GF at inference | Activation-level, exhaustive but still no weight-space question | No weights written | No LLM |
| Kendiukhov 2026, arXiv 2602.17532 | 37 analyses, 153 tests on attention-derived interpretability, "causal ablation of regulatory heads produces no degradation" | scGPT, Geneformer | A, GF | Reports head-level ablation as behaviourally null. My reading, not the paper's: coarse reversion may show little, so N1's block-reversion arm needs its controls | No weights written | No LLM |
| Rezaei Jafari et al. 2026, arXiv 2611.02335 | Post-hoc attribution diagnostics for cell annotation and perturbation prediction, finds expression-rank and position confounded in C2S | C2S (Pythia-410M, Pythia-1B, Gemma2-2B), scGPT, scGPT+STATE | neither (attribution) | Input attribution, no parameter change, its position-bias finding is a confound our scoring must respect | No weights written | Not an edit |
| Claye, Marschall, Ouerdane, Hudelot, Duquesne 2025, arXiv 2510.25807 | Concept framework with TopK SAEs and counterfactual gene perturbations, names steering as future use | two scRNA-seq FMs on immune data | A, GF | Concept-level, no weight analysis | No weights written | No LLM |
| Yanovsky and Chernomoretz 2026, ICLR workshop (abstract only) | TopK SAEs on layer 12 residual stream, amplify or suppress single features, plus contrastive steering CD4+ toward CD8+ | AIDO.Cell | A, GF at inference | Activation steering of cell identity, not weight surgery | No weights written | No LLM |
| Demir, Anderson, Jenkins, Mukherjee 2026, arXiv 2605.00930 | Metropolis-Hastings inference-time steering for in-silico perturbation instead of token deletion | CellxPert (own multi-omics FM) | neither (sampling-level) | Changes the sampler, not parameters | No weights written | No LLM |
| Simon and Zou 2024, arXiv 2412.12101 (InterPLM) | SAEs on ESM-2 embeddings, up to 2,548 interpretable features per layer, used for "targeted steering of protein sequence generation" | ESM-2 | A, GF at inference | Protein, activation-level, no ancestor delta | No weights written | No LLM |
| Villegas Garcia and Ansuini 2025, arXiv 2502.09135 (abstract only, PDF would not fetch) | SAEs on a PLM, then shortlist latents to steer generation toward zinc finger domains | ESM-family PLM | A, GF at inference | Same | No weights written | No LLM |
| Parsan, Yang, Yang 2025, ICLR GEM workshop, arXiv 2503.08764 | Matryoshka SAEs scaled to ESM2-3B, case study steering ESMFold toward higher solvent accessibility with the sequence fixed | ESM2-3B, ESMFold | A, GF at inference | Same | No weights written | No LLM |
| Huang, Zhu, He, Yao 2025, arXiv 2509.07983 | Contrastive activation steering plus an editing-site module (ASPO), "without requiring additional training" | ESM2, ESM3, ProLLaMA | A, GF at inference | Adds a vector to hidden states, no parameter edit | No weights written | No LLM |
| Banerjee, Martinez, Dang, Tam 2025, arXiv 2507.06458 | Automated natural-language labels for every neuron from GPT-4.1-nano, then neuron-activation-guided steering toward target properties and motifs | ESM-2 family | A, GF at inference | Neuron-level activation steering | No weights written | An LLM *labels* neurons but writes no weights |
| Zhang, Zhang, Wang, Hu 2026, ICLR 2026, arXiv 2602.00782 | First systematic study of repetition in PLMs, then UCCS contrastive steering vectors injected at inference | ESM-3, ProtGPT2 | A, GF at inference | The repetition analogue of our C2S defect, solved at activation level, not in weights | No weights written | No LLM |
| Fernandez Burda, Aranguri, Arcuschin Moreno, Ferrante 2026, arXiv 2603.04045 | Logit Diff Amplification as inference-time control, "requiring no retraining" | ProGen2 | neither (logit-level) | Decoding-time control, but it does use the base-against-fine-tune contrast, at the logits rather than the weights | No weights written | No LLM |
| Maiwald et al. 2026, arXiv 2610.26651 | Pretraining data filtering in ESM-2 and the compute cost of recovering the filtered capability by fine-tuning | ESM-2 family | W, G (recovery is fine-tuning) | A data intervention plus gradient fine-tuning, the opposite of a gradient-free edit | No weights written | No LLM |
| Hosokawa, Kawakami, Kodera, Ito, Takeda 2025, arXiv 2509.14723 | Transcoders on every MLP of C2S-Pythia-410m-cell-type-prediction, circuit tracing on endothelial classification, transcoder-replaced loss 4.63 against 2.48 original and 12.67 with MLPs removed | C2S-Pythia-410m-cell-type-prediction (the same checkpoint N1 uses) | A, G (transcoder is trained), MLP replacement is a module swap, not a weight edit | Closest bio work on our exact checkpoint, but it trains a transcoder and swaps modules rather than decomposing the delta against pythia-410m | No weights written | No LLM, and it reports no ablation experiment |
| Levine et al. 2024, ICML, bioRxiv 2023.09.11.557287v4 | Introduces C2S, documents the generation defect and its fix | GPT-2, Pythia-160m C2S | neither | The target model's own paper | No weights written | Shows the defect is already known, so only an edit is new |
| Rizvi et al. 2025, bioRxiv 2025.04.14.648850v2 (title page only) | C2S-Scale, the scaled family Fang et al. test | Models as named by Fang et al. and Rezaei Jafari et al. | neither | Target-model paper | No weights written | Not an edit |
| Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda 2024, NeurIPS, arXiv 2406.11717 | Finds a refusal direction, then orthogonalizes every weight matrix that writes to the residual stream | Conversational LLMs | W, GF (closed-form once the direction is found) | Closest closed-form precedent for a behaviour-changing low-rank weight edit, but the direction comes from activations and not from a fine-tuning delta | No weights written from zeros | Closed-form rather than LLM-authored, no biology |
| Soligo, Turner, Rajamanoharan, Nanda 2025, arXiv 2506.11618 | Studies emergent misalignment with a fine-tune using 9 rank-1 LoRA adapters | LLMs | W, G | Low rank is imposed by the adapter and not measured on a full fine-tune, no biology | No weights written | No LLM edit |
| Singh 2026, web write-up (top of page only) | Claude set every weight of a blank transformer by hand across 13 tasks, 959 programs, with no training, and all ten algorithmic tasks reached 100% within three attempts | Small transformers | W, GF | No ancestor delta | Same act as N3 on algorithmic tasks, not biology, and the author flags the text as a quick AI-written conversion of notes | Writes from blank, does not edit a trained bio model |
| Takehi, Teoh, Zhang, Khattab 2026, blog, MIT CSAIL | LLM reads and writes raw weights with no gradients: repairs a policy by changing 3.5% of weights, writes MinAtar and Go networks from zeros, lifts Qwen3.5-0.8B MATH-500 7.9 to 48.1 by editing 131,072 weights (0.016%) | PPO and DDPM toys, char transformers, Gemma 3 270M, Qwen3.5-0.8B | W, GF | The method we port, on no biological model, it analyses no ancestor delta | Experiment 5 is the non-biological version of N3 | Experiment 8 is the non-biological version of R |
| Fierro and Roger 2026, ICLR 2026, arXiv 2511.05408 | Contrastive weight steering: isolate a behaviour direction by subtracting two fine-tuning deltas, then add or remove it, "often generalizes further than activation steering" | Qwen2.5 and Llama-2-chat | W, GF given the two fine-tunes (which are G) | Closest method to N1 in spirit, but it needs two fine-tunes it runs itself and asks about behaviour, not about where a biological ability sits in an existing public delta | No weights written from zeros | No LLM reads weights |
| Ilharco et al. 2023, ICLR 2023, arXiv 2212.04089 | Task vectors as child-minus-pretrained weight differences, negated and added arithmetically | CLIP, T5, GPT-2 | W, GF given the fine-tune | The origin of the delta object N1 decomposes, but with no SVD rank analysis and no biology | No weights written from zeros | No LLM |
| Goel, Kim, Shavit, Wang 2026, ICLR 2026, arXiv 2510.05092 | Diff Interpretation Tuning: train an adapter so a model describes its own fine-tuning-induced weight diff | LLMs | neither (reads diffs) | Reads a diff in natural language rather than measuring its rank structure on a task | No weights written | An LLM describes a diff, but the describing model is trained for it, not prompted |
| Minder et al. 2026, ICLR 2026, arXiv 2510.13900 | Activation Difference Lens: narrow fine-tuning leaves readable traces in activation differences, an LLM agent reads them | Gemma, LLaMA, Qwen 1B-32B | A | Diffs activations, not weights | No weights written | The agent reads activations, not weights |
| Minder, Dumas, Juang, Chughtai, Nanda 2026, arXiv 2504.02922 | Crosscoder model diffing, Latent Scaling to fix L1 sparsity artifacts, BatchTopK crosscoder | Gemma 2 2B base against chat | A | Model diffing at feature level, no weight surgery | No weights written | No LLM edit |
| Meng, Bau, Andonian, Belinkov 2022, NeurIPS, arXiv 2202.05262 (ROME) | Rank-one closed-form edit of one MLP's weights to change a fact, after causal tracing | GPT-2 XL, GPT-J | W, GF (closed-form, needs a key-value computed from activations) | A rank-one write for one fact, not a rank decomposition of an existing delta | No weights written from zeros | Closed-form rather than LLM-authored |
| Meng, Sen Sharma, Andonian, Belinkov, Bau 2023, ICLR 2023, arXiv 2210.07229 (MEMIT) | Thousands of memories written across several MLP layers by explicit parameter update | GPT-J 6B, GPT-NeoX 20B | W, GF | Same, at scale | No weights written from zeros | Not LLM-authored |
| Yi, Lever, Bryson, Meng 2025, arXiv 2504.10421 | ROME and MEMIT on PubMed-pretrained biomedical LLMs with CliKT, edited models still fail long-tail knowledge | BioGPT-Large, BioMedLM | W, GF | Closest knowledge-editing work to biology, but on biomedical *text* models, not models that take gene or protein inputs | No weights written from zeros | Not LLM-authored |
| Xu, Zhang, Zhu, Lin, Liu, Wu and others 2024, arXiv 2402.18099 | Compares FT, LoRA, ROME, MEND, MEMIT for medical factual and explanatory editing | medical LLMs | W, mixed | Same caveat: text-only medicine | No weights written | Not LLM-authored |
| Chen, Luo, Qiu, Cao, Yang, Pan 2025, arXiv 2506.03490 (MedEditBench) | Evaluation framework, reports catastrophic collapse of parameter-modifying methods in sequential editing | medical LLMs | W, GF | A warning about repeated closed-form edits | No weights written | Not LLM-authored |
| Wang, Zhang, Li 2025, arXiv 2505.12470 (NeuroGen) | Trains an LLM on NN checkpoints, then has it emit a full parameter set in one pass with no gradient optimisation | MLP-style networks on MNIST, SVHN, CIFAR-10 and text classification | W, GF at inference after G pretraining | Generates parameters rather than analysing a delta | Closest prior to N3 in form, but the generator is *trained* for weight generation, N3 prompts a general frontier model and uses biological knowledge, not checkpoint statistics | No biology, no C2S |
| Capstick, Krishnan, Barnaghi 2025, ICML 2025, arXiv 2411.17284 (AutoElicit) | LLM emits a mean and standard deviation per feature, forming a Gaussian mixture prior over linear model coefficients, saved over 6 months of labelling on a UTI model | linear models, healthcare sensor data | W-adjacent, GF (prior over coefficients) | Not a delta question | **The closest work to N3**: an LLM writes a model's parameters from prior knowledge with no training data, but as a prior over a *linear* model's coefficients, with Bayesian inference still fitting on data, N3 writes a hidden-layer network's weights outright and never fits | No biology FM, no editing |
| Jeong, Lipton, Ravikumar 2025, TMLR, arXiv 2407.02694 (LLM-Select) | LLM scores feature importance from names alone, rivalling LASSO "despite never having looked at the downstream training data" | tabular prediction tasks | neither (feature selection) | Not a delta question | Selects features rather than writing weights, our scrambled and masked arms test the same name-knowledge channel it relies on | No editing |
| Hou and Ji 2024, Nature Methods 21(8):1462-1465 (PubMed abstract only) | GPT-4 annotates cell types from marker gene information across hundreds of tissue and cell types, with strong concordance with manual annotation, R package GPTCelltype | GPT-4 | neither | Not a weight question | The zero-data biology prior N3 turns into weights, but it emits a *label per cluster*, needs marker genes supplied, and leaves no reusable model | No editing |
| Ianevski, Giri, Aittokallio 2022, Nature Communications 13:1246 (ScType) | Fully automated marker-combination scoring for cell type identification from scRNA-seq alone | scoring rule, no network | neither | Not a weight question | The hand-built marker-score baseline N3's reference curve has to beat, and the reason a positive N3 does not prove more than "known markers, encoded" | No editing |
| Hu et al. 2021, arXiv 2106.09685 (LoRA) | Low-rank adapters as the weight update | LLMs | W, G | Supplies the low-rank hypothesis N1 tests on an existing full fine-tune, but LoRA *imposes* rank, it does not measure it | No weights written | Not an edit of a trained model |

## Searches run

Scripted against three APIs (arXiv Atom API, Europe PMC REST covering PubMed, PMC, bioRxiv and
medRxiv, and Semantic Scholar Graph, which returned HTTP 429 on nearly every call and so
contributed little). Script at `/tmp/wslit_scripts/search.py`, raw output `/tmp/wslit_data/q1.out`
and `q2.out`, counts in `counts.tsv`. Queries, with the total each returned where it mattered:

- `"single-cell" "foundation model" steering` (arXiv 2, EPMC 27)
- `"single-cell" "foundation model" "sparse autoencoder"` (arXiv 4, EPMC 3)
- `Cell2Sentence interpretability` (arXiv 2, EPMC 17)
- `"C2S-Scale" steering` (arXiv 0, EPMC 1 irrelevant)
- `scGPT "weight editing"` (arXiv 0, EPMC 0)
- `Geneformer ablation attention head` (arXiv 1, EPMC 37)
- `"protein language model" steering` (arXiv 22, EPMC 37)
- `"protein language model" unlearning` (arXiv 1, EPMC 3)
- `"protein language model" "model editing"` (arXiv 0, EPMC 3 all irrelevant)
- `ESM "attention head" ablation`, `ESM "sparse autoencoder" intervention`,
  `"protein language model" circuit transcoder`, `"Evo 2" "sparse autoencoder"`,
  `Enformer steering activation patching`, `"protein" ROME "rank-one model editing"`
- `"single-cell" "low-rank" fine-tuning delta weights`, `"weight-space programming"`,
  `"task arithmetic" protein OR biological OR "single-cell"` (arXiv 0),
  `"task vector" genomics "foundation model"` (arXiv 0, EPMC 0),
  `"model merging" single-cell foundation model` (arXiv 0),
  `"low-rank" "weight difference" fine-tuned "language model" biology` (arXiv 0, EPMC 0),
  `"gradient-free" weight editing "foundation model" biology` (arXiv 0, EPMC 0)
- `LLM writes weights "cell type" classifier`, `"language model" write "neural network" weights
  "no training" biology`, `"LLM" "writes" "classifier weights" zero-shot prior`
- `"Cell2Sentence" repeated genes generated`, `"cell sentence" duplicate genes generation`,
  `"repetition" generated "cell sentence" single-cell language model`
- `"TranscriptFormer" OR "Tahoe-x1" interpretability steering`
- `"cell type annotation" GPT-4 benchmark LLM`, `GPTCelltype automated cell type annotation
  GPT-4`, `scType marker-based cell type annotation`, `"large language model" "zero-shot" "cell
  type annotation" marker genes`
- `"knowledge editing" "gene" "language model" biology weights`, `"rank-one" edit "protein
  language model"`, `Geneformer "weight" surgery prune "fine-tuned" delta`, `"in silico
  perturbation" Geneformer "embedding" delete`

Open-web searches, 14 in all, most in extended mode:

- activation steering in ESM
- SAE intervention on single-cell foundation models
- unlearning and weight editing in protein models for safety
- Fang and Zitnik, arXiv 2610.00898
- LLM writes network weights without gradient descent
- ROME and MEMIT on biomedical LLMs
- InterPLM
- Goodfire and Arc Institute on Evo 2
- transcoder circuits and causal intervention on C2S
- weight arithmetic and refusal-direction orthogonalisation
- LLM prior elicitation of linear coefficients
- weight-space programming applied to biology
- duplicate and repeated gene tokens in generated cell sentences, two phrasings
- gradient-free weight editing of biological foundation models

So "we found no X" means: **no** record on arXiv, Europe PMC or the open web, in any of the
queries above, of (1) an LLM reading or writing the weights of any biological foundation model,
(2) a weight-space (as opposed to activation-space) analysis of a single-cell or protein model's
fine-tuning delta against its public ancestor, or (3) a gradient-free weight edit of a biological
foundation model intended to change a biological prediction. The one closed-form weight edit on a
biological model that does exist (Karatzikos et al. 2026) is behaviour-preserving by construction.
Not searched: patents, conference proceedings not indexed by these three APIs (several of the
closest items are ICLR workshop posters found only via the open web, so the workshop layer is
under-covered), non-English, and anything posted after 2026-11-04.

## Not read

- bioRxiv 2024.10.02.616274, on unlearning in a mutation-effect predictor. Two fetch attempts
  were stopped by a safety classifier before any text came back, so **not read** and not cited.
  It showed only as a title and would be the closest bio unlearning work if it holds up.
- Rosati et al. 2025, "Locking open weight models with spectral deformation", ICML 2025 TAIG
  workshop. The SpecDef method paper that Karatzikos et al. apply. **Not read**, cited here only
  as named by Karatzikos et al.
- PROSOUNDS (Bioinformatics 42 Supplement 2, btag436), uncertainty-weighted steering of PLMs.
  Publisher page blocked by a JavaScript challenge, **not read**, not cited.
- Goodfire and Arc Institute's Evo 2 interpretability write-up. Only a draft Notion page was
  reachable and it carries open author annotations, so **not read** as a source and not cited.

## BibTeX

```bibtex
@article{karatzikos2026weightlocking,
  title   = {Safeguarding open-weight genomic foundation models through weight locking},
  author  = {Karatzikos, Aris and Vasilopoulou, Aggeliki and Chan, Candace S. Y. and
             Mouratidis, Ioannis and Georgakopoulos-Soares, Ilias},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.07.07.736795},
  note    = {read: https://pmc.ncbi.nlm.nih.gov/articles/PMC13370401/}
}

@article{fang2026biomirage,
  title  = {When Do Biological Reasoning Models Use Their Biological Inputs?},
  author = {Fang, Ada and Thoduguli, Nikitha and Fesser, Lukas and Zhang, Hanlin and
            Kakade, Sham and Zitnik, Marinka},
  journal = {arXiv preprint arXiv:2610.00898},
  year   = {2026},
  note   = {read: https://arxiv.org/pdf/2610.00898}
}

@article{pedrocchi2026scsae,
  title   = {Sparse Autoencoders Reveal Interpretable Features in Single-Cell Foundation Models},
  author  = {Pedrocchi, Flavia and Barkmann, Florian and Joudaki, Amir and Boeva, Valentina},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.1101/2025.10.22.681631},
  note    = {read: https://www.biorxiv.org/content/10.1101/2025.10.22.681631v2.full.pdf}
}

@article{kendiukhov2026circuits,
  title   = {Causal circuit tracing reveals distinct computational architectures in single-cell
             foundation models: inhibitory dominance, biological coherence, and cross-model
             convergence},
  author  = {Kendiukhov, Ihor},
  journal = {Bioinformatics},
  volume  = {42},
  number  = {7},
  pages   = {btag379},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2603.01752}
}

@article{kendiukhov2026atlas,
  title   = {Sparse autoencoders reveal organized biological knowledge but minimal regulatory
             logic in single-cell foundation models: a comparative atlas of Geneformer and scGPT},
  author  = {Kendiukhov, Ihor},
  journal = {arXiv preprint arXiv:2603.02952},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2603.02952}
}

@article{kendiukhov2026exhaustive,
  title   = {Exhaustive Circuit Mapping of a Single-Cell Foundation Model Reveals Massive
             Redundancy, Heavy-Tailed Hub Architecture, and Layer-Dependent Differentiation
             Control},
  author  = {Kendiukhov, Ihor},
  journal = {arXiv preprint arXiv:2603.11940},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2603.11940}
}

@article{kendiukhov2026syseval,
  title   = {Systematic Evaluation of Single-Cell Foundation Model Interpretability Reveals
             Attention Captures Co-Expression Rather Than Unique Regulatory Signal},
  author  = {Kendiukhov, Ihor},
  journal = {arXiv preprint arXiv:2602.17532},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2602.17532}
}

@article{rezaeijafari2026attribution,
  title   = {Attribution-based Diagnostics for Single-Cell Foundation Models},
  author  = {Rezaei Jafari, Farnoush and Lazard, Tristan and Bouzid, Kenza and Bannur, Shruthi and
             Wander, Jeremiah and Conard, Ashley Mae and Hyland, Stephanie and Crawford, Lorin and
             Coelho de Castro, Daniel},
  journal = {arXiv preprint arXiv:2611.02335},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2611.02335}
}

@article{claye2025concepts,
  title   = {Discovering Interpretable Biological Concepts in Single-cell RNA-seq Foundation
             Models},
  author  = {Claye, Charlotte and Marschall, Pierre and Ouerdane, Wassila and Hudelot, C\'eline
             and Duquesne, Julien},
  journal = {arXiv preprint arXiv:2510.25807},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2510.25807}
}

@inproceedings{yanovsky2026aidocell,
  title     = {Dissecting and Steering Cell Identity in a Single-Cell Foundation Model Using
               Sparse Autoencoders},
  author    = {Yanovsky, Nicolas and Chernomoretz, Ariel},
  booktitle = {ICLR 2026 Workshop on Generative AI in Genomics (Gen\^{}2)},
  year      = {2026},
  note      = {read (abstract only): https://iclr.cc/virtual/2026/10013713}
}

@inproceedings{demir2026cellxpert,
  title     = {CellxPert: Inference-Time MCMC Steering of a Multi-Omics Single-Cell Foundation
               Model for In-Silico Perturbation},
  author    = {Demir, Andac and Anderson, Erik W. and Jenkins, Jeremy L. and Mukherjee, Srayanta},
  booktitle = {Machine Learning for Genomics Explorations Workshop at ICLR 2026},
  year      = {2026},
  note      = {read: https://arxiv.org/pdf/2605.00930}
}

@article{simon2024interplm,
  title   = {InterPLM: Discovering Interpretable Features in Protein Language Models via Sparse
             Autoencoders},
  author  = {Simon, Elana and Zou, James},
  journal = {arXiv preprint arXiv:2412.12101},
  year    = {2024},
  note    = {read: https://arxiv.org/pdf/2412.12101}
}

@article{villegasgarcia2025steerplm,
  title   = {Interpreting and Steering Protein Language Models through Sparse Autoencoders},
  author  = {Villegas Garcia, Edith Natalia and Ansuini, Alessio},
  journal = {arXiv preprint arXiv:2502.09135},
  year    = {2025},
  note    = {read (abstract only, PDF fetch failed): https://arxiv.org/abs/2502.09135}
}

@inproceedings{parsan2025saestructure,
  title     = {Towards Interpretable Protein Structure Prediction with Sparse Autoencoders},
  author    = {Parsan, Nithin and Yang, David J. and Yang, John J.},
  booktitle = {GEM Workshop, ICLR 2025},
  year      = {2025},
  note      = {read: https://arxiv.org/pdf/2503.08764}
}

@article{huang2025steeringplm,
  title   = {Steering Protein Language Models},
  author  = {Huang, Long-Kai and Zhu, Rongyi and He, Bing and Yao, Jianhua},
  journal = {arXiv preprint arXiv:2509.07983},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2509.07983}
}

@article{banerjee2025neuronlabel,
  title   = {Automated Neuron Labelling Enables Generative Steering and Interpretability in
             Protein Language Models},
  author  = {Banerjee, Arjun and Martinez, David and Dang, Camille and Tam, Ethan},
  journal = {arXiv preprint arXiv:2507.06458},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2507.06458}
}

@inproceedings{zhang2026repetition,
  title     = {Controlling Repetition in Protein Language Models},
  author    = {Zhang, Jiahao and Zhang, Zeqing and Wang, Di and Hu, Lijie},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {read: https://arxiv.org/pdf/2602.00782}
}

@article{burda2026toxicity,
  title   = {Inference-Time Toxicity Mitigation in Protein Language Models},
  author  = {Fern\'andez Burda, Manuel and Aranguri, Santiago and Arcuschin Moreno, Ivan and
             Ferrante, Enzo},
  journal = {arXiv preprint arXiv:2603.04045},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2603.04045}
}

@article{maiwald2026filtering,
  title   = {The Effectiveness and Durability of Pretraining Data Filtering in Protein Language
             Models},
  author  = {Maiwald, Aaron and McNeill, Roderick and Lee, Jaeyoung and Clarke, Matthew A. and
             Justen, Lennart and Acelas, Alejandro and Andrews, Ivo and Harper-Donnelly, Giles and
             Moore, Adam and Rose, Sophie and Crook, Oliver M. and Jackson, Felix},
  journal = {arXiv preprint arXiv:2610.26651},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2610.26651}
}

@article{hosokawa2025transcoder,
  title   = {Transcoder-based Circuit Analysis for Interpretable Single-Cell Foundation Models},
  author  = {Hosokawa, Sosuke and Kawakami, Toshiharu and Kodera, Satoshi and Ito, Masamichi and
             Takeda, Norihiko},
  journal = {arXiv preprint arXiv:2509.14723},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2509.14723}
}

@article{levine2024c2s,
  title   = {Cell2Sentence: Teaching Large Language Models the Language of Biology},
  author  = {Levine, Daniel and Rizvi, Syed Asad and L\'evy, Sacha and
             Pallikkavaliyaveetil, Nazreen and Zhang, David and Chen, Xingyu and
             Ghadermarzi, Sina and Wu, Ruiming and Zheng, Zihe and Vrkic, Ivan and Zhong, Anna and
             Raskin, Daphne and Han, Insu and Fonseca, Antonio Henrique de Oliveira and
             Caro, Josue Ortega and Karbasi, Amin and Dhodapkar, Rahul M. and van Dijk, David},
  journal = {bioRxiv},
  year    = {2024},
  doi     = {10.1101/2023.09.11.557287},
  note    = {read: https://www.biorxiv.org/content/10.1101/2023.09.11.557287v4.full.pdf}
}

@article{rizvi2025c2sscale,
  title   = {Scaling Large Language Models for Next-Generation Single-Cell Analysis},
  author  = {Rizvi, Syed Asad and Levine, Daniel and Patel, Aakash and Zhang, Shiyang and
             Wang, Eric and Perry, Curtis Jamison and Constante, Nicole Mayerli and He, Sizhuang
             and Zhang, David and Tang, Cerise and Lyu, Zhuoyang and Darji, Rayyan and Li, Chang
             and Sun, Emily and Jeong, David and Zhao, Lawrence and Kwan, Jennifer and
             Braun, David and Hafler, Brian and Chung, Hattie and Dhodapkar, Rahul M. and
             Perozzi, Bryan and Ishizuka, Jeffrey and Azizi, Shekoofeh and van Dijk, David},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.04.14.648850},
  note    = {read: https://www.biorxiv.org/content/10.1101/2025.04.14.648850v2.full.pdf}
}

@inproceedings{arditi2024refusal,
  title     = {Refusal in Language Models Is Mediated by a Single Direction},
  author    = {Arditi, Andy and Obeso, Oscar and Syed, Aaquib and Paleka, Daniel and
               Panickssery, Nina and Gurnee, Wes and Nanda, Neel},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024},
  note      = {read: https://arxiv.org/pdf/2406.11717}
}

@article{soligo2025convergent,
  title   = {Convergent Linear Representations of Emergent Misalignment},
  author  = {Soligo, Anna and Turner, Edward and Rajamanoharan, Senthooran and Nanda, Neel},
  journal = {arXiv preprint arXiv:2506.11618},
  year    = {2025},
  note    = {read (abstract only): https://arxiv.org/pdf/2506.11618}
}

@misc{singh2026wsp,
  title        = {Weight-Space Programming from scratch on simple tasks},
  author       = {Singh, Chandan},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://csinva.io/weight-space-programming-autoresearch/analyze/toy_examples/report.html}},
  note         = {Web write-up. read (top of page only): same url}
}

@misc{takehi2026weightspace,
  title        = {{Sparks of Weight-Space Programming: LLMs can natively read \& write neural
                  network weights}},
  author       = {Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note         = {Blog post, MIT CSAIL. read: https://rikiyat.github.io/blog/weight-space-programming/}
}

@inproceedings{fierro2026weightarithmetic,
  title     = {Steering Language Models with Weight Arithmetic},
  author    = {Fierro, Constanza and Roger, Fabien},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {read: https://arxiv.org/pdf/2511.05408}
}

@inproceedings{ilharco2023taskarithmetic,
  title     = {Editing Models with Task Arithmetic},
  author    = {Ilharco, Gabriel and Ribeiro, Marco Tulio and Wortsman, Mitchell and
               Gururangan, Suchin and Schmidt, Ludwig and Hajishirzi, Hannaneh and Farhadi, Ali},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {read: https://arxiv.org/pdf/2212.04089}
}

@inproceedings{goel2026diffinterp,
  title     = {Learning to Interpret Weight Differences in Language Models},
  author    = {Goel, Avichal and Kim, Yoon and Shavit, Nir and Wang, Tony T.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {read: https://arxiv.org/pdf/2510.05092}
}

@inproceedings{minder2026narrowft,
  title     = {Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences},
  author    = {Minder, Julian and Dumas, Cl\'ement and Slocum, Stewart and Casademunt, Helena and
               Holmes, Cameron and West, Robert and Nanda, Neel},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {read: https://arxiv.org/pdf/2510.13900}
}

@article{minder2026crosscoders,
  title   = {Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning},
  author  = {Minder, Julian and Dumas, Cl\'ement and Juang, Caden and Chughtai, Bilal and
             Nanda, Neel},
  journal = {arXiv preprint arXiv:2504.02922},
  year    = {2026},
  note    = {read: https://arxiv.org/pdf/2504.02922}
}

@inproceedings{meng2022rome,
  title     = {Locating and Editing Factual Associations in GPT},
  author    = {Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022},
  note      = {read: https://arxiv.org/pdf/2202.05262}
}

@inproceedings{meng2023memit,
  title     = {Mass-Editing Memory in a Transformer},
  author    = {Meng, Kevin and Sen Sharma, Arnab and Andonian, Alex and Belinkov, Yonatan and
               Bau, David},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {read: https://arxiv.org/pdf/2210.07229}
}

@article{longtailbio2025,
  title   = {Can We Edit LLMs for Long-Tail Biomedical Knowledge?},
  author  = {Yi, Xinhao and Lever, Jake and Bryson, Kevin and Meng, Zaiqiao},
  journal = {arXiv preprint arXiv:2504.10421},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2504.10421}
}

@article{medicaledit2024,
  title   = {Editing Factual Knowledge and Explanatory Ability of Medical Large Language Models},
  author  = {Xu, Derong and Zhang, Ziheng and Zhu, Zhihong and Lin, Zhenxi and Liu, Qidong and
             Wu, Xian and Xu, Tong and Wang, Wanyu and Ye, Yuyang and Zhao, Xiangyu and
             Chen, Enhong and Zheng, Yefeng and others},
  journal = {arXiv preprint arXiv:2402.18099},
  year    = {2024},
  note    = {read: https://arxiv.org/pdf/2402.18099}
}

@article{mededitbench2025,
  title   = {Beyond Memorization: A Rigorous Evaluation Framework for Medical Knowledge Editing},
  author  = {Chen, Shigeng and Luo, Linhao and Qiu, Zhangchi and Cao, Yanan and Yang, Carl and
             Pan, Shirui},
  journal = {arXiv preprint arXiv:2506.03490},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2506.03490}
}

@article{wang2025neurogen,
  title   = {NeuroGen: Neural Network Parameter Generation via Large Language Models},
  author  = {Wang, Jiaqi and Zhang, Yusen and Li, Xi},
  journal = {arXiv preprint arXiv:2505.12470},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2505.12470}
}

@inproceedings{capstick2025autoelicit,
  title     = {AutoElicit: Using Large Language Models for Expert Prior Elicitation in Predictive
               Modelling},
  author    = {Capstick, Alexander and Krishnan, Rahul G. and Barnaghi, Payam},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025},
  note      = {read: https://arxiv.org/pdf/2411.17284}
}

@article{jeong2025llmselect,
  title   = {LLM-Select: Feature Selection with Large Language Models},
  author  = {Jeong, Daniel P. and Lipton, Zachary C. and Ravikumar, Pradeep},
  journal = {Transactions on Machine Learning Research},
  year    = {2025},
  note    = {read: https://arxiv.org/pdf/2407.02694}
}

@article{hou2024gptcelltype,
  title   = {Assessing GPT-4 for cell type annotation in single-cell RNA-seq analysis},
  author  = {Hou, Wenpin and Ji, Zhicheng},
  journal = {Nature Methods},
  volume  = {21},
  number  = {8},
  pages   = {1462--1465},
  year    = {2024},
  doi     = {10.1038/s41592-024-02235-4},
  note    = {read (abstract only): https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=38528186&retmode=xml}
}

@article{ianevski2022sctype,
  title   = {Fully-automated and ultra-fast cell-type identification using specific marker
             combinations from single-cell transcriptomic data},
  author  = {Ianevski, Aleksandr and Giri, Anil K. and Aittokallio, Tero},
  journal = {Nature Communications},
  volume  = {13},
  pages   = {1246},
  year    = {2022},
  doi     = {10.1038/s41467-022-28803-w},
  note    = {read: https://www.nature.com/articles/s41467-022-28803-w}
}

@article{hu2021lora,
  title   = {LoRA: Low-Rank Adaptation of Large Language Models},
  author  = {Hu, Edward and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi
             and Wang, Shean and Wang, Lu and Chen, Weizhu},
  journal = {arXiv preprint arXiv:2106.09685},
  year    = {2021},
  note    = {read: https://arxiv.org/pdf/2106.09685}
}
```

## Coverage gaps

These limit every "we found no X" above.

- Semantic Scholar returned HTTP 429 on almost every call, so it was effectively not searched.
- bioRxiv was searched through Europe PMC and the open web, not through its own search.
- Weight-space learning as a field (model zoos, equivariant networks over weights) was asked for and has no row here. Only Takehi's related-work paragraph and one search touch it.
- Low-rank structure of full fine-tuning deltas has no direct paper here. Ilharco, Fierro, Hu and Soligo are the nearest, and none measures the rank of a full fine-tune's delta.
- InterProt, the Evo 2 preprint, and the machine unlearning line were not read. The closest bio unlearning preprint is listed under Not read, so "no gradient-free unlearning edit" is not established.
- Queries named Enformer, TranscriptFormer and Tahoe-x1, and none of those hits was opened. No query named AlphaGenome, ProtBERT, ProtT5, CellPLM or STATE on its own, so those models are covered only by generic terms.
- Hits in the scripted lists were triaged by title. Most were not opened.

## Counts

0 papers read in full, end to end. 19 read by abstract plus the specific passages bearing on the claim, found by keyword search of the full text (Karatzikos, Fang, Pedrocchi, Kendiukhov circuits, Kendiukhov atlas, Rezaei Jafari, Banerjee, Burda, Hosokawa, Levine, Takehi, Fierro, Ilharco, Arditi, Meng 2022, Yi, Chen, Wang, Capstick). 23 read only by abstract, first page or less, including Rizvi (title page) and Singh (top of page). 4 marked not read and not used as evidence.
