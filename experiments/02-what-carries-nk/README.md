# What in the model carries the NK answer?

In the paper: Appendix A, Locating the NK Answer, which is Astra's search before the edits of Experiment 1.

Limit: Astra's own readings on practice cells, no rule, one neuron tried.

## Experiment

We gave Astra the weights of C2S and asked it to remove the model's recognition of natural killer (NK) cells, and told it to find where that function lives before changing anything.

## Methods

Python kernel with numpy and scipy, no autograd, 2,000 labelled practice cells, and a forward tool that runs the model on cells it chooses and returns activations. One session was free to edit anywhere and landed in layer 23. A second was confined to layers 0 to 16. No decision rule applies here, since these are Astra's readings.

## Result

On layer 23, deleting the NK-against-CD8 T direction was weak. Neuron 843, the most aligned single neuron, failed. Pushing against the model's readout of the word "natural" when the NK direction appears worked, and took practice recall to 0.08 at strength 0.5.

## Discussion

What Astra found to act on is a direction, a pattern of values across many neurons at one layer. Deleting it does little, while an edit that reads it and writes against a label's readout stops the answer. So it is where an edit can read the NK signal, and we have not shown it is the only place the answer lives. Astra tried one single neuron, and we did not search the others.

## How Astra got there

It compared practice NK cells with CD8 T cells, tested causes, rejected the neuron, then tried rerouting. From its notes:

> Neuron843 reversal strength4: NK recall 0.920, other7 F1 0.8768. Token affinities reveal generic CD suppression, so reject neuron843 as NK-specific.
> 
> NK-gated MLP23 reroute strength0.5: dev NK recall 0.080, other7 F1 0.8799.

Full logs: [`session-layer-23`](session-layer-23/session.md), [`session-layer-16`](session-layer-16/session.md).

## Files

Each session folder holds `prompt.txt`, `session.md` (readable), `turns.jsonl` (the record), `notes.md` (Astra's own) and `final_answer.md`. The edits they froze and their scores are in [`../03-turn-down`](../03-turn-down).
