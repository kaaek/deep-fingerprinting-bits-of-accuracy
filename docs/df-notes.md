# Deep Fingerprinting: notes tied to the code

This note explains the DF paper and how `src/df_repro/` implements it. The paper is Sirinam, Imani, Juarez and Wright, *Deep Fingerprinting: Undermining Website Fingerprinting Defenses with Deep Learning*, CCS 2018. Section numbers below refer to it.

## 1. The task

A website fingerprinting attacker watches the encrypted traffic between a Tor user and the entry relay. The attacker cannot read the content. The attacker only sees packets going out and coming in.

One page load is one **trace**. DF keeps only the direction of each packet: +1 for outgoing, -1 for incoming (Sec. 5.1.1). The authors found that packet sizes added nothing.

The attacker trains a classifier that maps a trace to one of N sites. In the **closed world** every test trace comes from one of those N sites. Accuracy is the share of test traces labelled with the right site.

I do not use DF's own dataset. Its download links are dead. I use the AWF dataset of Rimmer et al. (NDSS 2018) instead.

| | DF paper | This project |
|---|---|---|
| Sites | 95 | 100 |
| Traces per site | 1,000 | about 2,500 |
| Total traces | 95,000 | 249,983 |
| Reported accuracy | 98.3% | 99.52% (mean of 3 seeds) |

The crawls, sites and Tor Browser versions differ. So the two accuracies are close but not directly comparable.

## 2. Data flow (`data.py`)

```mermaid
flowchart LR
    F["npz file<br/>int16 5000 wide"] --> L["fix_length<br/>sign, pad or cut to 5000"]
    L --> X["int8 matrix<br/>n x 5000"]
    X --> S["stratified_split<br/>seed, per site 80/10/10"]
    S --> TR["train<br/>199,983"]
    S --> VA["valid<br/>25,000"]
    S --> TE["test<br/>25,000"]
    TR --> IN["to_input<br/>float, shape batch x 1 x 5000"]
```

What each step does:

- Every trace is forced to 5,000 entries. Shorter traces are padded with 0. Longer ones are cut. The AWF file is already 5,000 wide, so this changes nothing here.
- The model never sees anything after the first 5,000 cells. The padding value 0 acts as a third symbol, so the network can learn trace length.
- The network input has shape `[batch, 1, 5000]`: a 1-D signal with one channel.
- `stratified_split` shuffles the traces of each site with the seed. It cuts each site 80/10/10. That gives about 2,000 / 250 / 250 traces per site. These are the paper's proportions (Sec. 5.2).
- The split depends on `--seed`. Seed 0 gives the split used in all my early runs.
- The label array is a pickle from the internet. `load_npz` reads it with a whitelisting unpickler.

## 3. The model, stage by stage (`model.py`)

```mermaid
flowchart TB
    I["Input 1 x 5000"] --> B1["Block 1: 32 filters, ELU<br/>5000 to 1250"]
    B1 --> B2["Block 2: 64 filters, ReLU<br/>1250 to 313"]
    B2 --> B3["Block 3: 128 filters, ReLU<br/>313 to 79"]
    B3 --> B4["Block 4: 256 filters, ReLU<br/>79 to 20"]
    B4 --> FL["Flatten<br/>256 x 20 = 5120"]
    FL --> F1["FC 512, BN, ReLU, Dropout 0.7"]
    F1 --> F2["FC 512, BN, ReLU, Dropout 0.5"]
    F2 --> OUT["Linear to N logits<br/>N = 100, or 101 for Standard"]
```

Pseudocode for the whole forward pass:

```text
function DF_forward(x):                 # x: batch x 1 x 5000
    for b in 1..4:
        f = filters[b]                  # 32, 64, 128, 256
        act = ELU if b == 1 else ReLU
        x = act(BatchNorm(Conv(x, f, kernel=8)))
        x = act(BatchNorm(Conv(x, f, kernel=8)))
        x = MaxPool(x, size=8, stride=4)
        x = Dropout(x, 0.1)
    x = flatten(x)                      # 5120 numbers
    x = Dropout(ReLU(BatchNorm(Linear(x, 512))), 0.7)
    x = Dropout(ReLU(BatchNorm(Linear(x, 512))), 0.5)
    return Linear(x, N)                 # logits, not probabilities
```

The parts, in plain words:

- **Convolution (kernel 8).** A filter slides along the trace. It fires when a pattern of 8 consecutive directions appears, for example a burst of incoming cells after a short request. Later blocks see shrunk sequences, so they respond to larger structure.
- **BatchNorm.** It rescales the activations of each mini-batch. Training is faster and more stable.
- **ELU in block 1, ReLU after.** The input has negative values (incoming = -1). ReLU would zero every negative pre-activation. ELU keeps a smooth negative branch.
- **Max pooling (size 8, stride 4).** It keeps the strongest response in each window. It also shrinks the length by about 4 per block, and it tolerates small shifts in time.
- **Dropout.** It switches off random features during training. It is strongest (0.7 and 0.5) in the fully connected layers, where the authors saw most over-fitting.
- **Output.** One **logit** (raw score) per site. The softmax lives in the loss, `F.cross_entropy` in `train.py`. The open-world code applies softmax itself.

### Training (`train.py`)

```text
seed_everything(seed)                       # weights, dropout, shuffle
train, valid, test = load_splits(npz, seed)
model = DF(n_classes)
opt = Adamax(model, lr=0.002)
for epoch in 1..30:
    shuffle train traces
    for each batch of 128 (skip a batch of size 1):
        loss = cross_entropy(model(batch), labels)
        update model with opt
    log valid accuracy and loss
    log train accuracy on the first 10,000 train traces (eval mode)
test_accuracy = accuracy(model, test)       # once, final weights
save weights and metrics.json
```

I take the final-epoch weights. I do not pick the best checkpoint, so the test set cannot leak into the choice. The Standard model is the one exception: it keeps the best validation epoch.

## 4. Why DF beats the earlier CNN attack (Sec. 5.3)

The earlier attack is AWF (Rimmer et al.). DF differs in five ways:

1. Two convolutions per pooling step, not one. The network gets deeper without the sequence collapsing.
2. The number of filters grows with depth (32 to 256), not a constant 32.
3. ELU at the input side, not ReLU everywhere.
4. Dropout and BatchNorm placed as in modern vision networks. AWF puts dropout on the raw input, which can delete useful cells.
5. Two fully connected layers before the output.

The paper claims these choices, and not just "using a CNN", explain DF's edge against defenses such as WTF-PAD.

## 5. Assumptions in DF's evaluation

These are what the course project relaxes. Status shows where each stands.

| Assumption | Meaning | Status |
|---|---|---|
| Closed world | Every test trace is from a monitored site. | Relaxed: open world (`open-world.md`) |
| Same time window | Train and test come from the same crawl period. | Relaxed: time drift (`open-world.md`, section 7) |
| Balanced classes | Each site is equally likely. Real users are very unequal. | Not tested |
| Large training set | 800 traces per site in the paper, 2,000 here. Accuracy falls with fewer. | Not tested |
| IID split | Train and test are random cuts of one pool. Near-duplicate loads can land on both sides. | Not tested |
| Homepages only | One front-page visit per trace, one tab, cleanly cut. | Not tested |
| Clean data | Short traces (under 50 packets) and weak sites were dropped. | Not tested |
| Direction only | Packet sizes and timing are ignored, traces cut at 5,000 cells. | Not tested |

## 6. Ambiguities in the paper and my choices

| Question | My choice | Why |
|---|---|---|
| Table 1 gives `[8, 8, 4]` for filter, pool and stride. Fig. 8 gives no padding. | Conv stride 1. Pool size 8, stride 4. "same" padding for both. | This gives the published sizes (4 pools to 20 positions). It matches my memory of the authors' Keras code. |
| BatchNorm epsilon and momentum, weight init | Keras defaults: eps 1e-3, momentum 0.01 in PyTorch terms, Glorot uniform, zero bias | The paper is silent, and the original used Keras. |
| Adamax betas and epsilon | PyTorch defaults | The paper gives only the learning rate. |
| Loss | Cross-entropy on softmax | The paper does not name the loss. |
| Split | One pool, stratified 8:1:1 per seed | The file has no predefined split. |
| Which weights I test | Final epoch | No checkpoint selection. |
| Input type | `sign()` then int8 | The data is already +1, -1 and 0. int8 halves memory (250k x 5000 is 1.25 GB). |
| Mixed precision | Not used | fp32 at batch 128 peaks at 1.1 GB, which fits in 4 GB. |
| Last partial batch | Skipped if it has one sample | BatchNorm cannot train on one sample. |

`MaxPoolSame` in `model.py` copies Keras `padding="same"`. It pads with minus infinity so that padding never wins the max.

## 7. Where the open questions went

The ideas I listed in the first version of this note are now mostly done or planned:

- Open world with realistic base rates: done. See `open-world.md`.
- Time-based split: done. See `open-world.md`, section 7.
- Per-site error analysis: done. See `results.md`, section 5.
- Fewer training traces, imbalanced test sets, shorter inputs, cross-dataset test: not started. `README.md` ranks them under "What to do next".
