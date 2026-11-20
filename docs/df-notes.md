# Deep Fingerprinting (DF): reading notes tied to the code

Paper: Sirinam, Imani, Juarez, Wright, *Deep Fingerprinting: Undermining Website
Fingerprinting Defenses with Deep Learning*, CCS 2018. Section/figure numbers below
refer to it. Code: `src/df_repro/` (`data.py`, `model.py`, `train.py`).

## 1. The task in one paragraph

A website-fingerprinting (WF) attacker watches only the encrypted Tor traffic between
a client and its entry relay. A page load becomes a *trace*. DF keeps only the
**direction** of each cell: +1 outgoing, -1 incoming (Sec. 5.1.1; the authors found packet
sizes added nothing). The attacker trains a classifier that maps a trace to one of N
sites (closed world). Accuracy = fraction of test traces labelled with the right site.

**Important: this repo does not use DF's own dataset.** The DF authors' Google Drive links
are dead, so we train on the public KU Leuven / AWF dataset of Rimmer et al. (NDSS 2018):
`tor_100w_2500tr.npz`, 100 sites x ~2,500 traces (249,983 total), already 5000 cells wide.
The DF paper used 95 sites x 1,000 traces collected by the DF authors. Different sites,
more traces per site, different crawl and Tor Browser version. So our accuracy is only
**approximately** comparable with the paper's 98.3%; it is not an exact reproduction.

## 2. Data representation (`data.py`)

* Every trace is forced to **5000 entries**: shorter ones are zero-padded, longer ones are
  cut (`fix_length`; the AWF file is already 5000 wide, so this is a no-op here). 5000 was picked by the authors from a search over 500-7000 (Table 1);
  only 8,121 of 95,000 traces exceeded it. Consequence: the model never sees what happens
  after the first 5000 cells, and 0 (padding) is a third symbol the net can use to infer
  trace length.
* Shape into the network: `[batch, 1, 5000]` (a 1-D signal with one channel). The paper tried
  50x100 2-D input and found it slightly worse and much slower (App. A).
* Split: stratified 8:1:1 train/valid/test (Sec. 5.2), fixed seed (`SPLIT_SEED = 0`).
  The AWF file ships as one pool, so `stratified_split` shuffles each site's traces and cuts
  them 80/10/10 (about 2000/250/250 per site). I kept the DF paper's proportions rather than
  inventing new ones; with 2,500 traces per site the validation and test sets are large
  enough (about 25,000 traces each) for a tight accuracy estimate.
* The file stores a pickled numpy object array of site names. `load_npz` reads it with a
  whitelisting unpickler instead of `allow_pickle=True`, since the file comes from the internet.

## 3. The model, stage by stage (`model.py`)

Input `[B,1,5000]`, four *blocks*, then two fully-connected layers, then one output per site (95 in the paper, 100 here).

**Block** = `Conv, BatchNorm, activation, Conv, BatchNorm, activation, MaxPool, Dropout(0.1)`.

| Block | filters | length in -> out | activation |
|---|---|---|---|
| 1 | 32  | 5000 -> 1250 | ELU |
| 2 | 64  | 1250 -> 313  | ReLU |
| 3 | 128 | 313 -> 79    | ReLU |
| 4 | 256 | 79 -> 20     | ReLU |

* **Convolution (kernel 8)**: a filter slides along the trace and fires when a local
  pattern of 8 consecutive directions appears, e.g. "a burst of incoming cells right after a
  short outgoing request". Early filters detect tiny patterns; later ones, looking at
  already-shrunk sequences, respond to larger structure (bursts of bursts). The number of
  filters doubles per block (32 -> 256) because deeper layers need to represent more
  combinations.
* **BatchNorm** after every conv and FC layer: rescales activations per mini-batch so training
  is faster and more stable, and acts as mild regularisation.
* **ELU in block 1, ReLU after**: the input contains negative numbers (incoming = -1). ReLU
  would zero every negative pre-activation and throw that information away right at the
  start; ELU keeps a smooth negative branch. After the first block the signal is learned
  features, so plain ReLU is fine.
* **Max pooling (size 8, stride 4)**: keeps the strongest response in each window and shrinks
  the sequence about 4x per block. This also gives some tolerance to small shifts in *where*
  a pattern occurs (traces are not aligned in time).
* **Dropout 0.1 after each pool**: lightly randomly disables features while training.
* **Flatten**: 256 channels x 20 positions = 5120 numbers (`DF.n_flat`).
* **FC 512 -> BN -> ReLU -> Dropout 0.7 -> FC 512 -> BN -> ReLU -> Dropout 0.5**: the
  classifier on top of the features. Dropout is heaviest here because the authors saw
  over-fitting arise mostly in the FC layers.
* **Output**: one logit per site; softmax + cross-entropy is `F.cross_entropy` in `train.py`.

Training (`train.py`): Adamax, lr 0.002, batch 128, 30 epochs (Table 1), categorical
cross-entropy. The model sees the *validation* set after each epoch only to log it; the
test set is evaluated once at the end with the final weights.

## 4. Why DF differs from the earlier CNN attack (AWF, Rimmer et al.), Sec. 5.3

1. **Deeper basic block**: two convs per pool (VGG-style) rather than one, so the network
   can be deeper without the sequence collapsing after a few pools.
2. **Filters grow with depth** instead of a constant 32 everywhere.
3. **ELU at the input side** instead of ReLU everywhere (sign information).
4. **Dropout and BatchNorm placed as in modern vision nets**: AWF puts dropout directly on
   the raw input, which can delete informative cells.
5. **Fully-connected head** (two FC layers) before the output, instead of connecting the
   last pooling layer straight to the classes.

The paper's claim is that these design choices (not just "using a CNN") explain DF's
edge, especially against WTF-PAD.

## 5. Assumptions in DF's evaluation (what the course project will probe)

* **Closed world**: every test trace is from one of the monitored sites. (Open world is a
  separate section in the paper; out of scope here.)
* **Homepages only**: each trace is a visit to a site's front page, not a browsing session.
* **Single-tab, one page load per trace**, cleanly segmented; the attacker knows where a trace
  starts and ends.
* **Same crawler, same time window, same machines, same Tor Browser version** for train and
  test; sites were visited in interleaved batches precisely so train and test come from
  the same period (Sec. 4). No concept drift between train and test.
* **Balanced classes**: exactly 1,000 traces per site in the DF set (about 2,500 in AWF), each site equally likely. Real users
  visit sites with very unequal frequency.
* **Cleaned data**: corrupted/short traces (<50 packets) and sites with <1,000 good visits
  were dropped; the 95 are survivors of an Alexa-top-100 crawl (AWF similarly uses popular sites).
* **Large training set** (800 per site); the paper shows accuracy falls off with fewer.
* **Test traces are drawn from the same random split as train**: with IID splitting,
  near-duplicate loads of the same page on the same day can land on both sides.
* **Only direction used**, trace truncated at 5000 cells.

## 6. Ambiguities in the paper and the choice made here

| Question | Choice | Why |
|---|---|---|
| Table 1 says `[Filter, Pool, Stride] = [8, 8, 4]`, Fig. 8 gives conv kernel 8 and pool 8 but no strides or padding | conv stride 1; pool size 8 with **stride 4**; "same" padding for both | Matches the published layer sizes (4 pools -> 20 positions) and my recollection of the authors' Keras code; without stride 4 the flatten size would be far smaller. Padding follows Keras `same` semantics (`MaxPoolSame`, `padding="same"` conv). |
| Which stride is the 4? | pooling stride | The conv stride is not otherwise mentioned. |
| BN momentum / epsilon, weight init | Keras defaults (eps 1e-3, momentum 0.99 = PyTorch 0.01; Glorot uniform, zero bias) | Paper silent; original used Keras. |
| Adamax betas / eps | PyTorch defaults | Paper gives only the lr. |
| Loss | cross-entropy on softmax | "Softmax output"; loss not named. |
| Dataset | AWF `tor_100w_2500tr.npz` (100 sites) instead of DF's 95-site set | DF's links are dead. Comparison to 98.3% is approximate. |
| Split | One pool, stratified 8:1:1, seed 0 | Paper's proportions; the file has no predefined split. |
| Which weights are tested | final epoch (30), no best-checkpoint selection | Avoids test-set or val-set selection effects; the paper's Fig. 4 reports per epoch count. |
| Input values | `sign()` then int8 | The released data is already +-1/0 (int16); int8 halves memory (250k x 5000 = 1.25 GB). |
| Mixed precision | not used | Fits in 4 GB at batch 128 in fp32 (see README for measured peak). |
| Data shuffling / last partial batch | reshuffled each epoch; batches of one sample skipped | BatchNorm cannot train on one sample. |

## 7. Follow-up ideas (not built)

Other files on the same host (https://tor-wf-dl.distrinet-research.be/files/) that later phases
would use. Not downloaded yet:

* `tor_open_400000w.npz`: open-world set (monitored sites plus a large unmonitored pool),
  for the open-world / realistic base-rate experiment.
* `tor_time_test*` files: traces collected days to weeks after the training crawl, for
  time-drift (train early, test late) experiments.

Ideas:

* **Open world with realistic base rates**: keep the 95 monitored classes, add the paper's
  unmonitored traces, and report precision/recall as the unmonitored:monitored ratio grows
  (the paper's 20,000 vs 9,500 test mix is a very high prior of monitored visits).
* **Temporal split** instead of IID (train on early visits, test on late ones).
* **Fewer training traces per site**, and **class-imbalanced** test sets.
* **Truncation sensitivity**: shorter inputs (500-2000 cells) to see how early the page is
  identifiable.
* **Cross-dataset test**: train on this crawl, test on another public Tor dataset.
* **Per-class error analysis** to see which sites are confusable.
