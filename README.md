# Paired Sampling Sensitivity Analysis (PSSA)

Code for **How Cross-Class Sampling Dependence Affects Classifier Ranking Stability in Few-Shot Object Recognition**

When recordings share a session index across objects, two samplers can pick exactly the same distribution of frames for each object and still produce different classifier rankings. PSSA compares classifiers on the same support sets and queries. It bounds their expected accuracy difference under a common sampling rule, then checks whether one classifier retains its lead across all admissible rules.

The repository contains the method, experiment drivers, synthetic examples and tests. Supply your own features and candidate scores. The examples require no dataset, pretrained weights, external classifiers or network access after installation.

## Run from a fresh checkout

Use Python 3.10 or later. Run the commands below from the repository root, preferably in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m examples.synthetic_example
python -m experiments.higher_order_validation
python -m pytest -q
```

The synthetic example uses the five-way joint model and the ten-class uniform-subset model in Algorithm 1. It prints the interaction, its Monte Carlo standard error and a paired gap interval for each allocation. The independent theory check enumerates assignments for two to six classes, including tied scores. The tests also check finite-pool risk, attainable distributions, threshold decisions and held-out evaluation.

For library use, run `python -m pip install .`. The core package needs NumPy and SciPy. The original `import paired_sampling` API is preserved through a small import module. Keep the package alongside it when using the source directly. Experiment scripts and tests run from the checkout.

## Run PSSA

For a quick check, run the following from the repository root. For each sampling rule, the gain compares balanced and concentrated frame allocations. The example checks the decomposition in Eq. (6).

```python
import numpy as np
from examples.synthetic_example import run

for n in (5, 10):
    result = run(n, seed=42, repeats=4)
    np.testing.assert_allclose(result["D"], result["D1"] + result["D2"], atol=1e-10)
    print(f"PSSA ({n} classes): D = {result['D']:.4f} pp")
```

The public function `sampling_sensitivity.pssa` implements Algorithm 1. It is an alias of `paired_analysis`, so existing scripts keep the same arguments and return values. For an example with a callback, see [synthetic_example.py](examples/synthetic_example.py).

### Supply external scores

This short example uses a random score table to stand in for an external score provider. The table demonstrates the interface and has no benchmark interpretation.

```python
import numpy as np
from examples.synthetic_example import make_task
from experiments.paired_tasks import evaluate

support, queries, labels = make_task(classes=10)
rng = np.random.default_rng(12)
scores = {k: rng.normal(size=(4, len(labels), 10, 3)) for k in (611, 332)}
result = evaluate(support, queries, labels, {"external": scores}, delta=0.5)
print(result["D"], result["D1"], result["D2"])
for k, row in result["decisions"].items():
    i = row["choice"]
    print(k, result["candidates"][i] if i is not None else "abstain")
    print(row["lower"][0, 1], row["upper"][0, 1], row["regret"])
```

For an external scoring function that needs the sampled frames, pass a callback to `sampling_sensitivity.sampling.matched_orders`. It receives the ordered support pools and query matrix once per order. Return a mapping from each allocation to a dictionary of candidate scores. See [the example](examples/synthetic_example.py). The reference prototype is included automatically by this helper. The lower-level [pssa](sampling_sensitivity/analysis.py) also accepts a caller-defined candidate list independent of the reference.

## Input conventions

| Input | Shape or convention |
| --- | --- |
| Support features | `(3, N, F, d)` for three aligned sessions, N classes, F ordered frames and feature dimension d. Use at least six frames per pool. The main fixed-pool protocol uses eight. |
| Queries and labels | `(Q, d)` and `(Q,)`. Use integer labels from 0 through N−1. Every candidate sees the same queries in the same order. |
| Classwise scores | `(Q, N, 3)` per order and allocation. A score for class j may depend only on that class's supports and the query. |
| Five-way joint fits | Supply 243 accuracies per order and candidate, in percent, in the order returned by `assignments()`. The last class varies fastest. Refit externally for each assignment when scores depend on other classes. |
| Units | Accuracies use 0–100. Differences, tolerances, regret and MCSE are percentage points. Pair inclusion q and copying probability ρ use 0–1. |

Normalize individual frame features before averaging. The prototype functions perform this normalization and reject zero vectors or zero prototypes. Use `encode_frames` to apply a fixed, caller-provided encoder to batches. For 611 the class state identifies the session contributing six frames. For 332 it identifies the session contributing two. Reuse every within-recording permutation across both allocations and all candidates. A tied class score goes to the smallest class index.

## Interpreting the output

- **I** draws a session independently for each class. **S** shares one draw across all classes. **J** shares a draw only among rivals while the true class draws independently. J uses the true label and is a diagnostic.
- A gain is accuracy under 332 minus accuracy under 611. The interaction is **D = ΔI − ΔS**, with **D1 = ΔI − ΔJ** and **D2 = ΔJ − ΔS**. MCSE uses the sample standard deviation of paired order effects divided by the square root of the number of orders. It is undefined for one order and conditional on the fixed pools and queries.
- In the uniform-subset model, **q** is the probability that a pair is selected together. Session agreement also occurs by chance and has probability (1 + 2q)/3. Under independent copying, q = ρ². The default q = 0.25 corresponds to 0.50 agreement.
- **lower[i,j]** and **upper[i,j]** bound the expected accuracy of i minus j under the same rule. Average matched outcomes before optimizing when a single law governs all tasks. Use `task_bounds(..., common=False)` only for the separate task-specific sensitivity analysis.
- A candidate's **margin** is its smallest lower bound over opponents. A lead is certified if the margin exceeds δ. The screen uses a numerical guard of 1e−8 pp as in S14. Pass `atol=0` to `select` or `pssa` for the strict mathematical comparison. If none qualifies, the default action is abstention. With `required=True`, the first maximizer in candidate order is returned as uncertified. Worst-case regret is max(0, −margin).
- Bounds apply to the given tasks, candidates and family of laws. Evaluate transfer to new recordings separately.

## PSSA in the paper and code

| Paper | Implementation |
| --- | --- |
| Eqs. 1–2 | [Sampling](sampling_sensitivity/sampling.py) and [prototype construction](sampling_sensitivity/prototype.py) |
| Eqs. 3–4, Proposition 1 | [Fixed-count and permutation-averaged risk](sampling_sensitivity/risk.py), before cosine normalization |
| Eqs. 5–6, Proposition 2 | [Classwise recognition, I/J/S and interaction](sampling_sensitivity/probability.py) |
| Eq. 7, Proposition 3 | [Margin variance under a common score shift](sampling_sensitivity/risk.py) |
| Eqs. 8–9 | [Conditional copying and coefficient recurrence](sampling_sensitivity/probability.py) |
| Eq. 10, Proposition 4 and Corollary 1 | [Gain derivative, identifiability and extremal laws](sampling_sensitivity/higher_order.py) |
| Eq. 11, Proposition 5 and Corollary 2 | [Joint LP and uniform-subset hull](sampling_sensitivity/bounds.py), [selection and regret](sampling_sensitivity/selection.py) |
| Algorithm 1 | [Aggregation over matched orders](sampling_sensitivity/analysis.py) and [end-to-end driver](experiments/paired_tasks.py) |

[Tests for Corollary 2](tests/test_pssa.py) check when the paired interval is strictly tighter and when the endpoints coincide. The direct bounds use one feasible distribution for both classifiers. Separate bounds allow each classifier to attain its own extremum independently.

For five classes, the driver solves the LP over all 3⁵ assignments with fixed pair tables. For other task sizes it uses the uniform-subset model and classwise scores. The two feasible families can differ even at the same q. In the subset branch the recurrence uses quadratic time and linear working memory per query. Both bound solvers can return distributions attaining the endpoints via `return_laws=True`. The joint solver checks feasibility, the dual bound and the primal–dual gap.

## Run on local inputs

The following commands read local NumPy archives with numeric arrays only. Replace file paths with your own. No downloads are performed.

```bash
python -m experiments.sampling_sensitivity features.npz --repeats 20 --seed 55101 --q 0.25
python -m experiments.paired_tasks paired.npz --seed 55101 --delta 0.5
python -m experiments.ranking_stability blocks.npz --delta 0.5
python -m experiments.computational_efficiency --repeats 5
```

1. **Sampling sensitivity.** Supply `support`, `queries` and `labels` as above. The command reports the paired gains, D, its components, MCSE, copying curve, derivative and attainable gain interval. The module also exposes `permutation_control` for within-object session relabeling.
2. **Paired tasks.** Add one pair of arrays such as `candidate_611` and `candidate_332` per external candidate. Prefix the per-order score shapes above with the number of orders. Generate external scores using the same seed and frame order from `frame_orders`. The prototype is first, followed by candidates in the archive's 611 key order. Use `--required` for forced choices.
3. **Held-out transfer.** Supply `validation` and `test`, both shaped `(blocks, candidates, 243)` in percent. Keep candidate positions fixed. The procedure freezes the validation choice before evaluating it on the test block. [Recording protocols](experiments/recording_protocols.py) provide session rotations, held-day splits over unique integer frame IDs and threshold summaries. Day indices are zero-based. Reused objects and days do not give independent population trials.
4. **Timing.** Measure the recurrence and hull separately on in-memory inputs. Hardware and workload affect the results. These timings exclude feature extraction and model fitting.

The screening tolerance is described in S14 and S15 reports timings on measured scores. The timing example uses synthetic scores. [Ranking diagnostics](experiments/ranking_stability.py) distinguish strict pair reversals from changes of winner and compute both directional losses. For crossed subsets, provide scores shaped `(orders, candidates, queries, classes, states)`. Put candidates in the desired tie priority. [Disjoint-query screening](experiments/disjoint_queries.py) accepts comparison-by-243 tables of paired gaps. Freeze the screen on one image set before evaluating the other.

The tests and examples generate their inputs at runtime. Reproducing dataset-specific tables additionally requires the original frame pools, fixed feature extractors and external candidate outputs. This repository does not redistribute those assets or comparison implementations.
