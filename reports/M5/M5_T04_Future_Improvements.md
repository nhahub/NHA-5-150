# M5-T04 Report: Future Improvements

**Task:** M5-T04 — Future Improvements section
**Depends on:** M5-T01 (Final Report draft)
**Assignee:** Maryam
**Branch:** `M5-T04-future-improvements` (to be created from updated `main`)
**Status:** Done-when criteria met — see §1
**Deadline:** December 3, 2026

> Advisory estimate. The observed-data backtest was inconclusive; see the validation report. All business-impact figures in this project are simulated estimates derived from synthetic data.

**No new modelling was done for this task.** Nothing was re-fitted, re-thresholded or re-estimated. Every number below is read from a frozen Milestone 3 or Milestone 5 artefact, and the sources are listed in §10. The five items in the "Done when" box are proposals for future work, not results of this project.

---

## 1. "Done when" — and how this task meets it

From the Project Task Board, M5-T04 is done when the Future Improvements section names, as explicit and intentional future scope:

> *Real point-of-sale/A-B pricing data (with low-confidence categories named as the first target for pilot data), IoT sensors (smart scales/RFID), RL/contextual bandit framing (with rationale for why not pursued now), multi-stage markdown trajectory, and DML/EconML escalation.*

| Criterion | Where it is met |
| :--- | :--- |
| Real point-of-sale / A-B pricing data, with low-confidence categories named as the first target for pilot data | §3 — pilot data, and the four named categories in Table 1 |
| IoT sensors (smart scales / RFID) | §4 |
| RL / contextual bandit framing, with the rationale for why it was not pursued now | §2 (why not now) and §5 (how it would work later) |
| Multi-stage markdown trajectory | §6 |
| DML / EconML escalation | §7 |
| Scope decisions named as deliberate, not oversights (RL, static markdown, simple confounding controls) | §2 — each decision, its reason, and what would change it |

A short, paste-ready version of this section for the Final Report (M5-T01) is in §9, so the M5-T01 owner can insert it without re-writing it.

---

## 2. What we deliberately did NOT do — and why

These are scope decisions, not things the team forgot. Each one was chosen for a stated reason, and each one has a clear condition that would change it. That condition is what the later sections build on.

| Decision made in this project | Why it was made | What would change it |
| :--- | :--- | :--- |
| **No reinforcement learning (RL) / contextual bandit framing.** The discount is chosen by a frozen model scoring a fixed grid, not by an agent learning from its own actions. | RL needs an agent to learn from the consequences of actions *it* took. This project only has offline historical data, in which discounts were chosen by staff or by a fixed rule — never by the system. An RL agent trained on that data would be learning from actions it never took, with no outcome to learn from for the actions it would try. That is the same trap as Lane 2, where a model grades its own recommendation, only worse. See §5. | A live deployment that logs the system's own recommendations, the discounts actually applied, and the outcomes that followed — plus real randomised price tests (§3). |
| **A single, static, one-time markdown decision** — one discount, chosen once, at the moment a batch is inspected. Track 3C scores depths of 10% to 75% in 5-point steps and picks the best predicted profit. | The proposal states this explicitly as the project scope: *"the system evaluates and recommends a single, one-time discount decision at the point a batch is inspected … It does not model a multi-stage markdown trajectory."* A one-shot decision can be validated on the data that exists; a sequential policy cannot, because the dataset has one row per batch, not a day-by-day record of a batch being marked down, selling, and being marked down again. See §6. | Daily batch-level records (stock remaining after each markdown, sales after each markdown) from a real store, so a staged policy can be observed and tested. |
| **Simple confounding controls, not Double Machine Learning (DML).** Track 3B conditions on Track 3A's out-of-fold spoilage probability, expiry, quality grade, sales velocity, store markdown frequency and promotion. | The proposal names DML as a stretch goal only: *"This is explicitly optional — the simple control-variable approach is the required deliverable, and the team should not let this block progress on Track 3C."* And when M3-T05 actually tested it, DML was ruled out on the data itself, not on time: discounting follows an exact rule, so a propensity model reaches AUC 1.0000 with 100% extreme propensities and there is no overlap between discounted and undiscounted batches. DML needs overlap; with none, it cannot identify the effect of discounting at all. See §7. | Real data with overlap — created by randomised price tests (§3) — so that discounted and undiscounted batches can actually be compared. |
| **Synthetic data only, no real point-of-sale data.** All results come from the Kaggle "Perishable Goods Management" dataset: 100,000 rows, 42 columns, January 2023 to December 2024, 0% missing values. | That was the dataset the project was given. M5-T01 §4 states the consequence openly: every waste-reduction, revenue-recovery and profit figure is a simulated estimate under stated assumptions, not a measured real-world outcome. Real store data was not available to the team. | A store partnership and a pilot data collection (§3). |
| **No IoT sensors.** No smart scales, RFID tags or live temperature loggers feed the system. | The Kaggle dataset has no sensor data in it. Its handling and temperature columns are recorded scores and event counts, not live measurements. Adding sensors would have meant hardware, installation and a store partnership, which are outside a modelling project. | A pilot store with sensors installed (§4). |
| **The optimizer maximises predicted profit, not waste reduction.** | That was the design choice fixed for Track 3C. It is stated here because it is a real tension, not a mistake: in the Lane 1 observed validation, batches that followed the recommendation sold 0.117 less sell-through and wasted 0.117 more (see §8). The profit-optimal discount is not necessarily the waste-minimising one. | A stated waste-aware objective, agreed with the store, before any future version changes the objective (§8). |

**The point of this table:** a reader of the Final Report should be able to see that RL, multi-stage pricing and DML were considered, understood, and set aside for reasons that are written down — not that they were never thought of.

---

## 3. Real point-of-sale data and A/B pricing tests — the first pilot

### 3.1 What it is, in plain language

Replace the synthetic Kaggle file with data from a real shop: the actual transactions from the till (point-of-sale), the prices actually charged, the stock actually on the shelf, and the food actually wasted — with all the mess real data has (missing values, returns, corrections, products that sell out, days the shop is closed). On top of that, run **A/B pricing tests**: for batches that are eligible for a markdown, randomly assign the discount depth (for example, one batch gets 15%, a similar batch gets 30%), instead of letting expiry or quality decide the discount every time.

### 3.2 Why it is needed first

Three of this project's hard limits all come from the same place — the data, not the models:

1. **The spoilage signal is weak by construction.** Track 3A reaches a test ROC-AUC of 0.5899, against 0.5967 for the dataset's own `spoilage_risk` benchmark. M5-T01 §4 shows `was_spoiled` behaves like a random draw from that benchmark score. No model can learn much more than that from this file, however good it is.
2. **There is no overlap to learn "discount versus no discount" from.** Discounting follows an exact rule (discount if the expiry-remaining ratio is at most 0.40 or the quality grade is C; 0 violations in the test data). So 69.06% of test batches (region R0, 13,782 of 19,958) were never discounted, and the optimizer makes no recommendation for them. Inside the discounted region (R1, 6,176 test batches), no batch was ever sold at 0%. Any 0%-versus-discount comparison is model extrapolation.
3. **The observed validation is inconclusive.** Lane 1 gives −$1.44 profit per unit with a 95% interval of [−$3.24, +$0.37] — an interval that contains zero. With randomised discounts, a future Lane 1 would compare batches that were *assigned* different depths, not batches that happened to be discounted for different reasons, so the comparison would be far cleaner.

Real data does not guarantee better results. It guarantees *honest* results: if the spoilage signal is genuinely weak in a real shop, the pilot will show that too, and the team will know it is a property of the problem, not of a synthetic file.

### 3.3 First target for pilot data: the four low-confidence categories

The pilot should not try to cover everything at once. It should start where the current model is weakest — the four categories flagged `limited_depth_range = True` in M3-T08, because fewer than 8 of the 13 discount-depth bands have enough historical rows (at least 30 rows per band) to support an estimate:

| Category | Train R1 rows | Supported depth bands (≥30 rows) | Why it is weak |
| :--- | ---: | :---: | :--- |
| Dairy | 1,363 | 5 / 13 | 83.8% Grade C; only shallow 10–25% markdowns observed |
| Beverages | 1,247 | 3 / 13 | 91.7% Grade C; only shallow markdowns observed |
| Pharmaceuticals | 1,164 | 3 / 13 | 100% Grade C — enters R1 only through grade C, never through expiry |
| Frozen Meals | 1,119 | 3 / 13 | 100% Grade C — same restriction as Pharmaceuticals |

For these four categories, the revenue-response curve at deeper discounts is essentially unlearned: the model has almost no historical evidence for what a 40%, 50% or 60% discount does to them. A pilot that deliberately assigns a spread of depths to Dairy, Beverages, Pharmaceuticals and Frozen Meals batches would fill exactly the gap the current model has, and would let the team re-estimate those categories first, before touching the six categories that already have 12–13 of 13 bands supported (Ready-to-Eat, Seafood, Bakery, Meat, Deli, Produce).

### 3.4 What the pilot needs, and its guardrails

- **A store partner and a data join.** Point-of-sale transactions, inventory/batch records and waste logs joined by batch, store and date, with a clear record of which price was actually charged and how many units were actually sold and wasted. Privacy and commercial sensitivity must be agreed before any data leaves the store.
- **A pre-registered price-test protocol.** Which batches are eligible, which depths are tested, how batches are randomised, how long each test runs, and what the stop rule is — written down *before* the test starts, the same way M3-T05 pre-registered its checks. The protocol should reuse the support rules the project already uses (for example, at least 30 rows per depth band, as in M3-T08) rather than inventing new thresholds on the fly.
- **Guardrails, because real money and real food are involved.** Discounts never below cost except where the store explicitly accepts a loss to avoid waste; never a reason to sell a product past its safe life (the optimizer chooses a price, not a sell-by date — M5-T01 §8.1); a manager override on every recommendation; and a stop rule if a test arm is losing money faster than the agreed limit.
- **What it does not fix on its own.** Real data will not fix a weak spoilage signal if spoilage is genuinely hard to predict, and it will not make Lane 1 conclusive by itself — the test must be designed (randomised, with enough batches per arm) to do that. It also does not fix R0: R0 batches can only enter the evidence base if the pilot deliberately discounts some of them under the test protocol.

**Dependency:** this is the first step. §5 (bandit/RL), §6 (multi-stage) and §7 (DML) all depend on it, because they all need data the current dataset cannot provide.

---

## 4. IoT sensors — smart scales and RFID

### 4.1 What it is, in plain language

Put a sensor on the shelf that tells the system what is actually there, right now, instead of the system having to guess it:

- **Smart scales** under a shelf or tray weigh what is left, so the system knows the real remaining stock of a batch without anyone counting it.
- **RFID tags** on batches (or on crates) identify exactly which batch is where, so a batch cannot be confused with another batch of the same product, and its movement from storage to shelf is recorded automatically.
- **Live temperature loggers** (the natural companion to the two above) record the actual temperature a batch was exposed to, instead of the dataset's recorded `temp_deviation` and `temp_abuse_events` scores.

### 4.2 Why it would help this system specifically

Today the system estimates "will this batch sell out before it expires?" from `initial_quantity ÷ sales velocity` — and sales velocity itself is a patchwork: 25.42% of rows use the product's own 7-day window, 74.01% fall back to a category-by-store average, and 0.58% (576 rows) have no history at all (M5-T01 §6.2). A smart scale replaces that estimate with a measurement: this batch has 37 units left, not "about 40, based on how this product usually sells at this store".

The same applies to spoilage risk. The three biggest drivers of the Track 3A explanation in the worked example (M5-T03) are packaging quality, storage temperature deviation and handling quality — all things a sensor can measure directly, rather than as a score written down after the fact.

### 4.3 What it needs, and what it does not do

- **Hardware, installation, calibration and maintenance.** Scales drift and need re-calibration; RFID readers need placing so they read the right shelf and not the next one; sensors fail, and the system must keep working when they do — falling back to the manual inputs and the M3-T14 defaulting rules, with confidence forced to Low, exactly as it already does when inputs are defaulted.
- **A data pipeline.** Sensor readings must be joined to the right batch, store and time, and stored so that a later audit can replay what the system saw when it made a recommendation.
- **Cost against benefit.** Sensors are the most expensive item in this section, and their benefit is concentrated where stock is counted by hand today or where batches are easily confused. A pilot should put them on the four categories in §3.3 first, and on the highest-waste categories, and measure whether the remaining-stock measurement actually changes decisions — not install them everywhere at once.
- **What it does not do.** A sensor tells the system what is on the shelf now. It does not tell it what will spoil, or how customers will respond to a price. It improves the *inputs* to Tracks 3A and 3B; it does not replace them. And it does not, by itself, create the randomised price data §3 needs — a scale can weigh a batch, but it cannot run a price test.

**Dependency:** sensors can be piloted in parallel with §3, in the same pilot store and the same four categories, so that the pilot collects real prices *and* real stock levels at the same time.

---

## 5. Reinforcement learning and contextual bandits — why not now, and how later

### 5.1 The rationale for not pursuing it now

This is the scope decision the task description asks to be named explicitly, so it is stated here in full.

Reinforcement learning is learning by doing: an agent tries an action, observes the outcome, and updates what it will try next time. A contextual bandit is the simpler version of the same idea: given the context (this batch, this risk, this expiry, this store), choose an action (a discount depth), observe the reward (profit, or waste avoided), and learn which actions work best in which contexts.

Neither can be trained on this project's data, for two linked reasons:

1. **The system never acted.** Every discount in the Kaggle data was chosen by staff behaviour or by the deterministic expiry/grade rule — never by Smart Shelf. There is no record of "the system recommended 25%, the store applied 25%, and this is what happened". An agent trained on this file would be learning from actions it never took, and it would have no outcome at all for the actions it *would* try. That is extrapolation, and it is the same failure mode as Lane 2 — a model grading its own recommendation — with the added danger that the agent would then act on its own inflated estimates in a real shop.
2. **There is nothing to explore with.** Inside R1, depth variation is nearly random once controls are included (M3-T05 Rule E passed: residual depth spread 6.10 discount points, residual R² −0.0704), which is useful for estimating a slope — but the *choice* of whether to discount at all was never varied: R0 was never discounted, R1 was always discounted. A bandit needs to be able to try "no discount" for an R1 batch and "a discount" for an R0 batch, and observe what happens. On this data, that experiment was never run.

So the decision was deliberate: build a frozen, auditable, one-shot optimizer that can be validated honestly on the data that exists, and name RL as future work, rather than build an RL system whose training data cannot support it and present its simulated gains as if they were real.

### 5.2 How it would work later

Once §3 is in place — a live deployment, real point-of-sale data, and randomised price tests — a contextual bandit becomes the natural next framing, in this order:

1. **Bandit first, full RL later.** Start with a contextual bandit: context = the batch features the system already uses (risk, expiry ratio, grade, velocity, store markdown frequency, category); action = a discount depth from the supported grid (10% to 75%); reward = profit per unit, or a waste-aware reward if the store chooses that objective (§8). The bandit learns which depths work for which contexts, and it keeps learning as seasons and categories change — something a frozen model cannot do.
2. **Exploration with guardrails.** Exploration must be bounded: only depths with historical support, never below an agreed cost floor, never past the sell-by date, and always with a manager override. Standard methods (for example, Thompson sampling or an epsilon-greedy rule that mostly exploits the best-known depth and sometimes tries another) should be compared offline first, using the pilot data, before any of them is allowed to act in a live store.
3. **Offline evaluation before live deployment.** Before the bandit acts, its proposed policy should be evaluated on logged pilot data with off-policy evaluation, and its estimates should be checked against the randomised A/B results from §3. If the offline estimate and the A/B result disagree, the A/B result wins.
4. **Full RL only when the decision becomes sequential.** A bandit chooses one discount for one batch. Full RL becomes relevant only when §6 is also in place — when the system chooses a *sequence* of discounts over several days, and today's discount affects tomorrow's stock, price and options. Until the problem is genuinely sequential, a bandit is the right complexity, and full RL would add risk without adding value.

**What it does not fix.** A bandit does not fix a weak spoilage signal, does not create data for categories with no pilot coverage, and does not remove the profit-versus-waste tension — the reward function has to state that trade-off explicitly, or the bandit will optimise profit and quietly accept more waste, exactly as the current optimizer does.

---

## 6. Multi-stage markdown trajectory

### 6.1 What it is, in plain language

Today the system makes one decision: at inspection time, pick one discount (say 35%) and that is it. Real retail markdown policy is sequential: a batch might get a small discount three days before expiry, a deeper one two days before, and a final deep cut on the last day — or no discount at all until the last day, if it is selling well. A multi-stage trajectory is that whole sequence, chosen as a plan, not as a single number.

### 6.2 Why it matters

A one-shot recommendation can waste margin in a way a staged policy would not. Suppose a batch would sell out at a 15% discount applied three days early. The current system, inspecting it on the last day, might recommend 40% — and be right, given that it is the last day — but the margin lost by waiting is invisible to it, because it never models the earlier decision. Conversely, a small early discount that fails to move the batch leaves a deeper late discount as the only option, and the system cannot learn that trade-off from a single row per batch.

The worked example in M5-T03 shows the other side of the same coin: a batch discounted 64% sold all 256 units but lost $494.08, because the price fell below cost. A staged policy that had tried a shallower discount earlier might have cleared the batch without ever going below cost — but the current data cannot say whether that would have worked, because it records only the final discount and the final outcome.

### 6.3 What it needs

- **Daily (or more frequent) batch records.** Not one row per batch, but a record per batch per day: stock remaining, discount in force that day, units sold that day, waste that day. Without that, a staged policy cannot be observed, let alone learned.
- **A model of how sell-through evolves after each markdown.** The current Track 3B predicts total sell-through for a batch at a given depth. A staged version needs sell-through *after each stage*, given what happened in the previous stage.
- **A decision method for sequences.** This is where §5 and §6 meet: a staged policy can start as a small set of hand-designed trajectories (for example, "15% then 30%", "no discount then 40%") tested by A/B (§3), and only later become a learned sequential policy (full RL). The A/B version should come first, because it is auditable and its results are directly comparable.
- **A stated objective for the whole trajectory.** The profit-versus-waste tension (§8) gets sharper over a sequence: a trajectory that maximises total profit may still waste more than a trajectory that accepts a slightly lower profit to sell everything. The objective must be fixed before the trajectories are compared, or the comparison will silently favour whichever objective was assumed.

**Dependency:** daily batch records from the §3 pilot, and the §5 bandit/RL framing for the learned version. The hand-designed A/B version can start as soon as the pilot runs.

---

## 7. DML / EconML escalation — a stronger causal estimate, when the data allows it

### 7.1 What was done instead, and why it was enough for this project

Track 3B estimates the effect of discount depth on sell-through by conditioning on the things that decide both the discount and the outcome: Track 3A's out-of-fold spoilage probability, expiry, quality grade, sales velocity, store markdown frequency and promotion. M3-T05 checked that this was working: inside R1, once those controls are included, the remaining variation in discount depth is nearly random (residual depth spread 6.10 discount points, residual R² −0.0704 — Rule E passed), and three independent slope estimates agree in direction (+0.2614 cross-fitted, +0.2231 model-implied, +0.2911 on test R1; sell-through per unit of discount depth).

That simple control-variable approach was the required deliverable. The proposal says so explicitly, and the team was told not to let the fancier method block Track 3C. It was the right call: the fancier method could not have worked on this data anyway.

### 7.2 Why DML was not pursued

Double Machine Learning (DML), for example with the EconML library, estimates a treatment effect by residualising both the outcome and the treatment on the controls, using cross-fitting so the model does not grade itself. It is a stronger method than simple controls — *when its assumptions hold*. Its central assumption is overlap: for batches that look the same on the controls, some must have been discounted and some not, and some must have received different depths, so the effect can be separated from the decision to discount.

On this dataset, overlap is exactly zero for the discount-versus-no-discount question. Discounting is a deterministic function of expiry ratio and grade (0 violations), the propensity model reaches AUC 1.0000, and 100% of propensities are extreme. There is no pair of otherwise-identical batches, one discounted and one not, for DML to compare. Running DML anyway would have produced a number that looked rigorous and meant nothing — it would have been extrapolation dressed up as causal inference. M3-T05 therefore ruled it out, and M5-T01 §9 records that as a deviation from the proposal, with the reason.

### 7.3 How it would work later

Once the §3 pilot creates overlap — randomised discounts, including some R0-style batches discounted under the test protocol and some R1-style batches left undiscounted — DML becomes both possible and valuable, in this order:

1. **Re-estimate the depth effect with DML on the pilot data.** Cross-fitted partialling-out, with the same controls Track 3B uses, plus any new controls the pilot data makes available (for example, real stock levels from §4 sensors). Report the DML slope alongside the current estimates (+0.2614 / +0.2231 / +0.2911) and say plainly whether they agree. If they disagree, the DML estimate — on randomised data — is the one to trust, and Track 3B should be re-trained on that basis.
2. **Estimate heterogeneous effects.** DML with EconML can estimate how the discount effect varies by category — which matters most for the four categories in §3.3, whose depth response is currently unlearned at deep discounts — and by grade, expiry and store. Those heterogeneous effects are what a bandit (§5) and a staged policy (§6) would actually use.
3. **Run sensitivity analysis.** DML does not remove unobserved confounding; it only handles the confounders that are measured. A future version should report how strong an unobserved confounder would have to be to overturn the result, and state that plainly, rather than presenting a DML estimate as a proven causal effect. The proposal already requires this honesty: *"even the improved version is an estimate under stated assumptions, not a proven causal effect."*
4. **Do not re-run DML on the Kaggle data and present it as new evidence.** On this dataset the overlap problem has not changed, and a DML number computed here would be no more valid than it was in M3-T05.

**Dependency:** randomised pilot data from §3. DML is the second step after the pilot, and it should come before the bandit (§5), because it strengthens the causal claim of the existing one-shot model without changing the decision system.

---

## 8. Two further improvements the Final Report already points to

These are not in the "Done when" list, but the Final Report (M5-T01 §8.2) already names them, so they are recorded here rather than left implied.

### 8.1 A waste-aware objective

The optimizer maximises predicted profit. The observed validation shows the tension: batches that followed the recommendation sold 0.117 less sell-through and wasted 0.117 more than comparable batches that did not follow it (Lane 1, M3-T11). The Final Report reads this as shallower discounts selling fewer units and leaving more waste. If reducing food waste is a goal in its own right — and for a project called "Perishable Food Waste Reduction" it is — a future version should add an explicit cost for wasted units to the objective, or let the manager choose a profit-versus-waste weighting, and report both profit and waste for every recommendation. Until that weighting is agreed with the store, the current profit-only objective should stay, and its tension should stay visible.

### 8.2 Coverage of region R0

R0 is 69.06% of test batches (13,782 of 19,958) and receives no recommendation at all, by design: there is no discount evidence for it. That is honest, but it also means the system is silent for most of the shop. The only honest way in is the §3 pilot: deliberately discount a sample of R0-style batches under a randomised protocol, and learn whether a discount helps them. Track 3B must not be extrapolated to R0 in the meantime, however tempting that is — the model has never seen a discounted R0 batch, and its predictions there would be guesses.

---

## 9. Paste-ready section for the Final Report (M5-T01)

*The text below is the compact version of this report, written to be inserted into the Final Report as its Future Improvements section. It is a draft for the M5-T01 owner to paste in, not a separate claim. All numbers in it are the same numbers used above.*

> ### Future Improvements
>
> The scope decisions in this project were deliberate. Reinforcement learning was not pursued because it requires an agent to learn from the consequences of its own actions, and this project has only offline historical data in which discounts were chosen by staff or by a fixed rule, never by the system. The system therefore makes a single, static, one-time markdown decision at inspection, rather than modelling a multi-stage markdown trajectory, because the dataset has one row per batch and cannot show a batch being marked down, selling, and being marked down again. And the discount effect was estimated with simple confounding controls — conditioning on spoilage risk, expiry, quality, sales velocity, store markdown frequency and promotion — rather than Double Machine Learning, because discounting in this data is a deterministic rule (discount if the expiry-remaining ratio is at most 0.40 or the grade is C), the propensity model reaches AUC 1.0000 with 100% extreme propensities, and there is no overlap for DML to work with.
>
> Five improvements follow, in the order they should be done. **First, real point-of-sale data with A/B pricing tests.** The synthetic data caps what can be learned — Track 3A reaches a test ROC-AUC of 0.5899 against 0.5967 for the dataset's own benchmark — and randomised discounts are the only way to create the overlap this project lacks, including evidence for the 69.06% of test batches in region R0 that currently receive no recommendation. The pilot should start with the four low-confidence categories, Dairy, Beverages, Pharmaceuticals and Frozen Meals, which have only 5, 3, 3 and 3 of 13 discount-depth bands supported, and whose deep-discount response is essentially unlearned. **Second, IoT sensors** — smart scales for real remaining stock and RFID for batch identity — to replace the estimated sell-through risk (25.42% of rows use a product's own 7-day window, 74.01% a category-by-store fallback) with a measurement. **Third, a DML/EconML re-estimation** of the discount effect on the pilot data, with heterogeneous effects by category and a sensitivity analysis, still reported as an estimate under stated assumptions, not a proven causal effect. **Fourth, a multi-stage markdown trajectory** — a small discount early, a deeper one later — first as hand-designed trajectories tested by A/B, and only later as a learned sequential policy. **Fifth, a contextual bandit, and full reinforcement learning only after that**, once a live deployment logs the system's own actions and their outcomes; a bandit chooses one discount per batch and keeps learning, while full RL is relevant only when the decision is genuinely sequential. A waste-aware objective — an explicit cost for wasted units, since the profit-optimal discount is not necessarily the waste-minimising one — should be agreed with the store before any of these changes the objective the system optimises.

---

## 10. Prioritised order — what to do first

| Order | Improvement | Depends on | What it unlocks |
| :---: | :--- | :--- | :--- |
| 1 | Real point-of-sale data + A/B pricing tests, starting with Dairy, Beverages, Pharmaceuticals, Frozen Meals | A store partner; a pre-registered test protocol; guardrails (§3.4) | Overlap, R0 evidence, a clean Lane 1 — everything else below |
| 1 (parallel) | IoT sensors (smart scales / RFID) in the same pilot store and categories | Hardware, installation, a fallback when sensors fail (§4.3) | Real remaining stock; better spoilage inputs |
| 2 | DML / EconML re-estimation on pilot data | Step 1 (overlap) | A stronger causal estimate; heterogeneous effects by category |
| 3 | Multi-stage markdown trajectory — hand-designed trajectories, A/B tested | Step 1 (daily batch records) | Margin saved by discounting early instead of only late |
| 4 | Contextual bandit | Steps 1–3 (logged actions and outcomes; a validated simulator) | A system that keeps learning which depths work, per context |
| 5 | Full reinforcement learning | Step 4, plus a genuinely sequential decision (§6) | A learned multi-day pricing policy |
| Any time, once agreed | Waste-aware objective | Agreement with the store on the profit-versus-waste weighting (§8.1) | Recommendations that do not silently trade waste for profit |

No step in this table should be started before its dependency is met. In particular, DML must not be re-run on the Kaggle data, and RL must not be trained on offline data and presented as if it had learned from real outcomes.

---

## 11. Limitations — stated, not hidden

1. **Nothing in this report is a result.** Every improvement above is a proposal. No pilot has been run, no sensor has been installed, no DML model has been fitted, and no bandit has acted. Presenting any of them as done would be false.
2. **Real data may not improve the headline numbers.** If spoilage is genuinely hard to predict in a real shop, Track 3A's discrimination may stay near 0.59. The pilot's value is honest evidence, not a guaranteed better score.
3. **Randomised tests cost margin while they run.** Assigning some batches a deeper discount than the system would choose, and some a shallower one, is the price of learning. The protocol must cap that cost and state it in advance.
4. **The four pilot categories are small.** Dairy, Beverages, Pharmaceuticals and Frozen Meals together are 4,893 of the 24,475 training R1 rows (20.0%). A pilot that only covers them will still leave most categories to be re-validated later.
5. **Synthetic-data limits apply to everything in this report**, as in every Milestone 3 report: the ~0.59 AUC ceiling, the deterministic R0/R1 rule, and the fact that Lane 1 was inconclusive (−$1.44 per unit, 95% CI [−$3.24, +$0.37]).

---

## 12. Files delivered

| File | Purpose |
| :--- | :--- |
| `reports/M5/M5_T04_Future_Improvements.md` | This report |

### Sources

- `Smart_Shelf_Proposal.md` § "Future Improvements" (lines 303–309) and Track 3C scope statement — the skeleton this report expands, including the RL rationale and the DML stretch-goal note
- `reports/M5/M5_T01_Final_Report_Draft.md` — headline results, synthetic-data limitation, Lane 1 / Lane 2, confidence, R0/R1 shares, waste-versus-profit tension
- `reports/M3/M3_T05_Confounding_Report.md`, `reports/M3/m3_t05_diagnostics_summary.json` — deterministic R0/R1 rule, propensity AUC 1.0000, Rule E (6.10 pts, R² −0.0704), slopes +0.2614 / +0.2231 / +0.2911
- `reports/M3/M3_T08_Elasticity_View_Report.md`, `reports/tables/M3_T08_category_elasticity.csv` — the four `limited_depth_range` categories and their supported bands
- `reports/M3/M3_T11_Optimizer_Validation_Report.md`, `reports/M3/m3_t11_results_summary.json` — Lane 1 (−$1.4421, 849 / 3,992, 8 of 15 strata) and Lane 2 (+$1.7838, 5,289 batches, 70.1% below $1.8337)
- `reports/M5/M5_T02_Before_After_Business_Case.md` — two-lane discipline (lanes never blended)
- `reports/M5/M5_T03_Worked_Example_Walkthrough.md` — the worked batch (record 61556) and its drivers (packaging, temperature, handling)
- `Smart_Shelf_Project_Documentation.md` — scope boundary (single one-time discount) and the deviations table (DML not pursued, confidence levels, tier edges)

*Advisory estimate. The observed-data backtest was inconclusive; see the validation report.*
