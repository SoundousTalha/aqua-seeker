# AQUA-SEEKER: A Travel-Aware Active Groundwater Exploration Agent

CS3081 Artificial Intelligence, Effat College of Engineering, Fall 2026
Instructor: Dr Naila Marir
Section: 1

## Links

- GitHub: https://github.com/SoundousTalha/aqua-seeker

## About the project

Groundwater exploration means choosing where to test when both testing and travel are costly. AQUA-SEEKER is a simulated agent that keeps a Bayesian belief over 20 possible water layouts, uses A* to price the trip to every cell, and picks the test with the highest expected information gain (EIG) per unit of cost. The agent is classical AI only, with no trained model, and all data are synthetic.

![Architecture: the A* planner and the Bayesian belief feed a decision engine, which either tests again or recommends a cell](assets/architecture.png)

### How the agent decides

1. **Plan:** A* finds the cheapest route cost from the current position to every reachable cell.
2. **Score:** each affordable test gets `EIG / (test cost + A* travel cost)`.
3. **Test:** the agent runs the best one, a cheap noisy survey (cost 2) or a more reliable borehole (cost 8).
4. **Update:** Bayes' rule reweights the 20 layouts using the wet or dry reading.
5. **Stop:** when no test scores at least 0.002 or fits the budget of 45, it recommends the cell most likely to be wet.

## How to install

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## How to run the demo

```bash
python aqua_seeker.py --demo                    # normal case
python aqua_seeker.py --demo --mismatch 0.20    # difficult case: each cell flipped with probability 0.20
```

You should see: each test in order (type, cell, wet/dry reading, cost, budget spent), then the recommended drill cell and whether it holds water. The normal case ends like this:

```text
4. borehole at (3, 3): wet (cost 10.3, spent 42.7)
5. survey   at (3, 3): wet (cost 2.0, spent 44.7)
Recommended drill cell (3, 3): WATER
```

The difficult case ends in `DRY`: the agent's hypotheses are wrong, but it cannot tell, and it finishes 93% sure of a dry cell.

![A normal and a difficult run on the same map](assets/run.png)

## Results

500 synthetic maps per noise level. EIG-only is the main baseline: it picks the most informative test and ignores travel when choosing.

| Sensor noise | Success: AQUA-SEEKER | Success: EIG-only | p (McNemar) | Tests: AQUA-SEEKER / EIG-only | True layout ranked first: AQUA-SEEKER / EIG-only |
|---|---|---|---|---|---|
| 0.05 | 92.2% | 88.6% | 0.04 | 6.4 / 2.8 | 69.2% / 24.6% |
| 0.15 | 87.2% | 86.6% | 0.84 | 5.3 / 2.8 | 53.6% / 22.8% |
| 0.30 | 79.2% | 79.8% | 0.87 | 4.6 / 2.8 | 37.2% / 17.4% |

- **What weighing travel buys:** 1.6 to 2.3 times as many tests for 1 to 3% less cost, and the true layout is ranked first 2.1 to 2.8 times as often.
- **What it does not buy:** a reliable gain in success. The gain at noise 0.05 does not survive correction for the six comparisons made.
- **Difficult case:** with 20% mismatch, success falls to 79.8%, against 82.4% for EIG-only (p = 0.31).

![Success and layout identification against noise and mismatch](assets/results.png)

To reproduce these numbers:

```bash
python aqua_seeker.py       # all experiments, writes results.json (a few minutes)
python make_figures.py      # draws results.pdf and run.pdf
```

Seeds are fixed, so everything except timings is identical on each run.

### Limitations

- Terrain, layouts, costs and noise are synthetic. The results say nothing about real-world drilling.
- The agent is told the correct noise level, and it cannot detect that all its hypotheses are wrong.
- It looks only one test ahead.

## Repository

| File | Purpose |
|---|---|
| `aqua_seeker.py` | Environment, A*, Bayesian update, decision rule, baselines, experiments, demo |
| `make_figures.py` | Report figures |
| `results.json` | Results used in the report and poster |
| `results.pdf`, `run.pdf`, `assets/` | Generated figures |
| `requirements.txt` | Dependencies |

## Libraries

- Python standard library only for the agent and the experiments
- matplotlib (>= 3.7), only for `make_figures.py`

## Team

| Name | What she or he did |
|---|---|
| Sadeen Alshammari | Problem definition, literature review and reference checking |
| Tala Alzaeem | Experiments, difficult-case analysis and conclusions |
| Noor Abuznadah | Decision rule, baseline methods and code demonstration |
| Soundous Talha | Environment design, Bayesian belief update and A* search |

## AI use

The project was developed collaboratively by all four team members, with continuous involvement in the research, design, implementation, evaluation, and refinement of the proposed solution. Claude and ChatGPT were used as supporting tools to refine our ideas, edit and improve our work, assist with code implementation and debugging, and support experimental evaluation and the professional presentation of the final deliverables. Throughout the project, all team members worked together to review, discuss, and understand the outcomes.
- Video: https://youtu.be/d2tm_2wX59E
