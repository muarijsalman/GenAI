# Detecting Scientific Conflicts with Prompting

Assignment 1, Engineering with Generative AI (Winter Semester 2026/27), Muarij Salman.

Given the abstracts of two papers that address the same research question, an LLM identifies the conflicting claim, classifies the type of conflict and explains it. Two prompting strategies (zero-shot and few-shot) are compared against hand-written gold labels.

## Paper pairs

| Pair | Paper A | Paper B | Gold conflict type |
|---|---|---|---|
| pair1 | He et al., *Neural Collaborative Filtering* (2017) | Rendle et al., *Neural Collaborative Filtering vs. Matrix Factorization Revisited* (2020) | replication_failure |
| pair2 | Jain & Wallace, *Attention is not Explanation* (2019) | Wiegreffe & Pinter, *Attention is not not Explanation* (2019) | definition_scope_mismatch |
| pair3 | Wei et al., *Emergent Abilities of Large Language Models* (2022) | Schaeffer et al., *Are Emergent Abilities of Large Language Models a Mirage?* (2023) | methodological_disagreement |

Full bibliographic details (authors, year, DOI) are in the gold-label files.

## Setup

Requires Python 3.9 or newer and a Gemini API key (free tier from Google AI Studio).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=your-key
```

## Reproducing the outputs

Run both strategies on all three pairs (6 API calls):

```bash
python run_prompting.py
```

This writes `outputs/pairN_zero_shot.json` and `outputs/pairN_few_shot.json` for each pair.

Other options:

```bash
python run_prompting.py --pairs pair1 --strategies zero_shot   # a single run
python run_prompting.py --model gemini-3.5-flash-lite          # choose the model
python run_prompting.py --dry-run                              # build the prompts without calling the model
```

Model used for the reported results: `gemini-3.5-flash-lite`, temperature 0. Each call is an independent request, so the strategies do not see each other's answers. Both strategies get exactly the same paper text, so only the prompt differs. The model's answers can still vary slightly between runs.

## Evaluation

Each output was compared by hand with the matching gold label: whether the conflict type matches, whether the conflicting claim is correct, and an explanation score from 1 (wrong) to 5 (as good as the reference). The results table and discussion are in the report.
