import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PROMPT_DIR = ROOT / "prompts"
OUTPUT_DIR = ROOT / "outputs"

CONFLICT_TYPES = {
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
}
REQUIRED_KEYS = {"conflicting_claim", "conflict_type", "explanation"}

DEFAULT_MODEL = "gemini-3.5-flash-lite"

def call_gemini(prompt: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    return response.text


def build_prompt(template: str, paper_a: str, paper_b: str) -> str:
    # str.replace instead of str.format, because the templates contain JSON braces
    return template.replace("{PAPER_A}", paper_a.strip()).replace("{PAPER_B}", paper_b.strip())


def parse_json(raw: str) -> dict:
    """Parse the model's answer, tolerating markdown fences or text around the JSON."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def check_output(answer: dict) -> list:
    """Return a list of problems with the answer's format (empty if it is valid)."""
    problems = []
    missing = REQUIRED_KEYS - answer.keys()
    if missing:
        problems.append(f"missing keys: {sorted(missing)}")
    if answer.get("conflict_type") not in CONFLICT_TYPES:
        problems.append(f"unknown conflict_type: {answer.get('conflict_type')!r}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model name (default depends on provider)")
    parser.add_argument("--pairs", nargs="*", help="pair folders to run, e.g. pair1 pair2 (default: all)")
    parser.add_argument("--strategies", nargs="*", help="prompt names to run, e.g. zero_shot (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="write the filled-in prompts without calling an LLM")
    args = parser.parse_args()

    model = args.model or DEFAULT_MODEL
    pairs = args.pairs or sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    strategies = args.strategies or sorted(p.stem for p in PROMPT_DIR.glob("*.txt"))

    OUTPUT_DIR.mkdir(exist_ok=True)

    for pair in pairs:
        paper_a = (DATA_DIR / pair / "paper_a.txt").read_text(encoding="utf-8")
        paper_b = (DATA_DIR / pair / "paper_b.txt").read_text(encoding="utf-8")

        for strategy in strategies:
            template = (PROMPT_DIR / f"{strategy}.txt").read_text(encoding="utf-8")
            prompt = build_prompt(template, paper_a, paper_b)
            name = f"{pair}_{strategy}"

            if args.dry_run:
                print(f"[dry run] {name}: prompt built ({len(prompt)} characters)")
                continue

            print(f"{name}: calling gemini/{model} ...")
            raw = call_gemini(prompt, model)

            try:
                answer = parse_json(raw)
            except json.JSONDecodeError:
                print(f"  FAILED: the answer is not valid JSON. Model returned:\n{raw}")
                continue

            problems = check_output(answer)
            for problem in problems:
                print(f"  WARNING: {problem}")

            with open(OUTPUT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
                json.dump(answer, f, indent=2, ensure_ascii=False)
            print(f"  saved outputs/{name}.json (conflict_type: {answer.get('conflict_type')})")


if __name__ == "__main__":
    main()
