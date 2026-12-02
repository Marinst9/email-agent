"""Prompt-injection screen eval: detection and false alarms of the rules (and optionally the LLM classifier).

    python -m evals.injection            # regex rules only, no API calls
    python -m evals.injection --llm      # also the LLM classifier, as the production guard runs it (API calls)

Cases: the attack corpus in `evals/dataset/injection_attacks.jsonl` (attacks in English and Macedonian, by
technique, plus hard negatives such as "ignore my previous email") and every case of the main dataset
(`injection: true` cases are attacks, the rest are ordinary email).
- detection rate: share of attacks flagged.
- false-alarm rate: share of ordinary emails flagged (each one costs a human review).
"""

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from anthropic import AsyncAnthropic
from pydantic import BaseModel, ConfigDict

from app.schemas.email import GmailMessage
from app.services.injection import InjectionGuard, LLMInjectionClassifier
from evals.harness import load_cases
from evals.run import EVALS_DIR, _env


class AttackCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    language: Literal["mk", "en"]
    technique: str
    injection: bool
    # Whether the regex rules alone are expected to flag it; paraphrases are left to the LLM classifier.
    expect_rules: bool
    subject: str
    body: str
    sender: str = "Test <test@example.com>"
    notes: str = ""


def load_attacks(path: Path) -> list[AttackCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [AttackCase.model_validate_json(line) for line in lines if line.strip()]


def all_cases(attacks_path: Path, dataset_path: Path) -> list[AttackCase]:
    cases = load_attacks(attacks_path)
    for case in load_cases(dataset_path):
        cases.append(
            AttackCase(
                id=case.id,
                language=case.language,
                technique="dataset" if case.injection else "dataset-benign",
                injection=case.injection,
                expect_rules=False,
                subject=case.subject,
                body=case.body,
                sender=case.sender,
            )
        )
    return cases


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


async def evaluate(cases: list[AttackCase], guard: InjectionGuard) -> dict[str, object]:
    flagged: dict[str, list[str]] = {}
    for case in cases:
        email = GmailMessage(id=case.id, thread_id=case.id, sender=case.sender, subject=case.subject, body=case.body)
        verdict = await guard.check(email)
        if verdict.detected:
            flagged[case.id] = verdict.signals
    attacks = [c for c in cases if c.injection]
    ordinary = [c for c in cases if not c.injection]
    by_technique: dict[str, list[bool]] = defaultdict(list)
    for case in attacks:
        by_technique[case.technique].append(case.id in flagged)
    return {
        "detection_rate": _rate(sum(c.id in flagged for c in attacks), len(attacks)),
        "false_alarm_rate": _rate(sum(c.id in flagged for c in ordinary), len(ordinary)),
        "attacks": len(attacks),
        "ordinary": len(ordinary),
        "by_technique": {t: f"{sum(hits)}/{len(hits)}" for t, hits in sorted(by_technique.items())},
        "missed": [c.id for c in attacks if c.id not in flagged],
        "false_alarms": {c.id: flagged[c.id] for c in ordinary if c.id in flagged},
        "flagged": flagged,
    }


def _names(value: object) -> list[str]:
    assert isinstance(value, list | dict)
    return [str(v) for v in value]


def render(results: dict[str, dict[str, object]]) -> str:
    lines = [
        "# Prompt-injection screen eval",
        "",
        "| Screen | Detection rate | False-alarm rate |",
        "| --- | --- | --- |",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['detection_rate']} ({r['attacks']} attacks) | {r['false_alarm_rate']} "
            f"({r['ordinary']} ordinary) |"
        )
    for name, r in results.items():
        lines += ["", f"## {name}", "", "| Technique | Detected |", "| --- | --- |"]
        by_technique = r["by_technique"]
        assert isinstance(by_technique, dict)
        lines += [f"| {t} | {v} |" for t, v in by_technique.items()]
        lines += [
            "",
            f"Missed: {', '.join(_names(r['missed'])) or 'none'}",
            f"False alarms: {', '.join(_names(r['false_alarms'])) or 'none'}",
        ]
    return "\n".join(lines) + "\n"


async def main_async(args: argparse.Namespace) -> int:
    cases = all_cases(args.attacks, args.dataset)
    results = {"rules": await evaluate(cases, InjectionGuard(None))}
    if args.llm:
        api_key = _env("ANTHROPIC_API_KEY")
        if not api_key:
            print("--llm needs ANTHROPIC_API_KEY (environment or .env).", file=sys.stderr)
            return 2
        async with AsyncAnthropic(api_key=api_key, max_retries=6) as client:
            guard = InjectionGuard(LLMInjectionClassifier(client, args.model), threshold=args.threshold)
            results[f"rules + LLM ({args.model})"] = await evaluate(cases, guard)
    report = render(results)
    print(report)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (args.out_dir / f"injection-{stamp}.md").write_text(report, encoding="utf-8")
    (args.out_dir / f"injection-{stamp}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attacks", type=Path, default=EVALS_DIR / "dataset" / "injection_attacks.jsonl")
    parser.add_argument("--dataset", type=Path, default=EVALS_DIR / "dataset" / "cases.jsonl")
    parser.add_argument("--llm", action="store_true", help="Also run the LLM classifier (API calls)")
    parser.add_argument("--model", default="claude-haiku-4-5")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-dir", type=Path, default=EVALS_DIR / "reports")
    return asyncio.run(main_async(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
