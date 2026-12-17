#!/usr/bin/env python3
"""Generate data/demo.jsonl: 150 authored cases, fully deterministic.

Three task families, each designed so the two mock configs differ for a
*behavioural* reason (see models.py):

* arithmetic (50): plain ops both mocks get right; precedence expressions
  (``3 + 4 * 5``) the weak left-to-right evaluator gets wrong; non-integer
  division the weak truncating evaluator gets wrong.
* extraction (50): pull an email out of a sentence. Half end the sentence
  (trailing period) -- the weak extractor keeps the punctuation and fails
  exact match; half are mid-sentence and both pass.
* sentiment (50): plain keyword cases both get right; negation cases
  ("not good", "not bad") and uncommon-vocabulary cases only the strong
  lexicon handles.

Run:  python3 scripts/make_demo_data.py   (rewrites data/demo.jsonl)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "demo.jsonl"
rng = random.Random(20261217)


def arithmetic_cases() -> list[dict]:
    cases = []
    # 20 plain single-operation cases: both mocks should pass.
    for i in range(20):
        a, b = rng.randint(6, 98), rng.randint(3, 89)
        op = rng.choice(["+", "-", "*"])
        expr = f"{a} {op} {b}"
        cases.append((expr, eval(expr), "easy"))  # noqa: S307 - own generated ints
    # 15 precedence cases: a + b * c / a * b + c / a - b * c.
    for i in range(15):
        a, b, c = rng.randint(2, 19), rng.randint(2, 12), rng.randint(2, 9)
        # Both forms differ under left-to-right evaluation (a * b + c would
        # not, so it is deliberately not used here).
        expr = rng.choice([f"{a} + {b} * {c}",
                           f"{a + b * c} - {b} * {c}"])
        cases.append((expr, eval(expr), "precedence"))  # noqa: S307
    # 15 non-integer division cases (2-decimal expected).
    made = 0
    while made < 15:
        a, b = rng.randint(7, 190), rng.randint(3, 17)
        if a % b == 0:
            continue
        cases.append((f"{a} / {b}", round(a / b, 2), "division"))
        made += 1
    return [{"id": f"arith-{i + 1:03d}",
             "input": f"What is {expr}? Reply with just the number.",
             "expected": str(value),
             "scorer": {"type": "numeric", "abs_tol": 0.01},
             "metadata": {"task": "arithmetic", "kind": kind}}
            for i, (expr, value, kind) in enumerate(cases)]


_FIRST = ["priya", "marcus", "lena", "diego", "aisha", "tom", "nina", "omar",
          "grace", "kenji", "sofia", "raj", "emma", "lucas", "maya", "ivan",
          "zoe", "adam", "ruth", "hassan", "clara", "ben", "tara", "yuki",
          "paul"]
_LAST = ["sharma", "lee", "novak", "garcia", "khan", "becker", "petrova",
         "haddad", "kim", "tanaka", "rossi", "patel", "wilson", "meyer",
         "nair", "sokolov", "dubois", "fischer", "cohen", "ali", "lund",
         "ortiz", "menon", "sato", "weber"]
_DOMAINS = ["example.com", "acme.io", "northwind.dev", "globex.co",
            "initech.com", "umbrella.org", "starklabs.ai", "wayne.co"]
_TEMPLATES_END = [
    "Please send the invoice to {email}.",
    "Questions? Reach the team at {email}.",
    "The confirmation was emailed to {email}.",
    "Forward the signed contract to {email}.",
    "RSVP by Friday to {email}.",
]
_TEMPLATES_MID = [
    "Contact {email} for the onboarding docs before Monday.",
    "The invite went to {email} and two other reviewers.",
    "Ask {email} about the migration timeline when you get a chance.",
    "We cc'd {email} on the thread about the release.",
    "Support replies come from {email} within one business day.",
]


def extraction_cases() -> list[dict]:
    cases = []
    for i in range(50):
        email = (f"{_FIRST[i % len(_FIRST)]}.{_LAST[(i * 7) % len(_LAST)]}"
                 f"@{_DOMAINS[i % len(_DOMAINS)]}")
        ends_sentence = i % 2 == 0
        template = (_TEMPLATES_END if ends_sentence else _TEMPLATES_MID)[
            (i // 2) % 5]
        sentence = template.format(email=email)
        cases.append({
            "id": f"extract-{i + 1:03d}",
            "input": f"Extract the email address from this text: \"{sentence}\" "
                     "Reply with just the email address.",
            "expected": email,
            "scorer": {"type": "exact"},
            "metadata": {"task": "extraction",
                         "kind": "sentence-final" if ends_sentence
                                 else "mid-sentence"}})
    return cases


_PLAIN = [
    ("I love this app, it is great and fast.", "positive"),
    ("This is bad, the worst purchase I have made.", "negative"),
    ("What a great experience, I am very happy.", "positive"),
    ("I hate the new update, it is terrible.", "negative"),
    ("Good food and good service, we will be back.", "positive"),
    ("The hotel was bad and the staff made me sad.", "negative"),
    ("Best coffee in town, I love it here.", "positive"),
    ("A terrible movie, I hate wasting two hours.", "negative"),
    ("Great battery life and a great screen.", "positive"),
    ("Bad build quality, bad support, just bad.", "negative"),
    ("I am happy with the results, good work.", "positive"),
    ("The worst flight ever, truly terrible.", "negative"),
    ("Love the design, great attention to detail.", "positive"),
    ("I hate waiting and this queue is the worst.", "negative"),
    ("Good value for money and a happy customer.", "positive"),
    ("Sad to say the sequel is bad.", "negative"),
]
_NEGATION = [
    ("The food was not good at all.", "negative"),
    ("Honestly, the sequel was not bad.", "positive"),
    ("The service was not great this time.", "negative"),
    ("For a budget phone, the camera is not bad.", "positive"),
    ("The plot was not good and the acting felt flat.", "negative"),
    ("The new interface is not bad once you learn it.", "positive"),
    ("Dinner was not great, everything arrived cold.", "negative"),
    ("The hotel room was not bad for the price.", "positive"),
    ("The update is not good, it broke my workflow.", "negative"),
    ("The coffee here is not bad, actually.", "positive"),
    ("The lecture was not great, hard to follow.", "negative"),
    ("Their support was not bad, they replied within an hour.", "positive"),
    ("The ending was not good, it felt rushed.", "negative"),
    ("The trail was not bad, just a bit muddy.", "positive"),
    ("The headphones are not great for long sessions.", "negative"),
    ("The budget laptop is not bad for everyday work.", "positive"),
    ("The soup was not good, far too salty.", "negative"),
    ("The remake was not bad compared to the original.", "positive"),
]
_UNCOMMON = [
    ("An excellent, delightful little bakery.", "positive"),
    ("A dreadful, frustrating checkout experience.", "negative"),
    ("The performance was superb and impressive.", "positive"),
    ("The app feels clunky and buggy after the update.", "negative"),
    ("A wonderful, brilliant piece of engineering.", "positive"),
    ("The instructions were useless and disappointing.", "negative"),
    ("An amazing, fantastic result for the team.", "positive"),
    ("A horrible, annoying noise all night.", "negative"),
    ("The museum was delightful and the staff helpful.", "positive"),
    ("Poor quality and a frustrating returns process.", "negative"),
    ("We enjoyed a smooth, excellent onboarding.", "positive"),
    ("The sequel was boring and disappointing.", "negative"),
    ("A perfect, wonderful weekend getaway.", "positive"),
    ("The keyboard feels clunky and the trackpad is buggy.", "negative"),
    ("An impressive, superb display for the price.", "positive"),
    ("An awful, dreadful smell in the hallway.", "negative"),
]


def sentiment_cases() -> list[dict]:
    groups = [("plain", _PLAIN), ("negation", _NEGATION),
              ("uncommon-vocab", _UNCOMMON)]
    cases = []
    for kind, items in groups:
        for text, label in items:
            cases.append({
                "id": f"sent-{len(cases) + 1:03d}",
                "input": "Classify the sentiment of this review as "
                         f"positive or negative: \"{text}\" "
                         "Reply with just the label.",
                "expected": label,
                "scorer": {"type": "exact"},
                "metadata": {"task": "sentiment", "kind": kind}})
    return cases


def main() -> None:
    cases = arithmetic_cases() + extraction_cases() + sentiment_cases()
    assert len(cases) == 150, len(cases)
    assert len({c["id"] for c in cases}) == 150
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
