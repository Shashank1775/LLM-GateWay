"""Synthetic traffic where the right answer for every question is known.

An intent is a (task, language) pair, e.g. ("reverse a list", "Python"), and it
can be asked in several phrasings. A semantic cache hit is correct only if the
cached answer was for the same intent. The hard near-misses are built in:
* same task, different language: "...in Python?" vs "...in Java?"
* similar task, same language: "reverse a list" vs "reverse a string"

Popularity follows a Zipf distribution (a few questions are asked constantly,
most rarely), which is what real traffic looks like and what makes caching pay.
"""
from __future__ import annotations

import random
import re

from llmgw.gateway.keys import normalize_text

TASKS = [
    "reverse a list", "reverse a string", "sort a dictionary by value", "read a file line by line",
    "convert a string to an integer", "remove duplicates from a list", "merge two dictionaries",
    "check if a key exists in a map", "split a string by commas", "get the current date and time",
    "make an HTTP GET request", "parse JSON from a string", "write text to a file",
    "find the maximum value in an array", "concatenate two strings", "iterate over a dictionary",
    "generate a random number", "round a number to two decimals", "check if a string contains a substring",
    "convert a list to a set", "count occurrences of each item", "flatten a nested list",
    "sort a list of objects by a field", "handle exceptions", "create a thread", "measure execution time",
    "format a date as a string", "replace text in a string", "trim whitespace from a string",
    "check if a file exists",
]
LANGS = ["Python", "JavaScript", "Java", "C++", "Go", "Rust", "TypeScript", "C#"]
TEMPLATES = [
    "How do I {task} in {lang}?",
    "How can I {task} using {lang}?",
    "What's the best way to {task} in {lang}?",
    "{lang}: how to {task}",
    "In {lang}, how would you {task}?",
    "Show me how to {task} with {lang}.",
]

INTENTS = [(t, l) for t in TASKS for l in LANGS]


def gt_key(q: str) -> str:
    """Ground-truth key: what a person would consider the same text."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9#+ ]", "", normalize_text(q))).strip()


GT: dict[str, int] = {
    gt_key(tpl.format(task=t, lang=l)): i for i, (t, l) in enumerate(INTENTS) for tpl in TEMPLATES
}


def surface_noise(q: str, rng: random.Random) -> str:
    """Typing variations: these should all become exact or near-exact hits."""
    choice = rng.randrange(4)
    if choice == 0:
        return q.lower()
    if choice == 1:
        return q.replace(" ", "  ", 1)
    if choice == 2:
        return q.rstrip("?.")
    return q.rstrip("?.") + "??"


def make_workload(n: int, seed: int = 0, zipf_s: float = 1.1, p_canonical: float = 0.5,
                  p_noise: float = 0.4) -> list[dict]:
    rng = random.Random(seed)
    order = list(range(len(INTENTS)))
    rng.shuffle(order)  # which intents are popular is random, not alphabetical
    weights = [1.0 / (rank + 1) ** zipf_s for rank in range(len(order))]
    out = []
    for _ in range(n):
        intent = order[rng.choices(range(len(order)), weights)[0]]
        task, lang = INTENTS[intent]
        if rng.random() < p_canonical:
            q = TEMPLATES[0].format(task=task, lang=lang)
            if rng.random() < p_noise:
                q = surface_noise(q, rng)
        else:
            q = rng.choice(TEMPLATES[1:]).format(task=task, lang=lang)
        out.append({"q": q, "intent": intent})
    return out


def labeled_pairs(n: int = 4000, seed: int = 1) -> list[tuple[str, str, int, str]]:
    """(q1, q2, same_intent, kind) pairs for choosing a similarity threshold."""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        t, l = rng.choice(INTENTS)
        a, b = rng.sample(TEMPLATES, 2)
        kind = rng.randrange(4)
        if kind == 0:  # paraphrase: same intent, different template
            pairs.append((a.format(task=t, lang=l), b.format(task=t, lang=l), 1, "paraphrase"))
        elif kind == 1:  # same words, different language
            l2 = rng.choice([x for x in LANGS if x != l])
            pairs.append((a.format(task=t, lang=l), a.format(task=t, lang=l2), 0, "other-language"))
        elif kind == 2:  # same language, different task
            t2 = rng.choice([x for x in TASKS if x != t])
            pairs.append((a.format(task=t, lang=l), a.format(task=t2, lang=l), 0, "other-task"))
        else:  # paraphrase with a typing variation
            pairs.append((a.format(task=t, lang=l), surface_noise(a.format(task=t, lang=l), rng), 1, "typo"))
    return pairs
