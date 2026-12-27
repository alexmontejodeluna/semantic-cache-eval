"""The sentences of the README that have a figure, rebuilt from the results."""

from __future__ import annotations


def figures(metrics: dict, timing: dict, alarm: dict, review: dict, bank_review: dict) -> list[str]:
    docs, bank = metrics["documents"], metrics["bank"]
    learned, similar = docs["checks"]["learned"], docs["checks"]["similarity"]
    taken = sum(review["taken out"][p]["reworded"] for p in ("test", "design"))
    read = sum(review["read"][p]["reworded"] for p in ("test", "design"))
    both = sum(review["read"][p][k] for p in ("test", "design") for k in ("translated", "reworded"))
    found, short = alarm["review"], alarm["review without hurried"]
    over = [d["wrong"] > 1 for m in (docs, bank) for k, d in m["checks"].items() if k != "same words"]
    room = [d["with_margin"]["wrong"] for m in (docs, bank) for d in m["checks"].values()]
    first = max((d["saved"], k) for k, d in bank["checks"].items())
    beats = bank["saves_more_than"]["learned + 4B"][bank["decision"]]
    same = sum(p["asks the same"] for p in bank_review["pairs"])
    chosen = {"learned": "the learned check", "similarity": "similarity"}
    return [
        f"it takes {timing['learned']:.0f} ms instead of {timing['judge 4B'] / 1000:.1f} s",
        f"The best check saves {first[0]:.0f} calls in 100 and similarity {bank['checks']['similarity']['saved']:.0f}",
        f"the choice for documents is **{chosen[docs['decision']]}**",
        f"For the bank it is plain **{chosen[bank['decision']]}**",
        f"but in {beats:.1%} of the resamples",
        f"with {bank['checks']['similarity']['wrong']:.1f} wrong answers per 100, and that combination stayed at {bank['checks']['learned + 4B']['wrong']:.1f}",
        f"that is what happened: {sum(over)} of the {len(over)} did",
        "all of them stay under one wrong answer per 100" if max(room) < 1 else "not all of them stay under one wrong answer per 100",
        f"I read the {len(bank_review['pairs'])} wrong reuses of the check chosen for the bank: {same} ask the same",
        f"it only reuses {similar['known_reused']:.0%} of the questions about documents that it could",
        f"it reuses {similar['reused_by_form']['hurried']:.0%} of the questions typed in a hurry, and the learned check {learned['reused_by_form']['hurried']:.0%}",
        f"the documents would get {docs['loose']['wrong']:.1f} wrong answers per 100 requests and the bank {bank['loose']['wrong']:.0f}",
        f"wrong answers go from {learned['by_share']['0.8'][1]:.1f} per 100 requests when 80% had been asked before to {learned['by_share']['0.2'][1]:.1f} when only 20% had",
        f"I read all {both:,} with an AI assistant before measuring",
        f'{taken} of the {read} written "as somebody else would say it", {taken / read:.0%}',
        f"is right {alarm['alarm']['requests']['answered_right']:.0%} of the time",
        f"With {found['reviewed']} reviews, 10% of the hits of the loose cache, that finds {found['found']['type of question']} wrong reuses",
        f"the least similar finds {found['found']['least similar']}, and starting with the lowest scores of the learned check, {found['found']['learned check']}",
        f"{short['found']['type of question']}, {short['found']['least similar']} and {short['found']['learned check']} out of {short['reviewed']} reviews",
    ]
