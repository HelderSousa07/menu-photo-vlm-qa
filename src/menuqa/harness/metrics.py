import math
from dataclasses import dataclass

from menuqa.rules import RULES

GATE_ACCURACY = 0.94
GATE_RECALL = 0.90  # at most 1 bad photo in 10 may reach the menu


@dataclass
class Confusion:
    """Positive = rejected / rule violated."""
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def accuracy_ci(self) -> tuple[float, float]:
        """95% Wilson interval for accuracy: how far the score could move with another sample of this size."""
        n = self.total
        if not n:
            return (0.0, 0.0)
        z, p = 1.96, self.accuracy
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (max(0.0, mid - half), min(1.0, mid + half))

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, true: bool, pred: bool) -> None:
        if true and pred:
            self.tp += 1
        elif true:
            self.fn += 1
        elif pred:
            self.fp += 1
        else:
            self.tn += 1


def passes_gate(c: "Confusion", accuracy: float = GATE_ACCURACY, recall: float = GATE_RECALL) -> bool:
    """Release gate: accuracy and recall on bad photos. With no bad photos there is nothing to miss."""
    return c.accuracy >= accuracy and (c.tp + c.fn == 0 or c.recall >= recall)


def confusion(y_true: list[bool], y_pred: list[bool]) -> Confusion:
    c = Confusion()
    for t, p in zip(y_true, y_pred, strict=True):
        c.add(t, p)
    return c


def compute_metrics(rows: list[dict]) -> dict:
    overall = Confusion()
    by_cat: dict[str, Confusion] = {}
    by_rule = {r: Confusion() for r in RULES}
    rejected_hit = right_reason = errors = 0
    for row in rows:
        true = row["expected"] == "rejeitada"
        failed = row.get("error") is not None
        pred = (not true) if failed else not row["approved"]
        overall.add(true, pred)
        by_cat.setdefault(row["category"], Confusion()).add(true, pred)
        violated = row["violated_rule"]
        if failed:
            errors += 1
            if violated:
                by_rule[violated].add(True, False)
            continue
        for r in RULES:
            by_rule[r].add(r == violated, row["rules"][r] is False)
        if true and pred:
            rejected_hit += 1
            right_reason += row["rules"].get(violated) is False
    return {
        "overall": overall,
        "by_category": by_cat,
        "by_rule": by_rule,
        "right_reason_rate": right_reason / rejected_hit if rejected_hit else 0.0,
        "errors": errors,
    }
