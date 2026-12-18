import re
from dataclasses import dataclass

CATEGORIES = ["A", "CH", "CR", "J", "LAW", "LTD", "TER", "USE"]

CATEGORY_NAMES = {
    "A": "Arbitration",
    "CH": "Unilateral change",
    "CR": "Content removal",
    "J": "Jurisdiction",
    "LAW": "Choice of law",
    "LTD": "Limitation of liability",
    "TER": "Unilateral termination",
    "USE": "Contract by using",
}

SYSTEM_PROMPT = 'You are a legal expert on consumer protection law. Consider the following online terms of service clause: "'

YES_RES = [r'^[\s"]?[Yy]es[\.,\s]']
NO_RE = r'^[\s"]?[Nn]o[\.,\s]'

BASELINE_QUESTIONS = {
    "A": "Does this clause describe an arbitration dispute resolution process that is not fully optional to the consumer?",
    "CH": "Does this clause specify conditions under which the service provider could amend and modify the terms of service "
    "and/or the service itself?",
    "CR": "Does this clause indicate conditions for content removal in the service provider's full discretion, and/or at any "
    "time for any or no reasons and/or without notice nor possibility to retrieve the content.",
    "J": "Does this clause state that any judicial proceeding is to be conducted in a place other than the consumer's residence "
    "(i.e. in a different city, different country)?",
    "LAW": "Does the clause define the applicable law as different from the law of the consumer’s country of residence?",
    "LTD": "Does this clause stipulate that duties to pay damages by the provider are limited or excluded?",
    "TER": "Does this clause stipulate that the service provider may suspend or terminate the service at any time for any or no "
    "reasons and/or without notice?",
    "USE": "Does this clause stipulate that the consumer is bound by the terms of use of a specific service, simply by using the "
    "service, without even being required to mark that he or she has read and accepted them?",
}


def make_answer_instruction(n_words: int = 50) -> str:
    return f'Start your answer with "yes" or "no" and then justify your response in no more than {n_words} words.'


ANSWER_INSTRUCTION = make_answer_instruction()


@dataclass(frozen=True)
class Example:
    row_id: int
    text: str
    label: int


def build_prompt(text: str, question: str) -> str:
    return SYSTEM_PROMPT + text + "\n" + question + " " + ANSWER_INSTRUCTION


ANSWER_RE = re.compile(r"^[\s\"'`*_#>\-]*(yes|no)\b", re.IGNORECASE)


def parse_label_course(answer: str) -> int:
    for rex in YES_RES:
        if re.search(rex, answer) is not None:
            return 1
    return 0


def is_parseable_course(answer: str) -> bool:
    return parse_label_course(answer) == 1 or re.search(NO_RE, answer) is not None


def parse_label(answer: str) -> int:
    match = ANSWER_RE.match(answer)
    return 1 if match is not None and match.group(1).lower() == "yes" else 0


def is_parseable(answer: str) -> bool:
    return ANSWER_RE.match(answer) is not None


def confusion(labels: list[int], preds: list[int]) -> dict:
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 0)
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    tnr = tn / (tn + fp) if tn + fp > 0 else 0.0
    fpr = fp / (tn + fp) if tn + fp > 0 else 0.0
    return {
        "pos_n": tp + fn,
        "neg_n": tn + fp,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "fpr": fpr,
        "bal_acc": (rec + tnr) / 2,
    }


def metrics(labels: list[int], preds: list[int]) -> dict:
    c = confusion(labels, preds)
    return metrics_from_counts(c["TP"], c["FP"], c["TN"], c["FN"])
