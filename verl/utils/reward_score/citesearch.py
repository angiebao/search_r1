# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rule-based rewards for CiteSearch-R1."""

import re
import string
from typing import Dict, List, Tuple


INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
VALID_CONFIDENCE = {"low", "medium", "high"}


def normalize_answer(text: str) -> str:
    def remove_articles(value):
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value):
        return " ".join(value.split())

    def remove_punc(value):
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(str(text).lower())))


def normalize_title(text: str) -> str:
    return normalize_answer(text)


def _last_tag(text: str, tag: str):
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return None
    return matches[-1].strip()


def extract_answer(text: str):
    return _last_tag(text, "answer")


def extract_citation(text: str):
    return _last_tag(text, "cite")


def extract_confidence(text: str):
    value = _last_tag(text, "confidence")
    return value.lower().strip() if value is not None else None


def count_searches(text: str) -> int:
    return len(re.findall(r"<search>.*?</search>", text, flags=re.DOTALL | re.IGNORECASE))


def answer_matches(prediction: str, targets: List[str]) -> bool:
    if prediction is None:
        return False
    pred_norm = normalize_answer(prediction)
    for target in targets:
        target_norm = normalize_answer(target)
        if pred_norm == target_norm or target_norm in pred_norm or pred_norm in target_norm:
            return True
    return False


def parse_information_docs(text: str) -> Dict[int, Dict[str, str]]:
    docs = {}
    blocks = re.findall(r"<information>(.*?)</information>", text, flags=re.DOTALL | re.IGNORECASE)
    doc_pattern = re.compile(
        r"Doc\s+(\d+)\s*\(Title:\s*(.*?)\)\s*(.*?)(?=\nDoc\s+\d+\s*\(Title:|\Z)",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for block in blocks:
        for match in doc_pattern.finditer(block.strip()):
            doc_num = int(match.group(1))
            title = match.group(2).strip().strip('"')
            body = match.group(3).strip()
            docs[doc_num] = {"title": title, "text": body, "contents": f"{title}\n{body}"}
    return docs


def split_citations(citation_text: str) -> List[str]:
    if citation_text is None or not citation_text.strip():
        return []
    chunks = re.split(r"[;\n]+", citation_text)
    refs = []
    for chunk in chunks:
        cleaned = chunk.strip().strip(",")
        if not cleaned:
            continue
        comma_parts = [part.strip() for part in cleaned.split(",") if part.strip()]
        if len(comma_parts) > 1 and all(re.fullmatch(r"(?:Doc\s*)?\d+", part, re.IGNORECASE) for part in comma_parts):
            refs.extend(comma_parts)
        else:
            refs.append(cleaned)
    return refs


def resolve_cited_titles(citation_text: str, docs: Dict[int, Dict[str, str]]) -> Tuple[List[str], List[Dict[str, str]]]:
    titles = []
    cited_docs = []
    for ref in split_citations(citation_text):
        doc_match = re.fullmatch(r"(?:Doc\s*)?(\d+)", ref.strip(), flags=re.IGNORECASE)
        if doc_match:
            doc = docs.get(int(doc_match.group(1)))
            if doc:
                titles.append(doc["title"])
                cited_docs.append(doc)
            continue
        title = re.sub(r"^Title:\s*", "", ref, flags=re.IGNORECASE).strip().strip('"')
        titles.append(title)
        for doc in docs.values():
            if normalize_title(doc["title"]) == normalize_title(title):
                cited_docs.append(doc)
                break
    return titles, cited_docs


def title_f1(predicted_titles: List[str], gold_titles: List[str]) -> float:
    pred = {normalize_title(title) for title in predicted_titles if normalize_title(title)}
    gold = {normalize_title(title) for title in gold_titles if normalize_title(title)}
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    overlap = len(pred & gold)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def cited_evidence_contains_answer(cited_docs: List[Dict[str, str]], targets: List[str]) -> bool:
    for doc in cited_docs:
        doc_text = normalize_answer(doc.get("contents", ""))
        for target in targets:
            if normalize_answer(target) and normalize_answer(target) in doc_text:
                return True
    return False


def is_valid_final_format(text: str) -> bool:
    answer = extract_answer(text)
    cite = extract_citation(text)
    confidence = extract_confidence(text)
    if answer is None or cite is None or confidence not in VALID_CONFIDENCE:
        return False
    answer_pos = text.lower().rfind("<answer>")
    cite_pos = text.lower().rfind("<cite>")
    conf_pos = text.lower().rfind("<confidence>")
    return answer_pos < cite_pos < conf_pos


def is_insufficient_answer(answer: str) -> bool:
    return normalize_answer(answer) == normalize_answer(INSUFFICIENT_EVIDENCE)


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0, **kwargs):
    """Compute a bounded CiteSearch-R1 reward.

    The reward is intentionally decomposable for W&B reporting extensions:
    answer correctness, citation quality, evidence support, final format,
    confidence calibration, and a small search-count penalty.
    """
    targets = ground_truth.get("target", [])
    if isinstance(targets, str):
        targets = [targets]
    supporting_titles = ground_truth.get("supporting_titles", [])
    answerable = ground_truth.get("answerable", True)

    answer = extract_answer(solution_str)
    citation = extract_citation(solution_str)
    confidence = extract_confidence(solution_str)
    docs = parse_information_docs(solution_str)
    cited_titles, cited_docs = resolve_cited_titles(citation or "", docs)

    valid_format = is_valid_final_format(solution_str)
    answer_correct = answer_matches(answer, targets)
    insufficient = is_insufficient_answer(answer or "")
    cite_f1 = title_f1(cited_titles, supporting_titles)
    evidence_support = cited_evidence_contains_answer(cited_docs, targets)

    total = 0.0

    if answerable:
        total += 0.45 if answer_correct else 0.0
        total += 0.25 * cite_f1
        total += 0.10 if evidence_support else 0.0
        total += 0.10 if valid_format else 0.0

        if confidence == "high" and answer_correct and cite_f1 >= 0.99 and evidence_support:
            total += 0.10
        elif confidence == "medium" and answer_correct and cite_f1 > 0:
            total += 0.07
        elif confidence == "low" and not answer_correct:
            total += 0.05
        elif confidence == "high" and not answer_correct:
            total -= 0.05
    else:
        no_citations = len(split_citations(citation or "")) == 0
        total += 0.45 if insufficient else 0.0
        total += 0.25 if no_citations else 0.0
        total += 0.10 if valid_format else 0.0
        total += 0.10 if confidence == "low" and insufficient else 0.0

    search_penalty = min(max(count_searches(solution_str) - 2, 0) * 0.02, 0.08)
    total -= search_penalty

    return max(0.0, min(float(score), total))
