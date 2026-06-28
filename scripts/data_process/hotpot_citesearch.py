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
"""
Preprocess HotpotQA into CiteSearch-R1 training data.

The generated data keeps Search-R1's QA parquet shape, adds citation-specific
ground truth, and writes a local jsonl corpus for BM25/dense retrieval.
"""

import argparse
import hashlib
import json
import os
from typing import Dict, Iterable, List, Tuple

import datasets

from verl.utils.hdfs_io import copy, makedirs


DATA_SOURCE = "hotpot_citesearch"


def load_hotpotqa():
    """Load HotpotQA with compatibility for the two common HF dataset names."""
    try:
        return datasets.load_dataset("hotpotqa/hotpot_qa", "distractor")
    except Exception as first_error:
        try:
            return datasets.load_dataset("hotpot_qa", "distractor")
        except Exception:
            raise first_error


def make_prefix(question: str, template_type: str = "base") -> str:
    if template_type != "base":
        raise NotImplementedError(f"Unknown template_type: {template_type}")

    question = question.strip()
    if question and question[-1] != "?":
        question += "?"

    return f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you lack knowledge, call a search engine by writing <search> query </search>; it will return top results between <information> and </information>. \
You can search multiple times. \
When you have enough evidence, provide the final response with exactly these fields: <answer> short answer </answer><cite> Doc 1; Doc 2 </cite><confidence> low|medium|high </confidence>. \
Cite only document numbers or titles that appeared in <information>. \
If the retrieved evidence is insufficient, answer <answer> INSUFFICIENT_EVIDENCE </answer><cite></cite><confidence> low </confidence>. \
Question: {question}\n"""


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, list):
        return value
    return list(value)


def iter_context_docs(example: Dict) -> Iterable[Tuple[str, List[str]]]:
    """Yield (title, sentences) from HotpotQA context variants."""
    context = example.get("context", {})
    if isinstance(context, dict):
        titles = _as_list(context.get("title"))
        sentences = _as_list(context.get("sentences"))
        for title, doc_sentences in zip(titles, sentences):
            yield str(title), [str(sentence) for sentence in _as_list(doc_sentences)]
        return

    for item in _as_list(context):
        if isinstance(item, dict):
            title = item.get("title", "")
            sentences = item.get("sentences", item.get("text", []))
        else:
            title = item[0] if len(item) > 0 else ""
            sentences = item[1] if len(item) > 1 else []
        yield str(title), [str(sentence) for sentence in _as_list(sentences)]


def extract_supporting_facts(example: Dict) -> Tuple[List[str], List[Dict]]:
    """Return unique supporting titles and richer fact metadata."""
    supporting = example.get("supporting_facts", {})
    title_to_sentences = {title: sentences for title, sentences in iter_context_docs(example)}
    facts = []

    if isinstance(supporting, dict):
        titles = _as_list(supporting.get("title"))
        sent_ids = _as_list(supporting.get("sent_id", supporting.get("sent_ids")))
        pairs = zip(titles, sent_ids)
    else:
        pairs = []
        for item in _as_list(supporting):
            if isinstance(item, dict):
                pairs.append((item.get("title", ""), item.get("sent_id", item.get("sent_idx", -1))))
            else:
                title = item[0] if len(item) > 0 else ""
                sent_id = item[1] if len(item) > 1 else -1
                pairs.append((title, sent_id))

    for title, sent_id in pairs:
        try:
            sent_idx = int(sent_id)
        except (TypeError, ValueError):
            sent_idx = -1
        sentences = title_to_sentences.get(str(title), [])
        sentence = sentences[sent_idx] if 0 <= sent_idx < len(sentences) else ""
        facts.append({"title": str(title), "sent_id": sent_idx, "sentence": sentence})

    supporting_titles = sorted({fact["title"] for fact in facts if fact["title"]})
    return supporting_titles, facts


def doc_id_for(title: str, text: str) -> str:
    digest = hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:16]
    return f"hotpot_{digest}"


def add_docs_to_corpus(example: Dict, corpus_by_id: Dict[str, Dict]) -> None:
    for title, sentences in iter_context_docs(example):
        text = " ".join(sentence.strip() for sentence in sentences if sentence.strip())
        if not title or not text:
            continue
        doc_id = doc_id_for(title, text)
        corpus_by_id.setdefault(doc_id, {"id": doc_id, "contents": f"{title}\n{text}"})


def process_example(example: Dict, idx: int, split: str, template_type: str) -> Dict:
    supporting_titles, supporting_facts = extract_supporting_facts(example)
    answer = str(example.get("answer", "")).strip()
    question = make_prefix(str(example.get("question", "")), template_type=template_type)
    solution = {
        "target": [answer],
        "supporting_titles": supporting_titles,
        "supporting_facts": supporting_facts,
        "answerable": True,
    }

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": question}],
        "ability": "evidence-grounded-search",
        "reward_model": {"style": "rule", "ground_truth": solution},
        "extra_info": {"split": split, "index": idx},
    }


def select_split(dataset, size: int, seed: int):
    if size is None or size < 0:
        return dataset
    size = min(size, len(dataset))
    return dataset.shuffle(seed=seed).select(range(size))


def build_processed_split(dataset, split: str, template_type: str) -> datasets.Dataset:
    rows = [process_example(example, idx, split, template_type) for idx, example in enumerate(dataset)]
    return datasets.Dataset.from_list(rows)


def write_corpus(corpus_by_id: Dict[str, Dict], path: str) -> None:
    with open(path, "w") as f:
        for doc_id in sorted(corpus_by_id):
            f.write(json.dumps(corpus_by_id[doc_id], ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="./data/hotpot_citesearch")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--template_type", type=str, default="base")
    parser.add_argument("--train_size", type=int, default=-1)
    parser.add_argument("--test_size", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_hotpotqa()
    train_raw = select_split(dataset["train"], args.train_size, args.seed)
    test_split = "validation" if "validation" in dataset else "test"
    test_raw = select_split(dataset[test_split], args.test_size, args.seed)

    os.makedirs(args.local_dir, exist_ok=True)

    corpus_by_id = {}
    for example in train_raw:
        add_docs_to_corpus(example, corpus_by_id)
    for example in test_raw:
        add_docs_to_corpus(example, corpus_by_id)

    train_dataset = build_processed_split(train_raw, "train", args.template_type)
    test_dataset = build_processed_split(test_raw, "test", args.template_type)

    train_dataset.to_parquet(os.path.join(args.local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(args.local_dir, "test.parquet"))
    write_corpus(corpus_by_id, os.path.join(args.local_dir, "corpus.jsonl"))

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=args.local_dir, dst=args.hdfs_dir)


if __name__ == "__main__":
    main()
