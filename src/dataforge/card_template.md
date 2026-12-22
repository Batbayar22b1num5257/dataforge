---
language:
- mn
pretty_name: DataForge Mongolian Clean Corpus
license: other
license_name: mixed-per-config
license_link: LICENSE.md
task_categories:
- text-generation
task_ids:
- language-modeling
size_categories:
- {{size_category}}
configs:
- config_name: wikipedia
  data_files: data/wikipedia/*.parquet
- config_name: cc100
  data_files: data/cc100/*.parquet
---

{{draft_banner}}# DataForge Mongolian Clean Corpus

Cleaned, deduplicated Khalkha Mongolian (Cyrillic) text for language-model
pre-training and NLP research, built from Mongolian Wikipedia and the
Mongolian part of CC-100. Every processing step is rule-based and
reproducible, every dropped document is logged with its reason, and the
filters were checked against blind human labels.

| Config | Documents | Words | Licence |
|---|---|---|---|
| `wikipedia` | {{wikipedia.docs_kept}} | {{wikipedia.words}} | CC BY-SA 3.0 + GFDL |
| `cc100` | {{cc100.docs_kept}} | {{cc100.words}} | No licence granted; see [Licensing](#licensing) |

```python
from datasets import load_dataset
wiki = load_dataset("{{hf_repo}}", "wikipedia", split="train")
web = load_dataset("{{hf_repo}}", "cc100", split="train")
```

**Товч (Mongolian):** Монгол Wikipedia болон CC-100-ийн монгол хэсгээс
цэвэрлэж, давхардлыг арилгасан кирилл монгол текст. Хоёр хэсэг тус бүр
өөрийн лиценз, нөхцөлтэй тул тусад нь ачаална. Цэвэрлэгээний алхам бүр
давтагдахуйц бөгөөд хүний сохор үнэлгээгээр шалгасан. Код:
<https://github.com/Batbayar22b1num5257/dataforge>.

## Sources

| Config | Source | Input | Documents in |
|---|---|---|---|
| `wikipedia` | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), config `20231101.mn` | `{{wikipedia.input_name}}` (sha256 `{{wikipedia.input_sha256_short}}`) | {{wikipedia.docs_in}} |
| `cc100` | [CC-100](https://data.statmt.org/cc-100/) `mn.txt.xz`, built from 2018 Common Crawl snapshots with CC-Net | `{{cc100.input_name}}` (sha256 `{{cc100.input_sha256_short}}`) | {{cc100.docs_in}} |

A CC-100 "document" is a blank-line-separated block of the source file.

## Processing

Each config was produced by one run of [DataForge](https://github.com/Batbayar22b1num5257/dataforge)
`{{dataforge_version}}` (commit `{{git_commit}}`), in this order:

1. **Normalisation.** HTML and MediaWiki table markup removed, mojibake
   repaired, Unicode NFC, invisible characters removed, legacy letters
   (ѳ→ө, ӱ→ү) and Latin/Cyrillic look-alike letters fixed.
2. **Language identification** (rule-based): only `mn` (Cyrillic Mongolian)
   is kept. It runs before boilerplate removal, because menus and category
   tags are written in the page's language.
3. **Boilerplate removal.** A first pass counts, for every distinct line,
   how many documents contain it. Lines in {{cfg.min_docs}} or more documents
   (menus, footers, Wikipedia category tags) are removed, except short
   headings (up to {{cfg.heading_max_words}} words) followed by prose. Repeated
   lines of {{cfg.keep_first_min_words}}+ words are reposted content: they stay
   in the first document that has them and are removed from later copies.
4. **PII masking.** E-mail addresses, Mongolian national ID numbers and
   phone numbers are replaced with `<EMAIL>`, `<REGNUM>`, `<PHONE>`.
5. **Length and quality filters.** At least {{cfg.min_chars}} characters and
   {{cfg.min_words}} words; a heuristic quality score (symbol ratio,
   repetition, menu-like runs of short lines, too little sentence-like
   prose, and more) of at least {{cfg.min_score}}.
6. **Exact deduplication** (case- and punctuation-insensitive).
7. **Near-duplicate removal** with MinHash LSH (word {{cfg.ngram}}-grams,
   estimated Jaccard ≥ {{cfg.nd_threshold}}, {{cfg.num_perm}} permutations); the
   first document of each cluster is kept.

| | `wikipedia` | `cc100` |
|---|---|---|
| Documents in | {{wikipedia.docs_in}} | {{cc100.docs_in}} |
| Documents kept | {{wikipedia.docs_kept}} ({{wikipedia.kept_pct}}) | {{cc100.docs_kept}} ({{cc100.kept_pct}}) |
| Words kept | {{wikipedia.words}} | {{cc100.words}} |
| Characters kept | {{wikipedia.chars}} | {{cc100.chars}} |
| Boilerplate lines removed | {{wikipedia.boilerplate_lines}} | {{cc100.boilerplate_lines}} |
| PII masked (e-mail / ID / phone) | {{wikipedia.pii}} | {{cc100.pii}} |
| Config sha256 | `{{wikipedia.config_sha256_short}}` | `{{cc100.config_sha256_short}}` |

Documents dropped, by reason:

{{reject_table}}

## Quality evaluation

Samples were drawn blind and stratified (kept documents, each rejection
reason, near-duplicate pairs) and labelled by people who did not see the
pipeline's decision. Precision is the share of kept documents labelled
"good" (fit for training), with Wilson 95% intervals; recall of good
documents is estimated from the rejected strata, weighted by stratum size.

{{eval_table}}

These are small samples: read the intervals, not the point estimates.

## Data fields

| Field | Type | Description |
|---|---|---|
| `id` | string | Source id: Wikipedia page id, or `mn:P<n>` (block number in `mn.txt.xz`) |
| `text` | string | Cleaned text; paragraphs separated by newlines |
| `url` | string | Wikipedia article URL (`wikipedia` only; required attribution) |
| `title` | string | Wikipedia article title (`wikipedia` only) |
| `quality` | float | Heuristic quality score, 0–1 |
| `lang_confidence` | float | Language-ID confidence for `mn`, 0–1 |

## Licensing

**`wikipedia`:** Wikipedia text is licensed under the
[Creative Commons Attribution-ShareAlike 3.0 License](https://creativecommons.org/licenses/by-sa/3.0/)
and the [GNU Free Documentation License](https://www.gnu.org/licenses/fdl-1.3.html)
(see <https://dumps.wikimedia.org/legal.html>). This cleaned version is
distributed under the same terms. Attribution: each row carries the `url`
of its source article, whose history lists the authors. Share-alike:
derived datasets must keep this licence.

**`cc100`:** CC-100 states no licence; its page says "No claims of
intellectual property are made on the work of preparation of the corpus."
The text was crawled from the web by Common Crawl, whose
[Terms of Use](https://commoncrawl.org/terms-of-use) say crawled content
"may be subject to separate terms of use or terms of service from the
owners", and require users to "respect the copyrights and other applicable
rights of third parties". The authors of this dataset claim no rights over
this text and grant none. Users are responsible for their own use; Common
Crawl "strongly recommends that you obtain the advice of legal counsel
before making any use, including commercial use".

The DataForge code is Apache-2.0; that licence does not apply to the data.

## Known limitations

- **Rule-based language ID** does not separate Buryat or Kalmyk from
  Khalkha, and short Russian passages inside Mongolian text are kept.
- **Quality filters are heuristics** tuned on Wikipedia and CC-100 samples;
  some short conversational texts are dropped, some list-like pages kept.
- **PII masking is pattern-based**: names and street addresses are not
  masked.
- **CC-100 is a 2018 web snapshot**: news, commerce and forums dominate;
  it reflects the biases of the Mongolian web of that time.
- **Human evaluation is small** and, so far, by few annotators; see the
  intervals above.
- **Mongolian script** (ᠮᠣᠩᠭᠣᠯ) and Latin-script ("galig") Mongolian are
  not included.

## Reproducing

```bash
pip install "git+https://github.com/Batbayar22b1num5257/dataforge@{{git_commit}}"
dataforge run mnwiki.parquet -o runs/wiki -c configs/wiki.toml
dataforge run mn.txt.xz -o runs/cc100 -c configs/cc100.toml -j 4
```

Input hashes and the full resolved config of each run are in its
`manifest.json`; the same input and config give byte-identical output.

## Takedown

If you find your content or personal information in this dataset and want
it removed, open an issue at
<https://github.com/Batbayar22b1num5257/dataforge/issues> with the document
`id`; it will be removed in the next release.

## Citation

Please cite the sources:

```bibtex
@ONLINE{wikidump,
    author = "Wikimedia Foundation",
    title  = "Wikimedia Downloads",
    url    = "https://dumps.wikimedia.org"
}

@inproceedings{conneau-etal-2020-unsupervised,
    title = "Unsupervised Cross-lingual Representation Learning at Scale",
    author = "Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman and
      Chaudhary, Vishrav and Wenzek, Guillaume and Guzm{\'a}n, Francisco and
      Grave, Edouard and Ott, Myle and Zettlemoyer, Luke and Stoyanov, Veselin",
    booktitle = "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics",
    year = "2020",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2020.acl-main.747/",
    doi = "10.18653/v1/2020.acl-main.747",
    pages = "8440--8451"
}

@inproceedings{wenzek-etal-2020-ccnet,
    title = "{CCN}et: Extracting High Quality Monolingual Datasets from Web Crawl Data",
    author = "Wenzek, Guillaume and Lachaux, Marie-Anne and Conneau, Alexis and
      Chaudhary, Vishrav and Guzm{\'a}n, Francisco and Joulin, Armand and Grave, Edouard",
    booktitle = "Proceedings of the Twelfth Language Resources and Evaluation Conference",
    year = "2020",
    publisher = "European Language Resources Association",
    url = "https://aclanthology.org/2020.lrec-1.494/",
    pages = "4003--4012"
}
```
