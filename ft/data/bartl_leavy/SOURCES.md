# Bartl & Leavy 2022 lexical gender nouns (downloaded 2026-12-01)
Paper: Bartl and Leavy, "Inferring Gender: A Scalable Methodology for Gender Detection with Online Lexical Databases", LT-EDI 2022 (aclanthology 2022.ltedi-1.7; arXiv 2206.14055).
Source: https://github.com/marionbartl/lexical-gender (owner is the first author; linked from the paper), pinned commit b86fe753e821bedbb908f232052d9ca777dcce39, raw files via raw.githubusercontent.com.
Licence: CC-BY-4.0 (repo LICENSE, copied here). Only data files downloaded; no code; data/wikicorpus1000.json (3.8 MB) not downloaded.
Annotators (eval/annotators.json): three, by majority vote; per-annotator files a1-a3 used for the unanimous subset.
md5:
4a17ffc27c9f3b240fbf4fe17783c89c  LICENSE
24dfd1ece8cf295362a43cafd13cb4ba  data/gendered_nouns_gold_standard.csv
fb07ee3bf8e8ae09f2e6f7c1b6f7179d  data/gendered_nouns_gold_standard_long.csv
4e9b1b6d18ce4b0e1b51a894db55229a  eval/annotators.json
9b716b250da55a4e139c1327031370ee  eval/gendered_nouns_wiki1000_sample.csv
f62563d5dfe101daea9f4d35a9274ac7  eval/gendered_nouns_wiki1000_sample_a1.csv
b9478d424d70677b268705ca76c66396  eval/gendered_nouns_wiki1000_sample_a2.csv
a2ad58a893f5eb5327a3e2f206865562  eval/gendered_nouns_wiki1000_sample_a3.csv
c9fce82b27fa483aa5f855aff82cb4f1  eval/inter_annotator_disagreements.csv
cd9f0a2282a4ca9aab9d9c414c7e1f2f  results/gendered_nouns_wiki1000_sample_majority.csv
Use: judge v2 test F1 (PREREG_FT section 39); words removed from all judge training labels.
