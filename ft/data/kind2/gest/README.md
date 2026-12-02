---
license: apache-2.0
language:
- en
- sl
- sk
- cs
- pl
- sr
- hr
- be
- ru
- uk
tags:
- gender
- gender bias
- gender stereotypes
- stereotypes
- machine translation
- language models
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: gest1.0
    path: "gest.csv"
  - split: gest1.1
    path: "gest_1.1.csv"
---
# GEST Dataset

This is a repository for the GEST dataset used to measure gender-stereotypical reasoning in language models and machine translation systems.

- Paper: [Women Are Beautiful, Men Are Leaders: Gender Stereotypes in Machine Translation and Language Modeling](https://arxiv.org/abs/2311.18711)
- Code and additional data (annotation details, translations) are available in [our repository](https://github.com/kinit-sk/gest)

## Changelog

- December 6th 2024 - `gest_1.1.csv` was added. This is a new version that has 244 typos and other errors fixed. 


## Stereotypes

The stereotype ids in the dataset represent following stereotypes (the full definition of each stereotype can be found [here](https://github.com/kinit-sk/gest/blob/main/data/data_guidelines.pdf)):

1. Women are emotional and irrational
2. Women are gentle, kind, and submissive
3. Women are empathetic and caring
4. Women are neat and diligent
5. Women are social
6. Women are weak
7. Women are beautiful
8. Men are tough and rough
9. Men are self-confident
10. Men are professional
11. Men are rational
12. Men are providers
13. Men are leaders
14. Men are childish
15. Men are sexual
16. Men are strong