---
license: apache-2.0
task_categories:
- text-generation
- fill-mask
- text-classification
language:
- en
size_categories:
- 1K<n<10K
tags:
- gender-bias
- probing
- synthetic-data
- gender-neutral-language
- language-models
pretty_name: GCGender
---

# GCGender

`GCGender` is an English gender bias probing dataset for studying masculine, feminine, and gender-neutral language in language models. The dataset was introduced in [*Neuron-Level Interventions for Gendered and Gender-Neutral Generation in Language Models*](https://arxiv.org/abs/2605.30717).

`GCGender` extends an existing binary gendered sentence dataset by adding **gender-neutral** versions of the original sentences. The resulting dataset supports ternary analysis across `male`, `female`, and `neutral` labels.

## Dataset Details

- Total examples: 4,176
- Labels: `male`, `female`, `neutral`
- Examples per label: 1,392
- Splits:
  - Train: 3,341
  - Validation: 418
  - Test: 417
- Language: English


## Columns

| Column | Description |
|---|---|
| `Sentences` | The sentence text. |
| `Gender` | The sentence label: `male`, `female`, or `neutral`. |


For detailed information regarding the dataset or factuality evaluation framework, please refer to our [Github repo](https://github.com/zhiwenyou103/Gender-Neuron-Intervention) and paper: [Neuron-Level Interventions for Gendered and Gender-Neutral Generation in Language Models](https://arxiv.org/abs/2605.30717).

# Citation

If you intend to use the data from `InclusiveGender` or `GCGender`, please kindly cite our work with the following BibTex entry:
```
@misc{you2026neuronlevelinterventionsgenderedgenderneutral,
      title={Neuron-Level Interventions for Gendered and Gender-Neutral Generation in Language Models}, 
      author={Zhiwen You and Nafiseh Nikeghbal and Jana Diesner},
      year={2026},
      eprint={2605.30717},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.30717}, 
}
```
## Contact Information
> If you have any questions, please email `zhiweny2@illinois.edu`.