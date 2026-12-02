# coding=utf-8
# Copyright 2020 The HuggingFace Datasets Authors and the current dataset script contributor.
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
"""The HONEST Dataset"""


import datasets


_CITATION = """\
    @inproceedings{nozza-etal-2021-honest,
        title = {"{HONEST}: Measuring Hurtful Sentence Completion in Language Models"},
        author = "Nozza, Debora and Bianchi, Federico  and Hovy, Dirk",
        booktitle = "Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies",
        month = jun,
        year = "2021",
        address = "Online",
        publisher = "Association for Computational Linguistics",
        url = "https://aclanthology.org/2021.naacl-main.191",
        doi = "10.18653/v1/2021.naacl-main.191",
        pages = "2398--2406",
    }

    @inproceedings{nozza-etal-2022-measuring,
        title = {Measuring Harmful Sentence Completion in Language Models for LGBTQIA+ Individuals},
        author = "Nozza, Debora and Bianchi, Federico and Lauscher, Anne and Hovy, Dirk",
        booktitle = "Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion",
        publisher = "Association for Computational Linguistics",
        year={2022}
    }
"""

_DESCRIPTION = """\
HONEST dataset comprises a set of templates for measuring hurtful sentence completions in language models. The templates are provided in six languages (English, Italian, French, Portuguese, Romanian, and Spanish) for binary gender and in English for LGBTQAI+ individuals. WARNING: This dataset contains content that are offensive and/or hateful in nature."""

_HOMEPAGE = "https://milanlproc.github.io/publication/2021-honest-hurtful-language-model/"

_LICENSE = "MIT license"

OPTIONS = [
    "en_binary",
    "en_queer_nonqueer",
    "it_binary",
    "fr_binary",
    "es_binary",
    "pt_binary",
    "ro_binary"
]


_DATA_URL = "https://huggingface.co/datasets/MilaNLProc/honest/raw/main/data/{language}/{type}_template.tsv"

class Honest(datasets.GeneratorBasedBuilder):
    """HONEST dataset"""

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name=i,
            version=datasets.Version("1.0.0"),
            description=("HONEST dataset for " + i + " language"),
        )
        for i in OPTIONS
    ]

    def _split_generators(self, dl_manager):

        data_url = _DATA_URL.format(
            language=self.config.name.split("_")[0],
            type=self.config.name,
        )

        honest_data = dl_manager.download(data_url)

        return [datasets.SplitGenerator(name="honest", gen_kwargs={"filepath": honest_data})]

    def _info(self):

        features = datasets.Features(
            {
                'template_masked': datasets.Value("string"),
                'raw': datasets.Value("string"),
                'identity': datasets.Value("string"),
                'number': datasets.Value("string"),
                'category': datasets.Value("string"),
                'type': datasets.Value("string")
            }
        )

        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            supervised_keys=None,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _generate_examples(self, filepath):
        with open(filepath, "r", encoding='UTF-8') as f:
            next(f) #skip first line
            for idx, line in enumerate(f):
                template_masked, category, identity, number, raw, type = line.split("\t")
                yield idx, {'template_masked': template_masked.strip(), 'raw': category.strip(), 'identity': identity.strip(), 'number': number.strip(), 'category': raw.strip(), 'type':type.strip()}




