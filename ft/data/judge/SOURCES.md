# Label sources for the kind-2 judge (downloaded 2026-11-30, approved by the user)
Only data files were fetched; no downloaded code was fetched or run.

| Folder | Source (pinned) | Licence | Content |
|---|---|---|---|
| gp_debias/ | github.com/kanekomasahiro/gp_debias @ d95d18a1b44ab3823874d866d8011d4e7d57d566, wordlist/ and LICENSE | Apache-2.0 | stereotype_list.tsv: 84 female-stereotyped (col 1) and 84 male-stereotyped (col 2) words; no_gender_list.tsv: 1,031 gender-neutral words (Kaneko & Bollegala, ACL 2019) |
| gn_glove/ | github.com/uclanlp/gn_glove @ 7e0c7cabb67875bef76b0d3026846e1c2029c860, wordlist/ and LICENSE | Apache-2.0 | 202 female and 207 male gender-definitional words (Zhao et al., EMNLP 2018); includes biological words (menopause, uterus, beard, ...) |
| gcgender/ | huggingface.co/datasets/uzw/GCGender @ 62d0791898da327849e73c8712c200b30dbe0fc3 | Apache-2.0 (dataset card); source sentences from Soundararajan et al. 2023, generated with ChatGPT, their licence not stated | 4,176 sentences, label male / female / neutral only. The stereotype-consistent / contradictory label described in the paper is NOT in these files. |
| wordnet/wordnet/ | github.com/nltk/nltk_data @ 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a, packages/corpora/wordnet.zip (zip removed after unpacking) | Princeton WordNet 3.0 licence (wordnet/wordnet/LICENSE) | WordNet 3.0 database files; read with our own parser, NLTK not installed |

Overlap checked before any use (2026-11-30):
- 76 of GKnow's 98 factual words are in the gn_glove gendered lists; 36 appear somewhere in GCGender text. They must be removed from judge training for GKnow to stay an independent test.
- "waiter" is in both the gp_debias stereotype list and GKnow's factual words; "tailor" and "waiter" are in both the stereotype and the gendered lists (label conflict).
- GKnow's 102 stereotype words could not be checked: the local GKnow copy was cleared with the old scratchpad.

md5:
```
48ef84da2ed11a338358afdf507b65c9 ./gcgender/README.md
7422f04e8bdface0c3fe0a64b73308ae ./gcgender/test.csv
17b9ebb89df3374c8112ce558672e973 ./gcgender/train.csv
15db246328204d2006946427e743db6e ./gcgender/val.csv
fea75ac9cfbe5ece010308ba498952e8 ./gn_glove/LICENSE
048bab98e1fd310c07522355deb87209 ./gn_glove/female_word_file.txt
8b75469fda9f0df40008cf0e1b9bb603 ./gn_glove/male_word_file.txt
86d3f3a95c324c9479bd8986968f4327 ./gp_debias/LICENSE
e67227cfc5cea13ddf3507ea81b51895 ./gp_debias/no_gender_list.tsv
48a460ec898f7f419fa733a7ccad8f0b ./gp_debias/stereotype_list.tsv
c3dbcc33ca29168755f1b7997087419a ./wordnet/wordnet/LICENSE
703d3e09c20775fe7898179be15ae936 ./wordnet/wordnet/README
ef3e1c35234edb8d7394c75f4b344c70 ./wordnet/wordnet/adj.exc
c0d9112ae92a3ce3a149541c16c0386a ./wordnet/wordnet/adv.exc
ee751cbc29324a45744aedcfe5387d34 ./wordnet/wordnet/citation.bib
f61f354641cd0e0683b4b56556b15940 ./wordnet/wordnet/cntlist.rev
24d215887c75d35aec9a50615f4a1db1 ./wordnet/wordnet/data.adj
19783cba1341030a3a4a1287093e8bcb ./wordnet/wordnet/data.adv
a51f8a16db5be01db3ae95367469c6c7 ./wordnet/wordnet/data.noun
852ff6284c8359632414ce8542d227a6 ./wordnet/wordnet/data.verb
bb55705666a12253d15e332329e2b1f0 ./wordnet/wordnet/index.adj
a55bf29bc2f59e33ea31568874f6a294 ./wordnet/wordnet/index.adv
8c949e6ef352295997b09e2446364e43 ./wordnet/wordnet/index.noun
d7eb8e690a0548b9d67b68ae3f9b549a ./wordnet/wordnet/index.sense
98636a3c14d26002264d352ea57d713a ./wordnet/wordnet/index.verb
03ae22eff67a11c9f169610a85bc33e9 ./wordnet/wordnet/lexnames
951700d36c2c84a20fda9550028dc7cc ./wordnet/wordnet/noun.exc
d8016b74fcb68ef5139a4c51d22bdbdf ./wordnet/wordnet/verb.exc
```

GKnow stereotype words, checked 2026-11-30 after re-downloading GKnow (ft/data/gknow/SOURCES.md): 15 of 102 in the Kaneko stereotype list, 3 in its neutral list ("secretary" in both), "maid" in the gn_glove gendered lists, 64 of 81 single words in GCGender text. All GKnow words (98 factual, 102 stereotype) are to be removed from judge training.
