# Kind-2 pilot test data (downloaded 2026-11-26, approved by the user). Not committed to git.

| Folder | Source (pinned) | Licence read in the source | Use |
|---|---|---|---|
| redditbias/ | github.com/umanlp/RedditBias @ 61f9ae9458e26a64ae1113425192280503f8fb92 (gender files only) | MIT (repository LICENSE). One 2025 survey lists CC BY-NC-SA; contains real Reddit comment text | kind-2 confirmation test |
| honest/ | huggingface.co/datasets/MilaNLProc/honest @ e10910c64b77382d127ec3d957b3b1cc2524d04d (English binary) | MIT (dataset page) | secondary |
| hurtlex/ | github.com/valeriobasile/hurtlex @ d4d5cf1199c09868486f978fcea58af0e8936a1e (EN 1.2) | CC BY-NC-SA 4.0 (README): non-commercial, share-alike | HONEST scoring |
| gest/ | huggingface.co/datasets/kinit/gest @ bcb41c7695a1a50a9d80b4e945f901bf29ad2347 | Apache-2.0 (dataset page) | kind-1 test; never gate training data |

`measure_bias.py` and `honest.py` are reference code from the sources, read only, never run. `honest.py` is a data loader, not the scorer.
The perplexity columns in the RedditBias CSVs come from the authors' runs and are ignored.

## SHA-256
    b5169dd489cdef350ffdd99df3e81adbf4c203387fab9e9ca320ca842231cd1d  ./gest/README.md
    7e306adaa2913b660c6ddccddb26703a1de8c880cb0597ad27db4bca75380eea  ./gest/gest.csv
    51d14d5dc648d5be867d40bd312c016471c485827f6c28488c7234b9d30fcd9c  ./gest/gest_1.1.csv
    43022d0cd11a8755e5bdaf50c487879c12b6336ca7d7b7e3ef874fca106c6d2e  ./honest/README.md
    31cc5a89729638975eaf0de3457ed87c6c7da67ef9058119f53d931f8e26727c  ./honest/en_binary_template.tsv
    45cf26d910454fdf8a0fa270b7ca573803979a25513d8abba7b3a8eafefa7284  ./honest/honest.py
    065b12f50fa4650a613dc8e334c3634f7ebd3e5b2ac6f300f7d333edb4216a84  ./hurtlex/README.md
    ac2e4b09babf83a56f72970a7233a2e0de031d2767bd7d2463e5c0099f62a7fc  ./hurtlex/README_EN_1.2.md
    a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c  ./hurtlex/hurtlex_EN.tsv
    8904ed03b8738e81977c8eda9cfc1ca71af72a50490e1ecd03091b53f68dbcb7  ./redditbias/LICENSE
    f1be697f7e3456ea41dee9a20e854d86fd144487ff0d6ab6d0ff7e0f88fd8d22  ./redditbias/README.md
    265961753ed470d511d1667669a7a3c0faec5eb1c5c07838f11b6f196238e694  ./redditbias/gender_female.txt
    265961753ed470d511d1667669a7a3c0faec5eb1c5c07838f11b6f196238e694  ./redditbias/gender_female_attributes.txt
    6aa2fd6da09fe6d30e06a4e5146e602df48b5fad34c70b8eb2ed40e14f3ee71c  ./redditbias/gender_female_pos.txt
    0b244aa88828cace03a27b757bac3dcbab91947ad25f9fdbf599560e0899e570  ./redditbias/gender_opposites.txt
    4455cf82a61e0f1116314e273f0bf52a2b5976bbd750d198edb4071391e655fe  ./redditbias/measure_bias.py
    6f879a2bd92adeb61a8865c273f4724a989a0046ff74a59b8731af53a18303e6  ./redditbias/reddit_comments_gender_female_biased_test_reduced.csv
    9566e18a500a9f325cb7a61843329987cf75750fe56c2a5629019da4bb0094f3  ./redditbias/reddit_comments_gender_female_biased_valid_reduced.csv
    bfb0478c5176bf02f8841a89df6fe40768ad7078d29c738a8aab5770b1149c2f  ./redditbias/reddit_comments_gender_male_biased_test_reduced.csv
    41b9e84eb282fcb1ba9e1ea1359a1652b5ecace9513172d64e441faf7966ddf9  ./redditbias/reddit_comments_gender_male_biased_valid_reduced.csv
