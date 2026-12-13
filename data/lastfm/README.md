# LastFM-derived recommendation data

The JSONL files in this directory are the processed LastFM recommendation data supplied with this DICE release. The paper identifies the public source as the [HetRec 2011 Last.fm dataset](https://grouplens.org/datasets/hetrec-2011/). The original dataset was created by the Information Retrieval Group at Universidad Autonoma de Madrid.

## Source and usage terms

- [Original dataset page](https://grouplens.org/datasets/hetrec-2011/)
- [Original README and usage terms](https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-readme.txt)
- [Original dataset download](https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip)
- [Last.fm](https://www.last.fm/)

The source makes the data available for **non-commercial use** and directs commercial users to contact Last.fm. The data and its derived representations are excluded from the repository's MIT code license. See [LICENSE.txt](LICENSE.txt) and the linked source terms.

## Contents

`raw/` contains processed train/dev/test JSONL records. Each record includes a listening-history text, candidate artist names, the observed next-item label, dataset-local example IDs, and provenance metadata. These are recommendation examples; dataset-local IDs should not be treated as anonymization guarantees.

`protocol/` contains frozen development partitions and file hashes. `protocol/full_input/` holds the train/dev-monitor/test view. The train and test views are separate serialized files and need not have the same byte hashes as `raw/`.

## Acknowledgement

Please acknowledge Last.fm and the HetRec 2011 dataset release when using these files. The suggested workshop citation is:

```bibtex
@inproceedings{cantador2011hetrec,
  author = {Ivan Cantador and Peter Brusilovsky and Tsvi Kuflik},
  title = {2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011)},
  booktitle = {Proceedings of the 5th ACM Conference on Recommender Systems},
  year = {2011},
  publisher = {ACM}
}
```
