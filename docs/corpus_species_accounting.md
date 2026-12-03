# Corpus taxa versus released gene-table namespaces

## Why the paper says 45 taxa but the release contains 47 gene tables

These are two different counting units:

- **47 released gene-table namespaces:** the `v1.0` release contains 47 files under the `genes/` namespace in [`docs/SHA256SUMS.txt`](SHA256SUMS.txt). Each file is retained as a checkpoint-compatible species/annotation namespace for inference and reproducibility.
- **45 plant taxa in the paper:** the manuscript counts biological taxa after merging two duplicate or alternate naming namespaces that refer to the same taxonomic unit:

  | Released namespace | Paper taxon | Accounting rule |
  |---|---|---|
  | `Manihot_esculenta.npz` + `Manihot_esculenta_Crantz.npz` | *Manihot esculenta* | Counted as one taxon |
  | `Brassica_rapa.npz` + `Chinesecabbage.npz` | *Brassica rapa* (Chinese cabbage, *B. rapa* subsp. *pekinensis*) | Counted as one taxon |

Thus, **47 namespaces − 2 duplicate merges = 45 manuscript taxa**. The two namespace pairs are not silently deleted: all four released files remain available because the original namespace may be needed to map an input dataset or reproduce a preprocessing path. The merge affects only the taxonomic count reported in the paper.

## The separate number 41

The paper also distinguishes the 45 taxa represented in the corpus from the taxa that contributed cells after quality-control and exclusion masks. Four Brassicaceae taxa—`Camelina_sativa`, `Eutrema_salsugineum`, `Schrenkiella_parvula`, and `Sisymbrium_irio`—had all of their corpus cells removed by the evaluation/leakage exclusion mask, so the released pretraining run used cells from **41 taxa**. Their gene tables remain part of the 47-namespace release because their gene vocabularies are still valid inference assets; a released table does not imply that the checkpoint was trained on cells from that taxon.

The three numbers therefore mean:

| Number | Meaning |
|---:|---|
| 47 | Released gene-table namespaces/assets |
| 45 | Unique paper taxa after the two namespace merges |
| 41 | Paper taxa with nonzero cells entering the pretraining run after exclusions |

The 47 count can be independently reproduced by counting the `genes/*.npz` entries in `docs/SHA256SUMS.txt`.

## Strict review: points a reviewer could challenge

1. **Counting-unit ambiguity →** A reviewer could treat every asset filename as a distinct biological species. **Response:** this document labels 47 as namespaces/assets and gives both explicit merge rules; the paper's 45 is the post-merge taxon count.
2. **Concern that two files were discarded →** Removing alternate namespaces could make a dataset unreproducible. **Response:** all 47 gene tables remain published and checksummed; only the summary count is merged.
3. **Confusion between 41, 45 and 47 →** A reviewer could interpret 45 as the number of taxa with training cells. **Response:** 41 is explicitly restricted to taxa with nonzero post-mask training cells; 45 is the pretraining-corpus taxon count after namespace merging; 47 is the asset namespace count.
4. **Unverifiable asset count →** The explanation would be weak if it relied only on prose. **Response:** the manifest provides one checksum line for each of the 47 `genes/*.npz` files, and the merge names are visible in that manifest.
