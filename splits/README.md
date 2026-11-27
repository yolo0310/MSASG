# CAVE scene splits

The manuscript partitions the 32 CAVE scenes into four mutually exclusive subsets.

| Split | Folder under `dataset/CAVE/` | Count |
|---|---|---:|
| Training | `train/` | 20 |
| Validation | `valida/` | 5 |
| Testing | `test/` | 5 |
| Auxiliary | `auxdata/` | 2 |

A scene manifest lists the actual filenames assigned to a subset, one filename per line. For evaluation, `--test_manifest` selects the five listed files relative to `--test_data_path`, and `--expected_test_count 5` checks their count. When no manifest is provided, the evaluator uses all `.mat` files in the test folder.

The lists below define a deterministic split with the manuscript's subset sizes. The sequence follows the displayed file order of the [official Columbia CAVE image index](https://www.cs.columbia.edu/CAVE/databases/multispectral/images/), excluding thumbnail files and the dataset teaser. This is a repository-defined partition. The paper's original run records have yet to be matched to these scene identities.

| Order in the index | Subset | Manifest |
|---|---|---|
| 1–20 | Training | [cave_train.txt](cave_train.txt) |
| 21–25 | Testing | [cave_test.txt](cave_test.txt) |
| 26–30 | Validation | [cave_val.txt](cave_val.txt) |
| 31–32 | Auxiliary | [cave_aux.txt](cave_aux.txt) |

Use the official preview image's basename for the corresponding converted `.mat` cube. The official downloads contain spectral PNG bands. Some archives use different names from the preview images, so confirm scene identity before naming the converted files. Existing numeric MAT names require a verified mapping to the official scenes. For training and validation, prepare the folders using the lists. The evaluator can read the test list directly with `--test_manifest splits/cave_test.txt`.
