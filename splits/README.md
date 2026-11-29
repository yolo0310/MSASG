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

## Harvard and NTIRE 2022 scene splits

The lists use the same train, test, validation, auxiliary order as CAVE.
They define repository partitions with the manuscript's subset sizes. The
original experiment logs have yet to be matched to these scene identities.

| Dataset and ordering | Training | Testing | Validation | Auxiliary |
|---|---|---|---|---|
| [Harvard daylight gallery](https://vision.seas.harvard.edu/hyperspec/explore.html), source scene order | [1–30](harvard_train.txt) | [31–38](harvard_test.txt) | [39–46](harvard_val.txt) | [47–50](harvard_aux.txt) |
| ARAD_1K, ascending numeric scene ID | [0001–0700](ntire_train.txt) | [0701–0800](ntire_test.txt) | [0801–0900](ntire_val.txt) | [0901–1000](ntire_aux.txt) |

For Harvard, use the 50 daylight scenes and keep their original MAT basenames.
For ARAD_1K, each entry names a spectral MAT file and its stem identifies the
corresponding RGB image. Keep matching RGB and spectral files in the same
subset and use the auxiliary lists only to prepare the auxiliary HSI folder.

The ARAD_1K list covers all 1,000 scene IDs. The official challenge uses a
900/50/50 split and withholds the challenge-test reference HSIs. Check that
each listed MAT file exists in the local data before running this partition.
The full 1,000-scene partition requires access to all 1,000 reference cubes.
See the [official challenge paper](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Arad_NTIRE_2022_Spectral_Recovery_Challenge_and_Data_Set_CVPRW_2022_paper.pdf).
