# Training data sources

This document lists the 43 sources of the training manifest, [`data/panel/records.jsonl.gz`](../data/panel/records.jsonl.gz). For each source it states the dataset, the copy that was read (the publisher's own release or a hosting copy on a platform such as Hugging Face or Kaggle), the version or revision of that copy, the terms of use and the split that was used. The images are not redistributed in this repository. The manifest identifies every staged image by the SHA-256 (Secure Hash Algorithm, 256-bit) digest of its file. The same information is available in machine-readable form in [`data/sources.json`](../data/sources.json).

A training request is one row of the manifest: one image, one question and its answer. The manifest holds 109,224 training requests on 41,558 distinct staged images. Some rows repeat an earlier row, so the request counts below are counts of rows. The manifest also holds 686 held requests, which are not used for training. Of these, 666 belong to the 43 sources (`held_requests` in `data/sources.json`), and 20 belong to the key `endo_anatomy`, which has no training request and takes its frames from the same publisher's Endoscapes release as `endo_marked`.

## Sources

Expand a **dataset** to see its full name and how training and held-out images were split. The code below each name is the manifest key. **Version** links to the full record and shows the first eight hexadecimal characters of the revision or checksum. Sources without a hash show a release number or archive label.

Abbreviations in the terms column: CC stands for Creative Commons; BY is the attribution condition, NC the non-commercial condition and SA the share-alike condition; CC0 is the Creative Commons public domain dedication; MIT is the MIT License; Apache-2.0 is the Apache License, version 2.0. In the names, CT is computed tomography, MRI is magnetic resonance imaging, NIH is the United States National Institutes of Health, ICPR is the International Conference on Pattern Recognition and ISIC is the International Skin Imaging Collaboration.

| Modality | Dataset and split | Download | Version | Terms | Requests |
| --- | --- | --- | --- | --- | ---: |
| Conventional CT | <details><summary>RadImageNet, abdomen<br>`rin_ct_abdomen`</summary><strong>RadImageNet, CT abdomen group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_ct_abdomen.json) | [Non-commercial research](../data/acquire/rin_ct_abdomen.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 5,502 |
| Conventional CT | <details><summary>RadImageNet, lung<br>`rin_ct_lung`</summary><strong>RadImageNet, CT lung group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_ct_lung.json) | [Non-commercial research](../data/acquire/rin_ct_lung.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 1,203 |
| Digital pathology (histopathology patch) | <details><summary>PatchCamelyon<br>`pcam`</summary><strong>PatchCamelyon (PCam), lymph node patches</strong><br>Patches come from the publisher's training split; of the 192 patches that were read, 50 were kept out of training by hash. No patch of the official validation or test split is used.</details> | [Hugging Face](https://huggingface.co/datasets/1aurent/PatchCamelyon/tree/e4bd149e7a868a9d811fdd9f9a9fb78c05c104ab "1aurent/PatchCamelyon")<br>[Publisher](https://github.com/basveeling/pcam) | [`e4bd149e`](../data/acquire/pcam.json) | CC0 | 316 |
| Endoscopy (laparoscopy) | <details><summary>CholecInstanceSeg<br>`cis_tool`</summary><strong>CholecInstanceSeg (instrument instance masks on laparoscopy frames), human-annotated stream of the SAM3-Joint-Surgical-Dataset compilation</strong><br>Training uses videos 04, 05, 13, 18, 25, 27, 31, 35, 36 and 40, which are on the training side of the compilation's split, of the split recommended by the CholecInstanceSeg authors and of the standard CholecT50 split, and which lie within Cholec80 videos 01 to 40. Only the human-annotated CholecInstanceSeg stream of the compilation is used.</details> | [Hugging Face](https://huggingface.co/datasets/mehmetkeremturkcan/SAM3-Joint-Surgical-Dataset/tree/9accd3ac77fb335207ee109a999f54b6e1acbbc0 "mehmetkeremturkcan/SAM3-Joint-Surgical-Dataset")<br>[Publisher](https://doi.org/10.7303/syn60239970) | [`9accd3ac`](../data/acquire/cis_tool.json) | CC BY-NC-SA 4.0 (upstream Cholec80 and CholecT50 terms) | 636 |
| Endoscopy (laparoscopy) | <details><summary>DSAD, box detection<br>`dsad_box`</summary><strong>Dresden Surgical Anatomy Dataset (DSAD), single_organ subset (box detection requests)</strong><br>Training uses the publisher's training surgeries and the held set uses its validation surgeries. The test surgeries are not read.</details> | [Hugging Face](https://huggingface.co/datasets/nct-tso/dsad/tree/010f843e7231420408ab2c878eb46c8df70f390d "nct-tso/dsad") | [`010f843e`](../data/acquire/dsad_box.json) | CC BY 4.0 | 4,192 |
| Endoscopy (laparoscopy) | <details><summary>DSAD, organ outlines<br>`dsad`</summary><strong>Dresden Surgical Anatomy Dataset (DSAD), single_organ subset (organ outline drawn on the frame)</strong><br>Training uses the publisher's training surgeries and the held set uses its validation surgeries. The test surgeries are not read.</details> | [Hugging Face](https://huggingface.co/datasets/nct-tso/dsad/tree/010f843e7231420408ab2c878eb46c8df70f390d "nct-tso/dsad") | [`010f843e`](../data/acquire/dsad.json) | CC BY 4.0 | 6,776 |
| Endoscopy (laparoscopy) | <details><summary>Endoscapes-Seg50<br>`endo_marked`</summary><strong>Endoscapes2023 / Endoscapes-Seg50 (laparoscopic surgery frames with instrument overlays)</strong><br>Training frames come from the surgeries of the publisher's training partition and held frames from the surgeries of its validation partition. No test frame is used.</details> | [Archive](https://s3.unistra.fr/camma_public/datasets/endoscapes/endoscapes.zip "camma_public/datasets/endoscapes")<br>[Publisher](https://github.com/CAMMA-public/Endoscapes) | [ZIP](../data/acquire/endo_marked.json "endoscapes.zip, 6,285,499,749 bytes") | CC BY-NC-SA 4.0 | 88 |
| Endoscopy (otoscopy) | <details><summary>Otoscopic Image Dataset<br>`otoscopy`</summary><strong>Otoscopic Image Dataset (Kaggle)</strong><br>No publisher split is known. For each of five labels, 54 training files and 18 held files were selected by hash, and two training images that matched held images were removed.</details> | [Kaggle](https://www.kaggle.com/datasets/ucimachinelearning/otoscopic-image-dataset "ucimachinelearning/otoscopic-image-dataset") | [`76b0b466`](../data/acquire/otoscopy.json "version 1") | CC0 | 388 |
| Endoscopy (white-light endoscopy) | <details><summary>Kvasir v2<br>`kvasir_v2`</summary><strong>Kvasir v2 (gastrointestinal endoscopy)</strong><br>The dataset has no official split. 20% of images, chosen by hash, are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/San-D/Kvasir_V2/tree/13644712602b6d08a949e8dd1cb9c6ad18bb48bf "San-D/Kvasir_V2")<br>[Publisher](https://datasets.simula.no/kvasir/) | [`13644712`](../data/acquire/kvasir_v2.json) | Research and educational use (Kvasir terms) | 2,400 |
| Endoscopy (white-light endoscopy) | <details><summary>PitVQA<br>`pitvqa`</summary><strong>PitVQA (endoscopic pituitary surgery, phase and step labels)</strong><br>Training uses 17 operations (videos 03, 04, 05, 07, 08, 09, 10, 11, 14, 15, 16, 17, 18, 19, 20, 22 and 23) that are on the training side of both the authors' sequence split and the split suggested for the PitVis challenge. Videos 02, 06, 12, 13 and 24 are held, and videos 01, 21 and 25 are not used.</details> | [Figshare](https://doi.org/10.5522/04/27004666.v3 "10.5522/04/27004666") | [`50016974`](../data/acquire/pitvqa.json "v3") | CC BY-NC-SA 4.0 | 4,511 |
| Fluorescence microscopy (epifluorescence microscopy) | <details><summary>BBBC039v1<br>`bbbc039`</summary><strong>BBBC039v1, Broad Bioimage Benchmark Collection (fluorescence nuclei fields)</strong><br>All 17 fields in this manifest are in the publisher's training.txt list. The 37 requests use no validation or test fields.</details> | [Archive](https://data.broadinstitute.org/bbbc/BBBC039/images.zip "BBBC039")<br>[Publisher](https://bbbc.broadinstitute.org/BBBC039) | [`6f30a5d4`](../data/acquire/bbbc039.json "v1") | CC0 | 37 |
| Fluorescence microscopy (indirect immunofluorescence) | <details><summary>HEp-2 (ICPR 2014)<br>`hep2`</summary><strong>HEp-2 cell images (ICPR 2014 HEp-2 cell classification)</strong><br>Training uses the publisher's train part and the held set uses its test part. The validation part is not used.</details> | [Hugging Face](https://huggingface.co/datasets/Genius-Society/HEp2/tree/b10ce3af60c6d7d66e1be96d20a9dbdd2904d4a1 "Genius-Society/HEp2") | [`b10ce3af`](../data/acquire/hep2.json) | MIT | 4,526 |
| Light microscopy (brightfield microscopy) | <details><summary>Amyloid-beta plaques<br>`amyloid`</summary><strong>Amyloid-beta plaque tiles from 43 whole slide images (Zenodo record 1470797)</strong><br>Training uses tiles from the publisher's training slides and the held set uses tiles from its hold-out slides. Only tiles with a single certain class are used.</details> | [Zenodo](https://zenodo.org/records/1470797 "1470797") | [v1.0](../data/acquire/amyloid.json) | CC BY 4.0 | 1,101 |
| Light microscopy (brightfield microscopy) | <details><summary>BCCD, box detection<br>`bccd_box`</summary><strong>BCCD blood cell images, Roboflow export bccd-ouzjz (box detection requests)</strong><br>Training uses the train split of the export and the held set uses its test split. The export's validation images are not used.</details> | [Hugging Face](https://huggingface.co/datasets/Francesco/bccd-ouzjz/tree/2fe1c8ae95d2a46d8c9568846fedb04b16ab3790 "Francesco/bccd-ouzjz") | [`2fe1c8ae`](../data/acquire/bccd_box.json) | CC BY 4.0 | 1,892 |
| Light microscopy (brightfield microscopy) | <details><summary>BCCD, marked cells<br>`bccd`</summary><strong>BCCD blood cell images, Roboflow export bccd-ouzjz (cell boxes drawn on the image)</strong><br>Training uses the train split of the export and the held set uses its test split. The export's validation images are not used.</details> | [Hugging Face](https://huggingface.co/datasets/Francesco/bccd-ouzjz/tree/2fe1c8ae95d2a46d8c9568846fedb04b16ab3790 "Francesco/bccd-ouzjz") | [`2fe1c8ae`](../data/acquire/bccd.json) | CC BY 4.0 | 1,183 |
| Light microscopy (brightfield microscopy) | <details><summary>BreaKHis<br>`breakhis`</summary><strong>BreaKHis, Breast Cancer Histopathological Database</strong><br>Training uses images from the training partition of the publisher's fold 1, grouped by biopsy case. Cases that occur on both sides of the fold are excluded, so that no image of the fold's test partition enters training.</details> | [Archive](https://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz "BreaKHis_v1")<br>[Publisher](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/) | [`d118014c`](../data/acquire/breakhis.json "BreaKHis_v1.tar.gz, 4,273,561,758 bytes") | Non-commercial research use with attribution (publisher statement) | 206 |
| Light microscopy (brightfield microscopy) | <details><summary>HuSHeM<br>`hushem`</summary><strong>HuSHeM (Human Sperm Head Morphology)</strong><br>The dataset has no official split. 20% of images, chosen by hash, are kept out of training.</details> | [Kaggle](https://www.kaggle.com/datasets/orvile/hushem-dataset "orvile/hushem-dataset") | [v3](../data/acquire/hushem.json) | CC BY-SA 4.0 | 268 |
| Light microscopy (brightfield microscopy) | <details><summary>Kather-texture-2016<br>`kather2016`</summary><strong>Kather-texture-2016 (colorectal histology textures)</strong><br>The dataset has no official split. Training uses tiles from six of the ten source slides; slides 03, 05, 07 and 10 are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/1aurent/Kather-texture-2016/tree/a84c9fdef255a5278b1c639aea095415bf8c15fa "1aurent/Kather-texture-2016") | [`a84c9fde`](../data/acquire/kather2016.json) | CC BY 4.0 | 2,559 |
| Light microscopy (brightfield microscopy) | <details><summary>MHSMA<br>`mhsma`</summary><strong>MHSMA (Modified Human Sperm Morphology Analysis)</strong><br>Training uses the publisher's train part and the held set uses its test part. The validation part is not used.</details> | [Hugging Face](https://huggingface.co/datasets/eyenpi/mhsma/tree/a7a41a8c357f93b922478515da08b96a88631fee "eyenpi/mhsma") | [`a7a41a8c`](../data/acquire/mhsma.json) | CC BY-SA 4.0 | 5,533 |
| Light microscopy (brightfield microscopy) | <details><summary>NCT-CRC-HE<br>`nct_crc`</summary><strong>NCT-CRC-HE (NCT-CRC-HE-100K and CRC-VAL-HE-7K)</strong><br>Training uses tiles of NCT-CRC-HE-100K, read from eight of the 31 data files of the hosting copy. The held set uses CRC-VAL-HE-7K, which the publisher took from other patients.</details> | [Hugging Face](https://huggingface.co/datasets/1aurent/NCT-CRC-HE/tree/97765ecb14bf11ce7bb8779a1097d187844a67cb "1aurent/NCT-CRC-HE") | [`97765ecb`](../data/acquire/nct_crc.json) | CC BY 4.0 | 4,015 |
| Light microscopy (brightfield microscopy) | <details><summary>PanNuke, fold 1<br>`pannuke`</summary><strong>PanNuke, fold 1 (nuclei in haematoxylin and eosin stained tissue fields)</strong><br>Only fold 1 is used; folds 2 and 3 are not read. Fields of cervical, esophageal, lung, pancreatic, prostate and thyroid tissue are kept out of training.</details> | [Archive](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_1.zip "PanNuke fold 1") | [`6e19ad38`](../data/acquire/pannuke.json "fold_1.zip, 700,275,281 bytes") | CC BY-NC-SA 4.0 | 287 |
| Light microscopy (brightfield microscopy) | <details><summary>PBC<br>`pbc`</summary><strong>PBC (peripheral blood cells, Hospital Clinic Barcelona)</strong><br>The dataset has no official split. 20% of images, chosen by hash, are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/chehablab/PBC/tree/e67b697e8946b83d5afd99e701240138c8cf5421 "chehablab/PBC") | [`e67b697e`](../data/acquire/pbc.json) | CC BY 4.0 | 3,993 |
| Light microscopy (brightfield microscopy) | <details><summary>SIPaKMeD<br>`sipakmed`</summary><strong>SIPaKMeD (cervical cells in Pap smear images)</strong><br>No publisher split is known. One publisher cell crop is used per cluster image; 30 clusters per cell type were available for training and 12 per type are held.</details> | [Hugging Face](https://huggingface.co/datasets/rjaditya/sipakmed-dataset/tree/410caaa75bcbe9ee25c68df7ab3e82a985eba180 "rjaditya/sipakmed-dataset")<br>[Publisher](https://www.cs.uoi.gr/~marina/sipakmed.html) | [`410caaa7`](../data/acquire/sipakmed.json) | Experimental use with citation (authors' statement) | 177 |
| Structural MRI | <details><summary>BRISC 2025<br>`brisc`</summary><strong>BRISC 2025 (brain tumor MRI classification images)</strong><br>Training uses images from the publisher's training split and the held set uses images from its test split. The dataset gives no patient identifiers.</details> | [Figshare](https://doi.org/10.6084/m9.figshare.30533120.v1 "10.6084/m9.figshare.30533120")<br>[Publisher](https://www.kaggle.com/datasets/briscdataset/brisc2025) | [`3167e9bd`](../data/acquire/brisc.json "v1") | CC BY 4.0 (hosting listing) | 206 |
| Structural MRI | <details><summary>RadImageNet, abdomen<br>`rin_mri_abdomen`</summary><strong>RadImageNet, MRI abdomen group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_abdomen.json) | [Non-commercial research](../data/acquire/rin_mri_abdomen.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 4,933 |
| Structural MRI | <details><summary>RadImageNet, ankle and foot<br>`rin_mri_ankle`</summary><strong>RadImageNet, MRI ankle and foot group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_ankle.json) | [Non-commercial research](../data/acquire/rin_mri_ankle.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 4,588 |
| Structural MRI | <details><summary>RadImageNet, hip<br>`rin_mri_hip`</summary><strong>RadImageNet, MRI hip group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_hip.json) | [Non-commercial research](../data/acquire/rin_mri_hip.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 2,835 |
| Structural MRI | <details><summary>RadImageNet, knee<br>`rin_mri_knee`</summary><strong>RadImageNet, MRI knee group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_knee.json) | [Non-commercial research](../data/acquire/rin_mri_knee.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 3,580 |
| Structural MRI | <details><summary>RadImageNet, shoulder<br>`rin_mri_shoulder`</summary><strong>RadImageNet, MRI shoulder group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_shoulder.json) | [Non-commercial research](../data/acquire/rin_mri_shoulder.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 2,711 |
| Structural MRI | <details><summary>RadImageNet, spine<br>`rin_mri_spine`</summary><strong>RadImageNet, MRI spine group (training split of RadImageNet-VQA)</strong><br>Only the training split of RadImageNet-VQA is read. Eight images per class, chosen by hash, are kept out of training; the release has no patient identifiers, so a held image may share a patient with a training image.</details> | [Hugging Face](https://huggingface.co/datasets/raidium/RadImageNet-VQA/tree/9add2548cca069f088b9d0e44bfac849a53a5c31 "raidium/RadImageNet-VQA") | [`9add2548`](../data/acquire/rin_mri_spine.json) | [Non-commercial research](../data/acquire/rin_mri_spine.json "RadImageNet LLC Dataset Research Use Agreement (non-commercial research)") | 1,803 |
| Optical imaging (clinical photography) | <details><summary>PAD-UFES-20<br>`padufes`</summary><strong>PAD-UFES-20 (smartphone images of skin lesions)</strong><br>The dataset has no official split. 20% of patients, chosen by hash, are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/chehablab/PAD-UFES-20/tree/db6a195e84dfbb7b8c9d7506882e42946bbcaa7d "chehablab/PAD-UFES-20") | [`db6a195e`](../data/acquire/padufes.json) | CC BY 4.0 | 2,526 |
| Optical imaging (dermoscopy) | <details><summary>ISIC 2019<br>`isic2019`</summary><strong>ISIC 2019 challenge training images (BCN20000, HAM10000, MSK)</strong><br>Training uses the challenge's training images, of which 20% of lesions, chosen by hash, are kept out. The challenge's test images are not used.</details> | [Hugging Face](https://huggingface.co/datasets/MaksLew/ISIC2019/tree/ddcacbe899c781ceef6ba25a727ae177034fdf9d "MaksLew/ISIC2019") | [`ddcacbe8`](../data/acquire/isic2019.json) | CC BY-NC 4.0 | 4,020 |
| Optical imaging (fundus photography) | <details><summary>APTOS 2019<br>`aptos`</summary><strong>APTOS 2019 Blindness Detection, labelled training set</strong><br>Only the labelled training set of the competition is public. 20% of its images, chosen by hash, are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/bumbledeep/aptos/tree/f7c39edf349fc59b86a71b593bc74dc444f52279 "bumbledeep/aptos")<br>[Publisher](https://www.kaggle.com/competitions/aptos2019-blindness-detection) | [`f7c39edf`](../data/acquire/aptos.json) | APTOS 2019 competition rules | 4,039 |
| Optical imaging (fundus photography) | <details><summary>iChallenge-PALM19<br>`palm`</summary><strong>iChallenge-PALM19 (PALM pathologic myopia challenge)</strong><br>Training and held images both come from the challenge's training set, of which 20% of images, chosen by hash, are kept out of training. The challenge's validation and test sets are not used.</details> | [Hugging Face](https://huggingface.co/datasets/MedOtter/iChallenge-PALM19/tree/a4d419718fce4e768dcefc793ec9bb11e4480aea "MedOtter/iChallenge-PALM19") | [`a4d41971`](../data/acquire/palm.json) | CC0 | 928 |
| Optical imaging (fundus photography) | <details><summary>IDRiD<br>`idrid`</summary><strong>IDRiD (lesion segmentation set)</strong><br>Training uses the publisher's 54 training images of the segmentation set and the held set uses its 27 test images.</details> | [Hugging Face](https://huggingface.co/datasets/MedOtter/IDRiD/tree/ef42758f47852cdd7492bbf092cd6d6fccedabe8 "MedOtter/IDRiD") | [`ef42758f`](../data/acquire/idrid.json) | CC BY 4.0 | 543 |
| Optical imaging (fundus photography) | <details><summary>JSIEC 1000<br>`jsiec`</summary><strong>JSIEC 1000 fundus images, 39 classes</strong><br>The dataset has no official split. 20% of images, chosen by hash, are kept out of training.</details> | [Kaggle](https://www.kaggle.com/datasets/linchundan/fundusimage1000 "linchundan/fundusimage1000") | [v4](../data/acquire/jsiec.json) | Open Database License; contents under Database Contents License 1.0 | 1,898 |
| Optical imaging (fundus photography) | <details><summary>RFMiD<br>`rfmid`</summary><strong>RFMiD (retinal fundus images, disease labels)</strong><br>Training uses images of the publisher's training set and the held set uses images of its validation set. The publisher's test set is not used.</details> | [Hugging Face](https://huggingface.co/datasets/ctmedtech/RFMID/tree/16ee0cf528e9cb6ec38a6d7b1f3e4580172bc1da "ctmedtech/RFMID")<br>[Publisher](https://www.mdpi.com/2306-5729/6/2/14) | [`16ee0cf5`](../data/acquire/rfmid.json) | CC BY 4.0 | 177 |
| Optical imaging (optical coherence tomography) | <details><summary>OCT2017<br>`oct2017`</summary><strong>OCT2017 (retinal optical coherence tomography)</strong><br>Training uses the publisher's train split and the held set uses its test split.</details> | [Hugging Face](https://huggingface.co/datasets/chehablab/OCT2017/tree/0b45730400807a9ca0443103e9fe15a7773fe9e6 "chehablab/OCT2017") | [`0b457304`](../data/acquire/oct2017.json) | CC BY 4.0 | 5,503 |
| Ultrasound imaging (B-mode ultrasound) | <details><summary>BUSI<br>`busi`</summary><strong>BUSI (breast ultrasound images)</strong><br>The dataset has no official split. 20% of images, chosen by hash, are kept out of training.</details> | [Hugging Face](https://huggingface.co/datasets/MedOtter/BUSI/tree/a1c102bb4aba406bc685b6aa1152fe23f608f091 "MedOtter/BUSI") | [`a1c102bb`](../data/acquire/busi.json) | CC BY 4.0 | 2,139 |
| Ultrasound imaging (B-mode ultrasound) | <details><summary>FETAL_PLANES_DB<br>`fetal_planes`</summary><strong>FETAL_PLANES_DB (maternal-fetal ultrasound standard planes)</strong><br>The publisher's train and test split is used, in which no patient is on both sides. Training uses 40 images from 40 patients of the training side, eight for each of five standard planes.</details> | [Zenodo](https://zenodo.org/records/3904280 "3904280") | [ZIP](../data/acquire/fetal_planes.json "FETAL_PLANES_ZENODO.zip, 2,088,522,169 bytes") | CC BY 4.0 | 283 |
| X-ray imaging (chest x-ray) | <details><summary>ChestX-Det<br>`chestxdet`</summary><strong>ChestX-Det (annotations on NIH ChestX-ray14 films)</strong><br>Training uses publisher training films whose parent film is on the NIH ChestX-ray14 train and validation list and whose patient is on neither the NIH test list nor the NIH box annotation list. The held set uses the publisher's test films.</details> | [Hugging Face](https://huggingface.co/datasets/MedOtter/ChestX-Det/tree/ea938d6920289b0662812885d718420e981267b6 "MedOtter/ChestX-Det") | [`ea938d69`](../data/acquire/chestxdet.json) | Apache-2.0 annotations on CC0 NIH images | 8,832 |
| X-ray imaging (chest x-ray) | <details><summary>Kermany chest X-rays<br>`kermany_cxr`</summary><strong>Kermany paediatric chest radiographs (chest-xray-pneumonia)</strong><br>Training uses the publisher's train split and the held set uses its test split.</details> | [Hugging Face](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/tree/c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc "hf-vision/chest-xray-pneumonia") | [`c1a67c18`](../data/acquire/kermany_cxr.json) | CC BY 4.0 | 3,164 |
| X-ray imaging (radiography) | <details><summary>Knee osteoarthritis<br>`knee_kl`</summary><strong>Knee Osteoarthritis Dataset with Severity Grading (knee radiographs of the Osteoarthritis Initiative with Kellgren-Lawrence grades)</strong><br>Training uses the publisher's train folder and the held set uses its test folder, which holds other patients.</details> | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity "shashwatwork/knee-osteoarthritis-dataset-with-severity") | [v1](../data/acquire/knee_kl.json) | CC BY 4.0 | 2,727 |

The pipeline reads the full revisions, archive sizes and available checksums from the [acquisition records](../data/acquire/). In [`data/sources.json`](../data/sources.json), publisher entries with a name and year identify the dataset citation.

## Terms by licence class

Each source belongs to one licence class (`license_class` in `data/sources.json`). The terms are those stated for the copy that was read, in some cases by a hosting copy and not by the original publisher. They are given as a disclosure and are not a statement of rights. The shares are shares of the 109,224 training requests, rounded to two decimal places.

### Permissive

6 sources, 15,027 training requests (13.76%). Terms in this class: Apache-2.0 annotations on CC0 NIH images; CC0; MIT.

- `chestxdet`: 8,832 requests (8.09%)
- `hep2`: 4,526 requests (4.14%)
- `palm`: 928 requests (0.85%)
- `otoscopy`: 388 requests (0.36%)
- `pcam`: 316 requests (0.29%)
- `bbbc039`: 37 requests (0.03%)

### Attribution

17 sources, 42,979 training requests (39.35%). Terms in this class: CC BY 4.0; CC BY 4.0 (hosting listing).

- `dsad`: 6,776 requests (6.20%)
- `oct2017`: 5,503 requests (5.04%)
- `dsad_box`: 4,192 requests (3.84%)
- `nct_crc`: 4,015 requests (3.68%)
- `pbc`: 3,993 requests (3.66%)
- `kermany_cxr`: 3,164 requests (2.90%)
- `knee_kl`: 2,727 requests (2.50%)
- `kather2016`: 2,559 requests (2.34%)
- `padufes`: 2,526 requests (2.31%)
- `busi`: 2,139 requests (1.96%)
- `bccd_box`: 1,892 requests (1.73%)
- `bccd`: 1,183 requests (1.08%)
- `amyloid`: 1,101 requests (1.01%)
- `idrid`: 543 requests (0.50%)
- `fetal_planes`: 283 requests (0.26%)
- `brisc`: 206 requests (0.19%)
- `rfmid`: 177 requests (0.16%)

### Share-alike

3 sources, 7,699 training requests (7.05%). Terms in this class: CC BY-SA 4.0; Open Database License; contents under Database Contents License 1.0.

- `mhsma`: 5,533 requests (5.07%)
- `jsiec`: 1,898 requests (1.74%)
- `hushem`: 268 requests (0.25%)

### Non-commercial

5 sources, 9,542 training requests (8.74%). Terms in this class: CC BY-NC 4.0; CC BY-NC-SA 4.0; CC BY-NC-SA 4.0 (upstream Cholec80 and CholecT50 terms).

- `pitvqa`: 4,511 requests (4.13%)
- `isic2019`: 4,020 requests (3.68%)
- `cis_tool`: 636 requests (0.58%)
- `pannuke`: 287 requests (0.26%)
- `endo_marked`: 88 requests (0.08%)

### Research use or custom terms

12 sources, 33,977 training requests (31.11%). Terms in this class: APTOS 2019 competition rules; Experimental use with citation (authors' statement); Non-commercial research use with attribution (publisher statement); RadImageNet LLC Dataset Research Use Agreement (non-commercial research); Research and educational use (Kvasir terms).

- `rin_ct_abdomen`: 5,502 requests (5.04%)
- `rin_mri_abdomen`: 4,933 requests (4.52%)
- `rin_mri_ankle`: 4,588 requests (4.20%)
- `aptos`: 4,039 requests (3.70%)
- `rin_mri_knee`: 3,580 requests (3.28%)
- `rin_mri_hip`: 2,835 requests (2.60%)
- `rin_mri_shoulder`: 2,711 requests (2.48%)
- `kvasir_v2`: 2,400 requests (2.20%)
- `rin_mri_spine`: 1,803 requests (1.65%)
- `rin_ct_lung`: 1,203 requests (1.10%)
- `breakhis`: 206 requests (0.19%)
- `sipakmed`: 177 requests (0.16%)

## How images map to the manifest

Each row of the manifest carries the following fields that link it to an image of the original dataset.

- `source`: the key of the source, one of the 43 `key` values of `data/sources.json`. The keys `bccd` and `bccd_box` read the same dataset, as do `dsad` and `dsad_box`. The eight keys that begin with `rin_` are parts of one release.
- `group`: a string that names the unit of the original dataset to which the image belongs. Depending on the source this is a patient, a surgery or video, a slide or plate, a lesion, or a single image when the dataset gives nothing larger. The `unit` entry of each source in `data/sources.json` says what the value identifies. For 13 sources (`bbbc039`, `breakhis`, `brisc`, `cis_tool`, `endo_marked`, `fetal_planes`, `kvasir_v2`, `otoscopy`, `pannuke`, `pcam`, `pitvqa`, `rfmid`, `sipakmed`) part or all of the rows store the SHA-256 digest of the key, written as 64 hexadecimal characters, instead of the key itself. In these sources two different `group` values can name the same unit. For `cis_tool` and `pitvqa` every training row has the digest form.
- `unit`: a pair of strings, present on the 99,512 training rows of the other 30 sources. The first string is the source key, except that rows of `bccd_box` carry `bccd` and rows of `dsad_box` carry `dsad`. The second string is the unit key. It equals `group`, except on 1,035 rows of `isic2019`, where `group` names the image and `unit` names the lesion.
- `digest`: the SHA-256 digest of the staged image file, as 64 hexadecimal characters. It identifies the exact bytes of the image that the request uses.
- `original_digest`: present on 70,385 training rows of the same 30 sources. It is the SHA-256 digest of the prepared image before any mark was drawn on it. It equals `digest` when nothing was drawn. It differs on 9,405 rows of `bccd`, `chestxdet`, `dsad` and `idrid`, where a box, an outline or a shaded region was drawn. It is the digest of the prepared image and not of the publisher's file.

`data/sources.json` gives each source one origin class (`image_origin`) and a note (`image_origin_note`). The class says how the staged file relates to the file in the copy that was read.

| Origin class | Meaning | Sources |
|---|---|---:|
| file as distributed | The staged file has the same bytes as the file in the copy that was read. | 3 |
| bytes embedded in the hosting copy | The image bytes stored inside the data files of the hosting copy are used unchanged. | 0 |
| re-encoded from the original | The image was decoded and written again, in some sources at a reduced size of at most 512 pixels on the longer side. The picture is the same, but the digest differs from the digest of the file that was read. | 32 |
| derived | A box, an outline, a ring, a shaded region or a coloured overlay from the dataset's annotations was drawn on the image, and the question refers to the mark. | 8 |
| unknown | The relation is not known. | 0 |

- File as distributed: `brisc`, `otoscopy`, `sipakmed`.
- Re-encoded from the original: `amyloid`, `aptos`, `bccd_box`, `breakhis`, `busi`, `dsad_box`, `fetal_planes`, `hep2`, `hushem`, `isic2019`, `jsiec`, `kather2016`, `kermany_cxr`, `knee_kl`, `kvasir_v2`, `mhsma`, `nct_crc`, `oct2017`, `padufes`, `palm`, `pbc`, `pcam`, `pitvqa`, `rfmid`, `rin_ct_abdomen`, `rin_ct_lung`, `rin_mri_abdomen`, `rin_mri_ankle`, `rin_mri_hip`, `rin_mri_knee`, `rin_mri_shoulder`, `rin_mri_spine`.
- Derived: `bbbc039`, `bccd`, `chestxdet`, `cis_tool`, `dsad`, `endo_marked`, `idrid`, `pannuke`.

A digest in the manifest equals the digest of a publisher's file only for the three sources of the first class and for the 42 unchanged PNG (Portable Network Graphics) files of `breakhis`. Every other staged file is rebuilt from its original by the pipeline, and the digest decides whether the rebuilt file is accepted.

## How a prepared image is rebuilt

[`data/origins/`](../data/origins) holds one table per source key, 44 in all: the 43 sources and `endo_anatomy`. A row names one prepared image, the original items it is made from and its preparation.

- An original item is a file of the copy that was read, or a part of one: a member of an archive, a cell of a Parquet or Arrow table, or a window of bytes. Each item is recorded with its SHA-256 digest, its size and its position in the file. The 44 tables name 42,474 original items, 8.9 GB in total. `acquire fetch` copies each item out of the source's files and checks its digest.
- A preparation is a function in [`chrestomed/recipes/`](../chrestomed/recipes), named in the row together with its arguments (for a marked image, for example, the position of the annotation and the colour). `build` applies it and writes the file only if its SHA-256 digest equals the name of the image in the manifest.

| Preparation | Prepared images | What it does |
|---|---:|---|
| `shrink_jpeg` | 33,372 | Converts to RGB, reduces with the LANCZOS filter to 512 pixels on the longer side if the image is larger, and encodes as JPEG at quality 92. The 2,048 training images of `oct2017` are decoded and encoded a second time. |
| `chestxdet_region`, `chestxdet_box` | 3,838 | The reduced chest film with one annotated finding drawn on it: a polygon filled in translucent red, or a green box. |
| `dsad_outline`, `dsad_frame` | 1,896 | A surgery frame reduced and encoded, then decoded, centred on a square black canvas and encoded again; for `dsad_outline` the border of the organ mask is painted red before the second encoding. |
| `mhsma_pixels` | 1,022 | Pixel values stored as nested lists in the hosting copy become a greyscale image, which is then prepared as in `shrink_jpeg`. |
| `bccd_boxed` | 646 | The reduced blood smear image with one cell marked by a green box. |
| `thumb_jpeg` | 594 | Reduced to fit 512 by 512 and encoded as JPEG at quality 94 (`pitvqa`, 56 files of `breakhis`) or 95 (`rfmid`). |
| `copy` | 260 | The file as distributed (`brisc`, `otoscopy`, `sipakmed`, 42 files of `breakhis`). |
| `idrid_shaded`, `idrid_outlined` | 206 | The reduced fundus photograph with the lesions of one type shaded in red or outlined in red, from the segmentation mask. |
| `pannuke_ring` | 164 | A 256 by 256 tissue field with a ring around one nucleus, stored as PNG. |
| `cis_outline` | 136 | A laparoscopy frame with one instrument outlined from its mask, then reduced and encoded as JPEG at quality 94. |
| `endoscapes_overlay` | 53 | A reduced laparoscopy frame, encoded, decoded, painted with an overlay of annotated regions and encoded again. |
| `thumb_png` | 40 | Reduced to fit 512 by 512 and stored as PNG (`fetal_planes`). |
| `bbbc039_rings` | 17 | A 16-bit fluorescence field stretched to 8 bits, with rings around the counted nuclei, stored as PNG. |

The bytes of a JPEG depend on the encoder. The images were prepared, and are rebuilt, with the `Pillow` 12.3.0 wheel from PyPI, which carries its own JPEG library. With another build of the library a rebuilt file can differ; `build` then reports the image as different and writes nothing.

Check of 23 December 2026: from the original items alone, `build` wrote all 42,244 prepared images into an empty folder, and `panel verify` found every file present with the digest that the manifest names.

Checksums of the archives are given in the source table and in `data/acquire/`. Two further archives of `bbbc039` were read for labels only when the manifest was built:

- masks archive: SHA-256 `f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710`
- metadata archive: SHA-256 `a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2`

## Caveats

Revisions. For 24 sources the revision of the copy was not recorded when the data were first read (`aptos`, `busi`, `chestxdet`, `hep2`, `hushem`, `isic2019`, `jsiec`, `kather2016`, `kermany_cxr`, `knee_kl`, `kvasir_v2`, `mhsma`, `nct_crc`, `padufes`, `pbc`, `pcam` and the eight `rin_` keys). They are pinned to the state of the hosting copy on 23 December 2026: a commit hash on Hugging Face, the current version number on Kaggle. Every prepared image of these sources was rebuilt byte for byte from the pinned state. This shows that the pinned copy holds the same image bytes. It does not show that it is the commit that was first read.

Repeated items. Some copies hold the same bytes under more than one name (322 items of `oct2017`, 9 of `padufes`, 1 of `brisc`). The origin table records one of the names, chosen by replaying the order in which the items were first read.

Per source:

- `aptos`: The hosting copy declares an MIT licence while the competition page makes use subject to the competition rules; the terms field gives the competition rules, whose text is not reproduced here.
- `bccd`, `bccd_box`: The hosting copy's licence tag is `cc` without a variant, so the CC BY 4.0 entry was not confirmed from that copy.
- `breakhis`: The publisher's page carries a statement that limits use to non-commercial research and, separately, a CC BY 4.0 link; the terms field follows the more restrictive statement.
- `brisc`: The Figshare record that was read gave no licence value; CC BY 4.0 is the licence shown on the publisher's Kaggle listing.
- `busi`, `chestxdet`, `hep2`, `hushem`, `isic2019`, `kather2016`, `kermany_cxr`, `knee_kl`, `mhsma`, `nct_crc`, `oct2017`, `padufes`, `palm`, `pbc`: The licence is the one declared for the hosting copy and was not checked against the original publisher.
- `cis_tool`: The licence of the CholecInstanceSeg annotation record was not confirmed; the terms field gives the CC BY-NC-SA 4.0 terms of the parent videos.
- `idrid`: The hosting copy carries no licence tag, and the CC BY 4.0 entry was not checked against the original publisher.
- `jsiec`: Two licence statements exist for this Kaggle dataset, the Open Database License for the database and the Database Contents License 1.0 for its contents; the licence class follows the first.
- `kvasir_v2`: The terms field is a short summary of the publisher's terms of use and was not checked against their full text.
- `otoscopy`: The original authors and the collection behind this Kaggle dataset are not identified; CC0 is the licence shown on the Kaggle listing.
- `pannuke`: The publisher gives no slide identifiers, so independence of training and held fields at slide level is not verified.
- `rfmid`: Patient identifiers and image-use terms were not reconciled with the original release.
- `rin_ct_abdomen`, `rin_ct_lung`, `rin_mri_abdomen`, `rin_mri_ankle`, `rin_mri_hip`, `rin_mri_knee`, `rin_mri_shoulder`, `rin_mri_spine`: Access to the hosting copy is gated, and the text of the agreement named in the terms field is not reproduced here.
- `sipakmed`: The terms field paraphrases the authors' statement on the dataset page and is not its exact wording.
