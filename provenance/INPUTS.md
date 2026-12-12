# Available inputs

Independent copies of the available Adamson H5AD, HiG2Vec embeddings, GO annotations and graphs, gene identifier mappings, and the dereferenced PCNet graph are in `inputs/`. Their original source paths and SHA-256 hashes are in `inputs_manifest.json`. These are experiment dependencies; copying them does not establish authorship or grant a new license.

`inputs/datasets/adamson.h5ad` is the only actual H5AD file in the audited source dataset tree. The nested Adamson, Dixit, Norman, Replogle K562, and Replogle RPE1 dataset directories were empty. The available Adamson file has not been validated as a substitute for the processed files named in historical configurations. In particular, embeddings stored in an AnnData `obsm` field, preprocessing, gene order, perturbation labels, and split metadata must be checked before a dataset-level run.

The historical `PCNet2.2_graph.pkl` was a symlink to `/home/saigum/Downloads/PCNet2.2_graph.pkl`. The extracted copy is a regular file and does not depend on that location. The historical top-level HiG2Vec symlink points to the same content copied from `gembeddings/`.

The available Adamson H5AD has 68,603 cells and 5,060 genes, `condition`/`control` observation fields, and an `X_aido_cell` representation in `obsm` (see `adamson_input_metadata.json`). Its compatibility with each historical configuration still needs verification. GenePT embeddings, pretrained autoencoder weights, and the other processed H5AD files referenced in machine-specific historical configurations require separate verification or supply. No full training or dataset-level reproduction was run during extraction. The runnable interface accepts explicit input paths; the original paths remain in the exact snapshots.
