# MultiVerS tuning on Colab: runtime investigation

The existing tuning bundle does not include a runtime or checkpoints. Upstream MultiVerS recommends Python 3.8 and a CUDA GPU, and its pinned dependencies are substantially older than current Colab runtimes. A separate Python 3.8 environment is therefore a possible approach; [condacolab](https://github.com/conda-incubator/condacolab) provides conda integration for Colab. This approach has not been tested for compatibility with the pinned MultiVerS requirements or the available GPU.

Before accepting any comparison, verify that the `fever_sci` and `longformer_large_science` checkpoint downloads are legitimate upstream files, document their licence and hashes, verify the claim-paper result count against the tuning inputs, and run the paired bootstrap comparison. `fever_sci` was trained on FEVER, PubMedQA and Evidence Inference according to the [upstream README](https://github.com/dwadden/multivers#model-checkpoints); do not assume this proves absence of all content overlap.

The SciFact dev set is inspected. HealthVer and CovidFact test sets must not be loaded in this phase. The notebook-generation tool failed, and no Colab setup, checkpoint inference, or end-to-end test has been completed.
