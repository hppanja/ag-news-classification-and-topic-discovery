# AG News Classification and Topic Discovery

I developed this NLP project for an assignment in my Master of Data Science program. It compares how well models classify news from headlines and descriptions, then explores what themes emerge when the descriptions are grouped without category labels.

## Results

- **Descriptions outperformed headlines for both models at both training sizes.** With 20,000 training examples, DistilBERT reached **91.99%** on descriptions and **87.57%** on headlines. BiLSTM reached **85.54%** and **78.17%**, respectively.
- **BiLSTM gained more from additional training data.** On descriptions, its accuracy rose by **19.22 percentage points** from 2,000 to 20,000 examples, compared with **2.92 points** for DistilBERT.
- **Bigrams made BERTopic’s topic descriptions more specific.** On 20,000 descriptions, adding bigrams raised topic coherence from **0.4795 to 0.6195**. Both configurations left **34.1%** of documents unassigned. The reported label-alignment scores cover only assigned documents.
- **K-means found three broad groups.** Sports formed a distinct group in the UMAP projection, while technology and business appeared together in a cluster about market trends. Low silhouette scores indicated weak separation overall.

## Methods and tools

| Task | Approach |
| --- | --- |
| Text classification | PyTorch BiLSTM and fine-tuned DistilBERT, comparing headlines and descriptions at 2,000 and 20,000 training examples |
| Topic discovery | K-means applied directly to `all-MiniLM-L6-v2` sentence embeddings, and BERTopic applied to the same embeddings using UMAP and HDBSCAN |
| Topic interpretation | Representative terms, two-dimensional UMAP projections, and topic names generated with Gemma 3 through LM Studio |

## Dataset

AG News contains article titles and descriptions labeled World, Sports, Business, or Sci/Tech. The experiments used the course-provided CSV splits, with 20,000 training, 2,000 development, and 7,600 test records. The smaller training subset contains 2,000 stratified examples from the course training split. The Kaggle link identifies the source dataset. [AG News Classification Dataset on Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)

## Project files

- [Experiment notebook](ag_news_classification_and_topic_discovery.ipynb) contains the code, figures, and saved outputs. Open it in a notebook viewer to inspect the experiments.
- [Analysis report](REPORT.md) contains the full results tables, the comparison of methods, and the evaluation limitations.

The notebook retains the original environment settings. An end-to-end run requires adapting the dataset path, installing the dependencies and language resources listed or used in the notebook, and configuring a local LM Studio endpoint for topic naming. The DistilBERT accuracy values above come from the saved training runs. The notebook marks the downstream per-class reports, confusion matrices, and error examples that inadvertently used BiLSTM predictions.
