# AG News Classification and Topic Discovery

This report documents two experiments I conducted on AG News for an assignment in my Master of Data Science program. The first compares a BiLSTM with a fine-tuned DistilBERT model across different inputs and training sizes. The second compares K-means and BERTopic on news descriptions. All results come from the original saved runs. [Experiment notebook](ag_news_classification_and_topic_discovery.ipynb)

## Dataset and experimental design

AG News contains article titles and descriptions labeled World, Sports, Business, or Sci/Tech. The coursework provided CSV files with 20,000 training, 2,000 development, and 7,600 test records. Both experiments used the full course training split and a fixed, stratified subset of 2,000 records sampled from that split. [AG News Classification Dataset on Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)

## Text classification

The experiment trained each model on either titles or descriptions at each training size and measured accuracy on the course test split. Both models used the DistilBERT tokenizer. The BiLSTM learned its own embeddings and sequence features, and DistilBERT fine-tuned a pretrained encoder.

| Training examples | Input | BiLSTM test accuracy | DistilBERT test accuracy |
| ---: | --- | ---: | ---: |
| 2,000 | Title | 49.72% | 82.46% |
| 2,000 | Description | 66.32% | 89.07% |
| 20,000 | Title | 78.17% | 87.57% |
| 20,000 | Description | 85.54% | **91.99%** |

**Input and training size.** Descriptions improved accuracy for both models at both sample sizes. At 20,000 examples, the gain from descriptions was 7.37 percentage points for BiLSTM and 4.42 points for DistilBERT. Descriptions give the models more context when a short headline leaves the subject ambiguous. Increasing the training size from 2,000 to 20,000 helped BiLSTM most, especially on titles, where it gained 28.45 points. DistilBERT already achieved 89.07% with 2,000 descriptions, consistent with the benefit expected from a pretrained encoder.

**Training cost.** On the NVIDIA GeForce RTX 4060 Ti used for the original runs, three epochs on 20,000 descriptions took about 28 seconds for BiLSTM and 5 minutes 20 seconds for DistilBERT. In this setting, DistilBERT’s test accuracy was 6.45 percentage points higher. These times include validation after each epoch.

**Evaluation limitations.** The accuracy table uses the metrics printed by the individual training runs. Four downstream cells labeled as DistilBERT per-class reports and confusion matrices reference the BiLSTM results table. The accompanying error examples inherit the same mistake, so they are excluded from this report. The hyperparameter search fit candidates on one subset of the development data and scored them on another. The final models were fit on the training data. A follow-up could fit candidates on training data, reserve development data for selection, and regenerate the per-class reports and error analysis from the corresponding predictions. The saved DistilBERT run that achieved 91.99% test accuracy used three epochs and a fixed sequence-length limit. Early stopping and length-dependent truncation are follow-up experiments.

## Topic discovery and clustering

Both methods used `all-MiniLM-L6-v2` embeddings of cleaned descriptions. K-means grouped the embeddings directly. BERTopic used UMAP and HDBSCAN to form groups and class-based TF-IDF to describe them. The notebook used representative terms and, for BERTopic, sample documents to generate descriptive topic names with a locally hosted language model.

### K-means

The silhouette and elbow analyses supported three clusters at both sample sizes. The generated labels were **Competitive Sports**, **Tech Market Trends**, and **Middle East Conflict**.

| Documents | Clusters | Silhouette | NMI | ARI |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 3 | 0.0426 | 0.5725 | 0.5237 |
| 20,000 | 3 | 0.0423 | 0.5562 | 0.5235 |

The UMAP projections show a relatively distinct sports group, while the low silhouette scores suggest considerable overlap in the embedding space overall. The results are similar across the two dataset sizes. Stability across random seeds remains an open question.

### BERTopic

At each sample size, the experiment compared a unigram vocabulary with one that included unigrams and bigrams. The larger run yielded seven topics after automatic reduction, including themes about oil markets, the Kerry presidential campaign, and space station operations.

| Documents | Vocabulary | Topic coherence (cᵥ) | NMI | ARI | Outliers |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,000 | Unigrams | 0.3842 | 0.4018 | 0.2059 | 1.1% |
| 2,000 | Unigrams and bigrams | 0.4448 | 0.4018 | 0.2059 | 1.1% |
| 20,000 | Unigrams | 0.4795 | 0.4929 | 0.4278 | 34.1% |
| 20,000 | Unigrams and bigrams | 0.6195 | 0.4929 | 0.4278 | 34.1% |

Bigrams raised coherence at both sample sizes and produced more specific terms, such as *space station* and *presidential candidate*. Normalized mutual information (NMI) and adjusted Rand index (ARI) measure how closely cluster assignments align with the labeled categories. Both scores stayed the same when bigrams were introduced at a given size. The evaluation excludes BERTopic outliers from those scores, so the 20,000-document scores describe roughly two-thirds of that sample. The HDBSCAN minimum cluster size also rose from 15 to 100 between the two runs, making it difficult to isolate the effect of sample size.

### What the two methods reveal

K-means provides a broad map of the corpus. The Tech Market Trends cluster contained articles with words such as *Microsoft*, *software*, *market*, and *price*, suggesting that corporate and technology coverage share a common vocabulary. Sports articles formed a more distinct group with terms such as *league*, *victory*, and *coach*. BERTopic provided a finer-grained view, including topics tied to particular events. The four original categories offer a useful benchmark for classification, while the topic results show where stories cross category boundaries or form narrower themes.
