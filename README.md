# SMS Spam Detection

This project compares four ways to represent SMS messages for spam detection, from word counts to contextual BERT embeddings. **BERT embeddings with logistic regression achieved a spam-class F1 score of 0.97 on 2,786 held-out messages.**

## Results

| Text representation | Classifier | Spam F1 | Accuracy |
| --- | --- | ---: | ---: |
| Bag-of-words | Multinomial Naive Bayes | 0.93 | 0.98 |
| TF-IDF | Support Vector Machine | 0.93 | 0.98 |
| Mean-pooled Word2Vec | Logistic regression | 0.82 | 0.95 |
| BERT embeddings | Logistic regression | **0.97** | **0.99** |

Scores are rounded to two decimal places as reported in the notebook. The test set contained **373 spam** and **2,413 legitimate** messages. We emphasize spam-class F1 because it accounts for both missed spam and legitimate messages flagged as spam. The table compares complete pipelines, each with its own text representation and classifier.

## Methods

1. **Bag-of-words baseline.** Count word occurrences and fit multinomial Naive Bayes. We implemented the classifier with NumPy and Laplace smoothing, then checked that it reproduced the scikit-learn baseline scores.
2. **TF-IDF.** Reduce the weight of terms common across the training corpus and compare linear discriminant analysis, quadratic discriminant analysis, logistic regression, and a support vector machine. Fit the vocabulary and term weights on training messages.
3. **Word2Vec.** Average the pretrained vectors of words found in the vocabulary to represent each SMS, then fit logistic regression.
4. **BERT.** Use pretrained BERT-base representations as fixed input to logistic regression. The notebook demonstrates masked mean pooling to make one vector per SMS while excluding padding, and uses cached embeddings for the classifier evaluation.

We used the provided train and test split and selected hyperparameters for the tuned classifiers with five-fold cross-validation on the training set. As an unsupervised extension, we fit Gaussian mixture models to PCA-reduced BERT embeddings.

## Data Drift

We checked whether SMS messages from the training and test sets differed in BERT embedding space. Both checks use the message representations and split membership, so they can run without spam labels.

- **Hotelling’s T² test.** We fit PCA on the training embeddings, projected both splits onto the same five components, and tested whether their mean vectors differed. The result was **p = 0.126**, above the 0.05 significance threshold.
- **Train-versus-test classification.** We labeled each embedding by its source split and trained a logistic regression model to predict that label. It achieved **49% accuracy** on held-out embeddings, close to the 50% reference for random guessing between the two splits.

Together, these checks gave little evidence of a distribution shift in the BERT representations for the supplied split. The result is limited to the mean differences and linear separation these checks can detect.

## Notebook

I worked with a project partner to build and evaluate the models in the [SMS spam detection notebook](spam_detection.ipynb). The notebook includes the code and saved outputs. To rerun the experiments, you’ll need the original data splits and cached BERT embeddings.
