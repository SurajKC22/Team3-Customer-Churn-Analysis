# Predictive Modelling: Churn Prediction Using an Artificial Neural Network

**ACS Work Integrated Learning – Data Analytics | Team 3**  
**Author:** Zannatul Ferdous (Annie), Data Analyst – Predictive Modelling  
**Jira:** CHURN-24 (ANN training and evaluation)  
**Notebook:** `ANN_Churn_Model.ipynb` (this folder)

---

## 1. Purpose

The aim of this stage was to predict which customers are likely to leave the company (churn), so that the retention team can contact them before they go. We built an Artificial Neural Network (ANN) and compared it with a simpler model, logistic regression, to check whether the extra complexity of an ANN is worth it. We also used the model to identify which customer characteristics drive churn, to support the business recommendations.

## 2. Data used and why

We used the team-approved **Version 2** processed dataset prepared by the Data Engineers.

- **Why Version 2:** the original dataset contained 302 duplicate rows, and 81 identical records appeared in both the training and test sets. A model tested on customers it has already seen looks better than it really is. Version 2 removed the duplicates before splitting, so the test is a fair measure of performance on new customers.
- **Size:** 6,741 customers; 5,392 for training and 1,349 for testing (80/20 split), with 10 features each and no missing values.
- **Why the split is stratified:** churners are only about 26.5% of customers. Stratifying keeps that same rate in both sets, so each set represents the real customer base.
- **Why the data is encoded:** an ANN only works with numbers. Yes/No answers were coded as 0/1, and contract type and internet service were one-hot encoded into separate 0/1 columns.
- **Why the data is scaled:** an ANN multiplies each input by a weight. Tenure ranges up to 72 and monthly charges up to 119, while the 0/1 columns are tiny by comparison. Without scaling, the large-range features would dominate and training would be unstable. The scaler was fitted on the training data only, so no information from the test set leaked into the model.

## 3. Method and the reason for each step

| Step | What we did | Why |
|---|---|---|
| Validation set | Set aside 20% of the training data (stratified) | To make decisions (when to stop training, which cut-off to use) without looking at the test set. Using the test set for decisions would make the final score too optimistic. |
| Benchmark | A model that always predicts "no churn" | Because only ~26% of customers churn, this lazy model scores 73.5% accuracy while catching zero churners. It proves accuracy alone is misleading and sets a minimum any real model must beat. |
| Baseline | Logistic regression with `class_weight="balanced"` | A simple, well-understood model to compare against, so the choice of an ANN can be justified. Balanced weights make it pay attention to the smaller churn group. |
| ANN | scikit-learn `MLPClassifier`: 10 inputs → 16 neurons → 8 neurons → 1 output (churn probability), ReLU activation, small L2 penalty (alpha = 0.001) | An ANN can learn combinations of factors (for example, a new customer *and* a high bill) that a simple additive model can miss. The network is kept small because there are only 10 features; a larger one would memorise the training customers. |
| Early stopping | Training checked the validation loss after every epoch and stopped after 15 epochs without improvement, keeping the best version | To prevent overfitting (memorising the training data instead of learning general patterns). |
| Decision cut-off | Chose the probability cut-off that maximised F1 on the validation set | The default 0.5 misses many churners because they are the minority. For a telecommunications company, losing a customer usually costs more than sending an unnecessary retention offer. |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve on the untouched test set | To evaluate beyond accuracy and show both how many churners are caught and how many alerts are false alarms. |
| Explanation | Permutation importance (shuffle each feature and measure the drop in ROC-AUC) | ANNs are hard to explain ("black box"). This shows which features the model relies on, linking the model to business actions. |

## 4. Results

### 4.1 Learning curve

![ANN learning curve](ann_learning_curve.png)

**Interpretation:** For the first 5 epochs, both the training and validation loss dropped quickly. After that, the validation loss stayed slightly above the training loss, but the gap stayed about the same, which shows the model was learning general patterns rather than memorising. The validation loss stopped improving around epoch 62, so early stopping kept that version of the model.

### 4.2 Model comparison (test set, 1,349 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Cut-off |
|---|---|---|---|---|---|---|
| Always "No" (benchmark) | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 | – |
| Logistic Regression | 0.719 | 0.482 | 0.799 | 0.601 | 0.817 | 0.46 |
| ANN | 0.742 | 0.510 | 0.749 | 0.606 | 0.810 | 0.26 |

**Interpretation:** Both models performed much better than the "always No" benchmark, which caught 0% of churners, while the ANN caught 75% (recall). The ANN and logistic regression scored almost the same, with F1 of 0.606 and 0.601 and ROC-AUC of 0.810 and 0.817 respectively. Using a lower cut-off of 0.26 helped the ANN catch more churners, at the cost of more false alarms. This suggests that with only 10 features, a simple model can capture most of the churn patterns.

### 4.3 Confusion matrix

![ANN confusion matrix](ann_confusion_matrix.png)

**Interpretation:** Out of 358 customers who actually churned, the ANN correctly caught 268 but missed 90. It also flagged 258 customers who would have stayed (false alarms). For the retention team, this means about half of the customers they contact would be real churners, while only 90 churners would leave without being contacted.

### 4.4 ROC curve

![ROC curve](roc_curve.png)

**Interpretation:** Both curves sit well above the diagonal line, which shows the models are much better than random guessing. The two curves are close together, with AUC of about 0.81 for the ANN and 0.82 for logistic regression. This means the ANN can correctly rank a churner above a non-churner about 81% of the time.

### 4.5 What drives churn

![ANN feature importance](ann_feature_importance.png)

**Interpretation:** The ANN relies most on tenure (importance 0.212) and monthly charges (0.118), while features such as one-year contract and fibre optic internet have almost no effect. This matches the data, where new customers (0–12 months) churned at 48% compared with 9.6% for customers of more than four years.

## 5. Model choice

Both models clearly beat the benchmark. The ANN was slightly better on accuracy, precision and F1; logistic regression was slightly better on recall and ROC-AUC. Because the ANN did not clearly outperform the simpler model, either could be used in practice. Logistic regression is easier to explain to a business audience, while the ANN offers flexibility if more customer data becomes available. The honest finding is that with only 10 features, most of the churn pattern is simple enough for a basic model to capture.

## 6. Business insights

- **Focus on new customers.** Tenure is the strongest driver, and nearly half of first-year customers leave. An onboarding programme in the first 12 months (welcome check-ins, early support, plan reviews) targets the highest-risk group.
- **Review value for high-bill customers.** Monthly charges are the second-strongest driver. Loyalty discounts or plan reviews for customers on higher bills could reduce churn in this group.
- **Use the model as an early-warning list.** At the chosen cut-off, the model flags about 526 of 1,349 test customers, about half of whom are real churners, while missing only 90 churners. A low-cost retention offer makes this trade-off worthwhile.
- **Link to customer segments.** The predictions file (`ANN_Churn_Predictions.csv`) can be combined with the K-Means segments to target retention actions by segment.

## 7. Limitations

- Only 10 features describe each customer, so the model has limited information (for example, no usage, complaints or payment history).
- Some customers have identical details but different churn outcomes (31 in the test set), so no model can predict them all correctly.
- ANNs are harder to explain than simple models; permutation importance helps but is only a partial explanation.
- The cut-off balances catching churners against false alarms; the business may prefer a different balance depending on the cost of retention offers.
- Results come from one train/test split; repeating the evaluation with cross-validation would give a more stable estimate.

## 8. Possible improvements

- Collect more customer data (usage, complaints, payment method, support calls).
- Try other models such as random forest or gradient boosting, and tune the network size.
- Use cross-validation to confirm results are stable.
- Set the cut-off using real business costs of a lost customer versus a retention offer.

## 9. Files in this folder

- `ANN_Churn_Model.ipynb`: full notebook with code, charts and interpretations
- `ANN_Churn_Predictions.csv`: churn probability and prediction for each test customer
- `ann_learning_curve.png`, `ann_confusion_matrix.png`, `roc_curve.png`, `ann_feature_importance.png`: result charts
- `ANN_Modelling_Writeup.md`: this write-up
