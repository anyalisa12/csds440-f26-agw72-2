# Explainable Bearing Fault Classification Using One-Dimensional Convolutional Neural Networks and TracIn Influence Estimation

**Grace Anyalisa Waneloba**  
CSDS 440 | Research Project

### Abstract

This study investigates TracIn, a gradient-based influence estimation method that approximates the contribution of training examples using saved model checkpoints. I explored bearing fault classification using the CWRU bearing dataset and a one-dimensional convolutional neural network (1D-CNN). My central question is whether an influential training sample identified by TracIn actually changes the loss of a selected test prediction when removed. The original results show training and validation accuracy approaching 100%, a nonuniform influence distribution, class-dependent gradient alignment and both agreement and disagreement between estimated influence and removal-induced loss changes. The research extensions examine checkpoint selection and class-conditioned attribution; additional label corruption experiments are implemented but their numerical outcomes are not yet documented. Classical influence functions are compared theoretically rather than empirically.

**Keywords:** Influence functions, 1D convolutional neural networks, TracIn, training data attribution.

### Contents

- [1. Related Work](#1-related-work)
- [2. Methods](#2-methods)
- [3. Results, Analysis and Discussion](#3-results-analysis-and-discussion)
- [4. Bibliography](#4-bibliography)

---

## 1. Related Work

The increasing adoption of artificial intelligence has led to the development of sophisticated machine learning models capable of solving complex classification and prediction problems. Deep neural networks have demonstrated the ability to automatically extract relevant features from high-dimensional datasets without requiring extensive manual feature engineering. Convolutional neural networks (CNNs), initially popularized for image recognition, have also demonstrated effectiveness in processing sequential data, including time-series signals.

Despite their predictive capabilities, deep neural networks are frequently regarded as black-box models because the relationship between their internal parameters, training data and resulting predictions is difficult to interpret. Classification accuracy alone does not provide sufficient information regarding the contribution of individual training samples to the learning process. Feature attribution investigates individual input features, whereas training data attribution investigates how examples used during training contribute to the behavior of the resulting model. This study focuses on the latter.

### 1.1 Zhang, Cooper and Gao (2022): CNN bearing classification

Zhang et al. [1] investigated collaborative learning for machine condition monitoring using bearing vibration signals. Their CNN learns localized patterns through convolution and pooling. Their study compares centralized and federated training; the centralized classification setting is relevant to my project, but I do not implement federated learning. Their focus is predictive performance and collaboration rather than attribution of individual training examples.

### 1.2 Koh and Liang (2017): Classical influence functions

Koh and Liang [2] introduced an approach for interpreting black-box predictions using influence functions derived from robust statistics. Given the empirical risk $R(\theta)=\frac{1}{N}\sum_i L(z_i,\theta)$, upweighting one example by $\epsilon$ changes the objective to $R(\theta)+\epsilon L(z_i,\theta)$. Differentiating the stationarity condition at a local optimum gives

Applying the chain rule to the test loss gives:

$$
I_{\mathrm{up,loss}}(z_i,z_{\mathrm{test}})=-\nabla_{\theta}L(z_{\mathrm{test}},\hat{\theta})^T H^{-1}\nabla_{\theta}L(z_i,\hat{\theta})
$$

A negative score predicts that upweighting reduces test loss. Removing a sample corresponds approximately to a perturbation of $-1/N$, reversing the sign. This method avoids retraining for every attribution query. However, inverse Hessian calculations are computationally demanding for large networks, and nonconvex optimization may violate the assumptions of the local approximation. Hessian-vector products can avoid explicitly constructing the full Hessian but do not eliminate the inverse-system approximation.

### 1.3 Pruthi et al. (2020): TracIn

Pruthi et al. [3] proposed estimating training data influence by tracing gradient descent. Rather than relying on curvature at the final optimized parameters, TracIn uses first-order gradients along the training trajectory. Its checkpoint approximation, TracInCP, reduces the need to store every individual SGD update. Positive scores indicate estimated reductions in test loss attributable to training examples; negative scores indicate estimated increases. Its limitations include sensitivity to checkpoint selection, gradient magnitude and the approximation of the actual optimization trajectory.

| Approach | Information used | Strength | Limitation |
|---|---|---|---|
| CNN classification [1] | Learned features and output probabilities | Predictive performance | Does not identify influential training samples |
| Classical influence [2] | Final parameters, gradients and inverse Hessian | Local sensitivity to objective perturbations | Curvature and optimality assumptions |
| TracInCP [3] | Gradients at saved checkpoints | First-order training data attribution | Checkpoint and trajectory approximation |

### 1.4 Research question

What changes the 1D-CNN's prediction when one training sample is removed? Is TracIn able to identify the most relevant training samples in the model? My objective is to investigate attribution reliability, rather than exclusively maximize classification accuracy.

### 1.5 Research gap and objectives

Although classical influence functions provide a theoretical framework for understanding the contribution of training data to model predictions, their applicability to deep neural networks is limited by computational requirements and assumptions regarding the training objective. Gradient-based alternatives address some of these limitations, but their reliability depends on architecture, optimization trajectory, checkpoint selection and the parameters included in attribution. I investigate these limitations in a one-dimensional CNN rather than assuming that high classification accuracy implies reliable explanations.

My original research objectives are retained below, with their current scope clarified.

1. Develop a 1D-CNN and Python implementation to interpret CWRU vibration data and classify four bearing conditions.
2. Use TracInCP to estimate the influence of individual training samples on test predictions.
3. Compare TracInCP with Koh and Liang's influence function (theoretical comparison in this submission; empirical comparison remains future work).
4. Evaluate the accuracy of influence estimation as a function of the number of model checkpoints.
5. Investigate whether influence estimation can identify mislabeled training samples.

### 1.6 Why the two influence methods differ

Koh and Liang differentiate the optimum of a perturbed empirical objective. The Hessian is a matrix of second derivatives, not a vector. Solving a linear system with this matrix accounts for how curvature transforms a training gradient into a parameter perturbation. TracIn instead approximates changes in a test loss along the observed optimization path. It does not require a stationary endpoint or an inverse Hessian, but it is not an exact prediction of the optimum reached after removal. In particular, a positive TracIn score and a negative classical upweighting score both describe a potentially helpful training example. The sign convention must be reconciled before comparing the two methods.

---

## 2. Methods

### 2.1 Dataset and preprocessing

The CWRU Bearing Data Center [4] provides drive-end vibration measurements for normal, ball fault, inner-race fault and outer-race fault conditions. The submitted implementation extracts the `DE_time` channel from MATLAB recordings and divides it into nonoverlapping windows of 1024 measurements. Normal recordings are assumed to be 48 kHz and resampled to 12 kHz; this assumption must be checked against the downloaded recording metadata. The training set consists of 0–1 HP recordings, validation uses 2 HP and testing uses 3 HP. Standardization uses training-set mean and standard deviation. Holding out entire recordings reduces leakage between adjacent windows. No simulated clients are used.

The original report includes the rotating machinery rig below, where M denotes the motor, A and B the rotor discs, and C the bearing supports. Its identity as the actual CWRU apparatus has not been verified; it is retained as a conceptual illustration rather than evidence of the dataset acquisition apparatus.

![Rotating machinery experimental rig](./page_10_figure_12.png)

*Figure 1. Rotating machinery rig retained from the original report (p. 10); original source requires confirmation.*

![Four bearing vibration conditions](./page_11_figure_05.png)

*Figure 2. Published waveform examples retained from the original report (p. 11), attributed there to Wang and Ge (2026); not newly generated signals.*

The waveform examples illustrate differences in temporal structure and impact amplitude. A convolutional kernel can learn local patterns rather than relying on a manually selected scalar feature. The four labels are mutually exclusive in this classification task. The original 50-client, 70:30 split description belongs to an earlier design; the current implementation uses centralized training and the recording-level split above.

### 2.2 One-dimensional convolutional neural network

Neural networks are machine learning models inspired by interconnected neurons. At each layer, outputs from preceding layers are combined with learned weights and biases and transformed by an activation function. The following original diagram illustrates a convolutional neuron at layer l, with a preceding feature-map length of 22 (not necessarily 22 independent input channels), convolution, activation and subsampling.

![Convolutional neuron diagram](./page_06_figure_14.png)

*Figure 3. Convolutional neuron illustration retained from the original report (p. 6);

Unlike other artificial neural networks, CNNs have convolutional layers with kernels that slide across the input. I used a CNN because these kernels detect localized patterns in vibration signals. The output feature map is

$$
z_j^{(l)}=f\left(\sum_i w_{ji}^{(l)}*z_i^{(l-1)}+b_j^{(l)}\right),\qquad f(a)=\max(0,a).
$$

Here $*$ denotes convolution, $w$ the kernel weights, $b$ the bias and $f$ the ReLU activation. Max pooling reduces the temporal dimension. The resulting features are flattened and passed through a dense layer before classification.
![Proposed 1D CNN architecture](./page_11_figure_06.png)

*Figure 4. Proposed 1D-CNN architecture (original p. 11).*

| Layer | Output shape (channels × length) | Kernel |
|---|---|---|
| Input | 1 × 1024 | — |
| Conv1D + ReLU | 64 × 1024 | 16 |
| MaxPool | 64 × 512 | 2 |
| Conv1D + ReLU | 128 × 512 | 8 |
| MaxPool | 128 × 256 | 2 |
| Conv1D + ReLU | 256 × 256 | 4 |
| MaxPool | 256 × 128 | 2 |
| Flatten | 32768 | — |
| Dense + ReLU | 128 | — |
| Output logits | 4 | — |

The submitted code uses same padding, SGD with learning rate 0.01, batch size 16 and 20 epochs. Softmax is applied to logits for probability evaluation; PyTorch cross-entropy operates directly on logits for numerical stability. For class label $y$, the sample loss is $L=-\log p_y$.

The convolution operation uses shared weights at different temporal positions. For output channel $j$ and temporal position $q$, the preactivation can be written as

$$
a_{j,q}=b_j+\sum_i\sum_{r=0}^{k-1}w_{ji,r}x_{i,q+r}.
$$

Padding determines the boundary indices. ReLU introduces nonlinearity, while max pooling selects the largest activation in each local pooling window. The output probabilities and empirical cross-entropy are

$$
p_c=\frac{\exp(a_c)}{\sum_{r=1}^{4}\exp(a_r)},\qquad R=-\frac{1}{N}\sum_{i=1}^{N}\log p_{i,y_i}.
$$

The predicted class is the index of the maximum logit. During training, backpropagation applies the chain rule through the dense, pooling and convolutional operations. SGD updates all trainable layers; restricting attribution to the final layer does not freeze the preceding layers during training.

### 2.3 TracInCP derivation and implementation

For a single-example SGD update,

```math
\theta_{t+1}=\theta_t-\eta_t\nabla_{\theta}L(z_i,\theta_t)
```

A first-order Taylor expansion of test loss around the current parameters gives:

```math
L(z_{\mathrm{test}},\theta_{t+1})\approx L(z_{\mathrm{test}},\theta_t)+\nabla_{\theta}L(z_{\mathrm{test}},\theta_t)^T(\theta_{t+1}-\theta_t)
```

Substitution yields the estimated reduction in test loss:

```math
L(z_{\mathrm{test}},\theta_t)-L(z_{\mathrm{test}},\theta_{t+1})\approx\eta_t\nabla_{\theta}L(z_{\mathrm{test}},\theta_t)^T\nabla_{\theta}L(z_i,\theta_t)
```

For minibatch SGD, the update uses the mean of the individual gradients; the checkpoint score is a proxy rather than an exact sum of individual updates. The implementation saves the initial parameters and parameters after each epoch (21 states for 20 epochs). The checkpoint approximation is

$$
S_{ij}=\sum_{k=1}^{K}\eta_k(g_i^{(k)})^Tg_j^{(k)}.
$$

The dot product equals the product of gradient norms and the cosine of their angle. Acute angles indicate positive alignment, obtuse angles indicate negative alignment, and orthogonal gradients indicate zero alignment. A near-zero aggregate can also arise from cancellation across checkpoints.

To reduce computational cost, the submitted code restricts attribution to the final dense layer. Let the penultimate feature representation be:

```math
h\in\mathbb{R}^{128}
```

The four output logits are calculated as:

```math
a=Wh+b
```

The predicted class probabilities are obtained using the Softmax function:

```math
p=\mathrm{softmax}(a)
```

For each output class, the Softmax probability is calculated as:

```math
p_c=\frac{e^{a_c}}{\sum_{j=1}^{4}e^{a_j}}
```
Flattening and concatenating these gradients gives a 516-dimensional vector. At each checkpoint the code forms training and query gradient matrices $G_k\in\mathbb R^{N\times516}$ and $Q_k\in\mathbb R^{M\times516}$ and computes $S=\sum_k\eta_k G_kQ_k^T$. This vectorized operation costs approximately $O(KNMd)$ for the dot products, where $d=516$, excluding feature extraction. The code stores per-checkpoint matrices, requiring $O(KNM)$ score storage. Sorting each column identifies proponents and opponents.

### 2.4 Research extension 1: Checkpoint sensitivity and removal validation (main extension)

My extension investigates whether a reduced set of checkpoints preserves useful training-example rankings and predicts the effect of removing examples in a time-series CNN. The submitted code compares the final checkpoint alone, five evenly spaced checkpoints, ten evenly spaced checkpoints and all checkpoints. For a subset $C$ of size $m$, the score is rescaled by $K/m$ to make magnitudes more comparable; this positive factor does not change rankings or correlations.

For each selected training sample, retrain from the same initialization and deterministic epoch permutations, omitting that sample from its original minibatch. Measure

$$
\Delta L_{ij}=L(z_j,\hat\theta_{-i})-L(z_j,\hat\theta).
$$

Positive TracIn scores predict positive removal loss changes. The code selects extremes of mean influence across queries plus random controls. It uses three test windows per class and compares Pearson correlation (linear agreement), Spearman correlation (rank agreement), and sign agreement for the full score. Checkpoint subsets are evaluated against the same removal outcomes and the full ranking. Runtime is the sum of measured checkpoint scoring times, not total training or retraining time. This isolates the cost of attribution from the cost of obtaining validation targets. The experiment is an empirical extension, not a claim of a new general influence algorithm.

### 2.5 Research extension 2: Class-conditioned influence

The second research extension investigates whether the influence of individual training samples on the predictions generated by the 1D-CNN is dependent on their respective class labels. While the original TracIn methodology focuses on estimating the influence of individual training examples on selected test predictions, I wanted to extend this approach to investigate the collective influence of training samples belonging to a particular classification category. Specifically, I wanted to determine whether training samples belonging to the same class as a test sample consistently exhibit positive influence and whether samples belonging to different classes exhibit negative influence.

The hypothesis behind this extension is that training samples belonging to the same class may produce similarly oriented loss gradients within the parameter space of the neural network. Consequently, the gradient descent updates associated with these training samples may contribute towards minimizing the loss associated with test samples belonging to the same class. However, training samples belonging to different classes may produce conflicting gradient directions, potentially increasing the loss associated with a particular test sample.

Following the computation of the TracInCP influence scores, a two-dimensional influence matrix S is constructed:

```math
S\in\mathbb{R}^{N\times M}
```

Where N represents the total number of training samples and M represents the number of selected testing samples. Each element of the matrix is obtained using:

```math
S_{ij}=\sum_{k=1}^{K}\eta_k(g_i^{(k)})^Tg_j^{(k)}
```

The rows of the matrix represent individual training samples, while the columns represent selected testing samples. Each element therefore quantifies the estimated contribution of a particular training sample towards reducing or increasing the loss associated with a particular test prediction.

To extend this analysis beyond individual samples, the training and testing samples are grouped according to their respective class labels. The resulting influence scores are aggregated into a four-by-four class-conditioned influence matrix corresponding to the four bearing conditions: normal, ball fault, inner-race fault and outer-race fault.

Let T_b represent the set of training samples belonging to class b and Q_a represent the set of test samples belonging to class a. The mean class-conditioned influence is calculated as:

```math
C_{ab}=\frac{1}{|T_b||Q_a|}\sum_{i\in T_b}\sum_{j\in Q_a}S_{ij}
```

The normalization by the number of training and testing samples prevents classes containing larger numbers of samples from automatically producing larger aggregate influence scores.

The diagonal elements of the resulting matrix represent the average influence of training samples on test samples belonging to the same class. The off-diagonal elements represent the average influence between different classification categories.

From a computational perspective, this extension investigates gradient alignment and gradient interference within a supervised multiclass learning problem. At each checkpoint, the gradient of the cross-entropy loss with respect to the final weight matrix can be expressed as:

```math
\nabla_W L_i=(p_i-e_{y_i})h_i^T
```

Where:

- p_i represents the predicted probability vector.
- e represents the one-hot encoded class label.
- h_i represents the 128-dimensional feature representation extracted by the preceding layers.
- W represents the weight matrix of the final classification layer.

Defining the classification residual as:

```math
r_i=p_i-e_{y_i}
```

The inner product between two final-layer gradient vectors, including the bias gradients, can be expressed as:

```math
g_i^Tg_j=(r_i^Tr_j)(h_i^Th_j+1)
```

This expression is particularly important because it demonstrates that the influence score is dependent on two computational quantities: the alignment of the classification residuals and the similarity of the learned feature representations.

Training samples belonging to the same class may exhibit positively aligned residual vectors, whereas samples belonging to different classes may exhibit conflicting residual directions. However, class membership alone does not determine influence because the magnitude of the residuals and the similarity of the learned feature representations also contribute to the final score.

The resulting class-conditioned influence matrix is visualized using a heatmap to investigate the distribution of positive and negative influence across the four classification categories. Positive diagonal elements would support the hypothesis that training samples generally contribute towards minimizing the loss associated with test samples belonging to the same class. Negative off-diagonal elements would indicate potential gradient interference between different classes.

This extension provides an additional level of interpretability beyond the conventional confusion matrix. While a confusion matrix evaluates the relationship between predicted and actual class labels, the class-conditioned influence matrix investigates the relationship between training class membership and the optimization of individual test predictions.

The individual influence rankings are also retained because averaging influence scores across an entire class may conceal substantial variation between individual training samples. For example, a class may exhibit a positive average influence while still containing individual samples with strongly negative influence scores.

The objective of this research extension is therefore to investigate whether the internal learning behavior of the 1D-CNN can be interpreted through class-dependent gradient interactions rather than exclusively through its final classification accuracy.

### 2.6 Additional investigation: Label corruption

The third investigation explores the potential application of TracIn in identifying incorrectly labeled training samples within a supervised machine learning dataset. Supervised neural networks rely on the relationship between the input features and their corresponding ground-truth labels during optimization. Consequently, incorrectly labeled training samples introduce inconsistencies into the learning objective and may negatively affect the ability of the model to generalize to previously unseen data.

I wanted to investigate whether the gradient information extracted during the implementation of TracIn could be utilized not only to explain individual test predictions but also to identify potentially problematic training samples. This investigation extends the application of influence estimation from model interpretability to training dataset quality assessment.

To evaluate this hypothesis, an artificial label corruption experiment is implemented. Approximately 5% of the training samples are randomly selected, and their original class labels are replaced with randomly selected incorrect class labels. The original vibration measurements remain unchanged, ensuring that the introduced inconsistency exists between the input features and the assigned classification targets rather than within the input data itself.

For a training dataset consisting of N samples, the number of corrupted samples is determined approximately as:

```math
N_c=0.05N
```

The indices of the intentionally corrupted training samples are retained as ground-truth information for evaluating the detection capability of the influence estimation method. The validation and testing datasets remain unchanged to ensure that the introduced label corruption is restricted to the training process.

The 1D-CNN is subsequently retrained using the modified training dataset, and model checkpoints are extracted throughout the optimization process. Unlike the preceding experiments, which investigate the influence of an individual training sample on a separate test sample, this investigation evaluates the influence of a training sample on itself. This quantity is referred to as self-influence.

The TracInCP self-influence score is calculated using:

```math
S_{ii}=\sum_{k=1}^{K}\eta_k(g_i^{(k)})^Tg_i^{(k)}
```

Since the inner product of a vector with itself is equivalent to its squared Euclidean norm, the expression can be simplified to:

```math
S_{ii}=\sum_{k=1}^{K}\eta_k\|g_i^{(k)}\|_2^2
```

Unlike the influence between two different samples, self-influence is always nonnegative when the learning rates are nonnegative. Its magnitude represents the accumulated learning-rate-weighted squared gradient norm associated with an individual training sample throughout the selected model checkpoints.

The computational reasoning behind this experiment is that incorrectly labeled samples may generate relatively large loss gradients because their assigned class labels are inconsistent with the feature representations learned from correctly labeled samples.

For a neural network utilizing Softmax activation and cross-entropy loss, the individual training loss is expressed as:

```math
L_i=-\log(p_{i,y_i})
```

The gradient of the loss with respect to the output logits is:

```math
\nabla_{a_i}L_i=p_i-e_{y_i}
```

If the neural network assigns a high probability to the actual class of a corrupted training sample but the sample has been assigned a different class label, the resulting classification residual may have a relatively large magnitude.

Using the analytical final-layer gradient formulation introduced in Section 2.5, the squared gradient norm, including both weight and bias parameters, can be expressed as:

```math
\|g_i\|_2^2=\|p_i-e_{y_i}\|_2^2(\|h_i\|_2^2+1)
```

Substituting this expression into the self-influence equation gives:

```math
S_{ii}=\sum_{k=1}^{K}\eta_k\|p_i^{(k)}-e_{y_i}\|_2^2(\|h_i^{(k)}\|_2^2+1)
```

This mathematical relationship demonstrates that self-influence is dependent on both the classification residual and the magnitude of the learned feature representation. Consequently, training samples that consistently generate large residuals during optimization may accumulate relatively high self-influence scores.

Following the computation of the self-influence scores, the training samples are sorted in descending order. The samples with the largest self-influence scores are identified as candidates for potential label corruption.

The detection capability of this method is evaluated by comparing the highest-ranked samples against the stored indices of the intentionally corrupted training samples. The number of selected candidates is set equal to the number of intentionally corrupted samples.

The precision of the detection method is calculated as:

```math
\mathrm{Precision}=\frac{TP}{TP+FP}
```

The recall is calculated as:

```math
\mathrm{Recall}=\frac{TP}{TP+FN}
```

Where:

- TP represents incorrectly labeled samples successfully identified by TracIn.
- FP represents correctly labeled samples incorrectly identified as corrupted.
- FN represents incorrectly labeled samples that were not identified.

Average precision is also utilized to evaluate the quality of the complete self-influence ranking rather than relying exclusively on a single selection threshold.

```math
AP=\sum_{n}(R_n-R_{n-1})P_n
```

Where P_n and R_n represent precision and recall at successive ranking thresholds.

To establish a baseline, the performance of self-influence-based detection is compared against randomly selecting training samples. Since approximately 5% of the training dataset is intentionally corrupted, random selection is expected to produce a precision of approximately 5%. If the number of selected samples equals the number of corrupted samples, the expected random recall is also approximately 5%.

The research hypothesis is that ranking samples according to their self-influence scores will identify a greater proportion of corrupted training samples than random selection. However, a large self-influence score does not necessarily indicate that a training sample has been incorrectly labeled. Correctly labeled samples that are difficult to classify, contain unusual feature representations or lie near the decision boundary may also generate large gradients.

Additionally, sufficiently expressive neural networks may eventually memorize incorrectly labeled samples, resulting in smaller loss gradients during later stages of training. This introduces another motivation for extracting checkpoints throughout the optimization trajectory rather than exclusively utilizing the final trained model.

This investigation therefore evaluates whether the accumulated gradient information obtained through TracIn provides a meaningful indicator of training data inconsistencies. If successful, this approach could support the identification of potentially problematic training samples before further model optimization or dataset refinement.

The label corruption experiment is implemented as an additional computational investigation. However, its numerical results have not yet been documented in this report. Therefore, the effectiveness of self-influence-based label corruption detection remains an experimental hypothesis rather than a demonstrated conclusion.


### 2.7 Original methodology: computational workflow

The twelve steps of my original methodology are consolidated here as an explicit algorithm, preserving the progression from data acquisition to validation.

1. Download CWRU MATLAB vibration recordings.
2. Extract the drive-end acceleration channel.
3. Segment, standardize and label the vibration windows.
4. Partition recordings into centralized training, validation and testing sets.
5. Train the 1D-CNN to classify the four conditions.
6. Save parameter checkpoints and learning rates along the SGD trajectory.
7. Evaluate individual training and test losses and obtain their gradients at each checkpoint (the submitted implementation uses analytical final-layer gradients).
8. Apply the first-order Taylor approximation to derive the estimated test-loss reduction.
9. Accumulate learning-rate-weighted gradient inner products across checkpoints.
10. Construct the training-by-test influence matrix.
11. Sort each query's influence scores to identify proponents and opponents.
12. Retrain after selected sample removals and evaluate agreement with observed loss changes.

#### 2.7.1 Computational Implementation of the Proposed Methodology

The computational methodology developed for this research consists of two fundamental learning problems. The first involves supervised learning, where the objective is to approximate a nonlinear mapping between the input vibration signals and their corresponding bearing fault classes. The second involves training data attribution, where the objective is to quantify the contribution of individual training samples to the predictions generated by the trained neural network.

The second problem is the primary focus of this research because the predictive capability of a neural network does not necessarily provide information regarding the internal learning mechanisms responsible for its predictions.

##### A. Data representation and tensor construction

The original vibration recordings obtained from the CWRU dataset are stored as MATLAB files. Using Python, the individual vibration measurements are extracted and represented as numerical arrays. Each continuous vibration recording is subsequently divided into nonoverlapping sequences consisting of 1024 consecutive measurements.

The input dataset is represented as a three-dimensional tensor:

```math
X\in\mathbb{R}^{N\times1\times1024}
```

Where N represents the total number of samples, 1 represents the number of input channels, and 1024 represents the temporal dimension of each sample.

The corresponding classification targets are represented as an integer-valued vector:

```math
y\in\{0,1,2,3\}^{N}
```

The four integers correspond to normal, ball fault, inner-race fault and outer-race fault conditions.

The numerical inputs are standardized using the mean and standard deviation calculated from the training dataset:

```math
x_i^{\prime}=\frac{x_i-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}
```

The same normalization parameters are applied to the validation and testing datasets. This prevents information from the testing dataset from being incorporated into the training process through preprocessing.

An important consideration in the implementation is the preservation of individual training sample indices. Unlike conventional classification problems, where the identity of individual samples may become irrelevant following training, TracIn requires the association between each sample, its class label and its corresponding gradient to be maintained throughout the attribution process.

##### B. Construction of the neural network computational graph

The 1D-CNN is implemented using PyTorch, where the successive convolutional, activation, pooling and fully connected layers constitute a computational graph. Each operation within this graph transforms the input tensor into an intermediate representation.

The complete neural network can be represented as a composition of nonlinear functions:

```math
f_{\theta}(x)=f_L(f_{L-1}(\cdots f_2(f_1(x))))
```

Where each function represents an operation within the neural network and theta represents the collection of trainable weights and biases.

During forward propagation, the convolutional layers perform localized weighted summations across the temporal dimension of the input signals. The sharing of convolutional kernel parameters across different temporal positions reduces the number of independent parameters required to learn localized features.

The ReLU activation function introduces nonlinearity into the computational graph:

```math
f(a)=\max(0,a)
```

Without nonlinear activation functions, the composition of convolutional and fully connected linear transformations would be insufficient to represent complex nonlinear decision boundaries.

Max pooling reduces the dimensionality of the intermediate feature maps while retaining the largest activation within each pooling region. Following the convolutional feature extraction process, the flattened feature representation is passed through a fully connected layer consisting of 128 neurons.

The final classification layer maps this representation into four output logits:

```math
a=Wh+b
```

The dimensionality of the final classification parameters is:

```math
W\in\mathbb{R}^{4\times128}
```

```math
b\in\mathbb{R}^{4}
```

Consequently, the final classification layer contains 516 trainable parameters, consisting of 512 weights and four biases.

This final classification layer is particularly important to the implementation of TracIn because its gradients provide a computationally efficient representation of the relationship between the learned features and the classification objective.

##### C. Optimization through backpropagation and stochastic gradient descent

The learning objective of the neural network is formulated as an empirical risk minimization problem. The optimal model parameters are obtained by minimizing the average cross-entropy loss across the training dataset:

```math
\hat{\theta}=\arg\min_{\theta}\frac{1}{N}\sum_{i=1}^{N}L(z_i,\theta)
```

Where each training sample consists of an input vibration sequence and its corresponding classification target.

During each training iteration, forward propagation is performed on a minibatch of 16 training samples. The resulting logits are used to evaluate the cross-entropy loss. Backpropagation is subsequently performed to calculate the partial derivatives of the loss function with respect to the trainable parameters of the neural network.

The chain rule allows gradients to be propagated from the output layer towards the preceding layers of the computational graph. The gradient associated with an intermediate layer depends on both its local derivative and the gradients propagated from subsequent layers.

The minibatch gradient is calculated as:

```math
g_t=\frac{1}{|B_t|}\sum_{i\in B_t}\nabla_{\theta}L(z_i,\theta_t)
```

Where B_t represents the minibatch selected at training iteration t.

The stochastic gradient descent update is subsequently performed using:

```math
\theta_{t+1}=\theta_t-\eta_tg_t
```

A learning rate of 0.01 is utilized to control the magnitude of the parameter updates. The model is trained over 20 epochs, during which the parameter vectors are repeatedly updated to minimize the classification loss.

The optimization process generates a trajectory through a high-dimensional parameter space. Each point along this trajectory represents a different state of the neural network.

This optimization trajectory forms the computational foundation of TracIn because the contribution of a training sample is evaluated at multiple parameter states rather than exclusively at the final optimized parameters.

##### D. Model checkpoint extraction and parameter trajectory reconstruction

During conventional neural network training, the intermediate parameter states may be discarded once the subsequent gradient descent update has been performed. However, these intermediate states contain information regarding how the model learned its classification boundaries.

For the implementation of TracInCP, the initial model parameters and the parameters obtained after each training epoch are retained. This produces 21 available parameter states over the 20 training epochs.

The checkpoint sequence is represented as:

```math
\Theta=\{\theta_0,\theta_1,\ldots,\theta_{20}\}
```

Each checkpoint contains the weights and biases associated with the corresponding stage of model optimization.

Saving every individual SGD update would introduce substantial memory requirements because a deep neural network contains a large number of trainable parameters. Checkpoint-based attribution reduces this storage requirement by approximating the optimization trajectory using a finite subset of parameter states.

The number and distribution of these checkpoints therefore introduce a computational trade-off. Increasing the number of checkpoints provides additional information about the optimization trajectory but increases the number of forward passes and gradient computations required for attribution.

This observation motivates the first research extension, where different checkpoint configurations are evaluated to investigate whether computational cost can be reduced without substantially decreasing influence estimation reliability.

##### E. Analytical computation of individual sample gradients

A fundamental distinction between neural network training and TracIn attribution is the type of gradient required. During conventional minibatch training, the optimizer utilizes the average gradient across the samples within a minibatch. However, TracIn requires the gradient associated with each individual sample.

Computing a complete backward pass independently for every training and testing sample at every checkpoint would introduce considerable computational overhead.

To address this limitation, the implementation restricts influence estimation to the final classification layer and analytically computes its individual sample gradients.

For a selected sample, the final layer produces the logits:

```math
a_i=Wh_i+b
```

The predicted probability vector is obtained through the Softmax function:

```math
p_{i,c}=\frac{\exp(a_{i,c})}{\sum_{r=1}^{4}\exp(a_{i,r})}
```

The individual cross-entropy loss is:

```math
L_i=-\log(p_{i,y_i})
```

Differentiating the cross-entropy loss with respect to the output logits gives:

```math
\frac{\partial L_i}{\partial a_i}=p_i-e_{y_i}
```

Where e represents the one-hot encoded target vector.

Applying the chain rule to the final classification layer gives the gradient with respect to the weight matrix:

```math
\nabla_W L_i=(p_i-e_{y_i})h_i^T
```

The gradient with respect to the bias vector is:

```math
\nabla_b L_i=p_i-e_{y_i}
```

The weight gradient is flattened and concatenated with the bias gradient to construct a single gradient vector:

```math
g_i=
\begin{bmatrix}
\mathrm{vec}(\nabla_W L_i)\\
\nabla_b L_i
\end{bmatrix}
```

The resulting gradient vector belongs to a 516-dimensional parameter space:

```math
g_i\in\mathbb{R}^{516}
```

This analytical formulation eliminates the requirement to perform a separate full-network backward pass for every sample during attribution. Instead, the learned feature representations and predicted probabilities are extracted through forward propagation, after which the final-layer gradients are computed directly.

Although the preceding convolutional layers are optimized during training, their gradients are excluded from the influence calculation. Consequently, the implemented method represents a final-layer approximation of full-network TracIn.

##### F. Vectorized implementation of TracInCP

Following the extraction of individual sample gradients, the gradients are organized into two-dimensional matrices to enable efficient numerical computation.

For checkpoint k, the training gradient matrix is represented as:

```math
G_k\in\mathbb{R}^{N\times516}
```

The testing gradient matrix is represented as:

```math
Q_k\in\mathbb{R}^{M\times516}
```

Where N represents the number of training samples and M represents the number of selected test samples.

Each row of these matrices corresponds to the gradient vector associated with an individual sample.

Rather than implementing nested loops to calculate the dot product between every training and testing gradient vector, the influence calculation is vectorized using matrix multiplication:

```math
A_k=G_kQ_k^T
```

The resulting matrix has the dimensionality:

```math
A_k\in\mathbb{R}^{N\times M}
```

Each element represents the gradient inner product between a particular training sample and a selected testing sample at checkpoint k.

The final TracIn influence matrix is obtained by accumulating the learning-rate-weighted gradient products across all selected checkpoints:

```math
S=\sum_{k=1}^{K}\eta_kG_kQ_k^T
```

This formulation transforms the influence estimation problem into a sequence of matrix multiplication and accumulation operations.

The advantage of vectorization is that optimized numerical linear algebra routines can perform these operations more efficiently than individually evaluating every training and testing sample pair through Python loops.

The resulting matrix provides an attribution score for every combination of training sample and selected test prediction.

##### G. Computational complexity and memory requirements

The computational complexity of the gradient inner product calculations depends on the number of training samples, the number of selected testing samples, the number of checkpoints and the dimensionality of the gradient vectors.

For a single checkpoint, the multiplication of the training and testing gradient matrices requires approximately:

```math
O(NMd)
```

Where d represents the dimensionality of the individual gradient vectors.

Across K checkpoints, the total computational complexity of the matrix multiplication operations becomes:

```math
O(KNMd)
```

In the implemented final-layer approximation:

```math
d=516
```

For full-network TracIn, d would instead correspond to the total number of trainable parameters in the neural network.

The proposed CNN contains more than four million trainable parameters, primarily because the flattened convolutional representation is connected to a fully connected layer. Restricting the attribution calculation to 516 parameters therefore substantially reduces the dimensionality of the gradient representation.

The memory required to store the final influence matrix is:

```math
O(NM)
```

However, retaining the individual influence matrices associated with every checkpoint increases the score storage requirement to:

```math
O(KNM)
```

The gradient matrices themselves require additional memory proportional to:

```math
O((N+M)d)
```

These complexity estimates describe the attribution calculations and do not include the computational cost of forward propagation, original model training or leave-one-out retraining.

This computational analysis is relevant to the research extensions because increasing the number of checkpoints increases attribution cost approximately linearly, assuming the remaining experimental parameters are held constant.

##### H. Influence ranking and training data attribution

Following the construction of the influence matrix, the individual columns are extracted to investigate the training data responsible for a particular test prediction.

For test sample j, its corresponding influence vector is:

```math
s_j=S_{:,j}
```

The vector contains the estimated influence of every training sample on the loss associated with that test sample.

The influence scores are sorted in descending order to identify the most influential proponents and in ascending order to identify the most influential opponents.

Proponents are training samples whose gradient directions are estimated to contribute towards reducing the test loss. Opponents are training samples whose gradient directions are estimated to increase the test loss.

Sorting N influence scores for a single test prediction has a computational complexity of approximately:

```math
O(N\log N)
```

Across M selected test predictions, the corresponding sorting complexity becomes:

```math
O(MN\log N)
```

The original training sample indices are retained during sorting, allowing the ranked influence scores to be associated with the corresponding vibration signals and classification labels.

This process establishes a relationship between the numerical influence estimates and the original training dataset.

Unlike conventional feature attribution, which investigates the importance of individual input measurements, this implementation investigates the importance of entire training examples to the behavior of the trained model.

##### I. Counterfactual validation through sample removal

The influence scores calculated using TracIn represent mathematical approximations rather than directly observed changes in model behavior. Consequently, an additional computational experiment is required to investigate the reliability of these approximations.

Selected training samples are removed from the original training dataset, and the neural network is retrained using the remaining samples.

To reduce experimental variability, the retraining procedure utilizes the same initial model parameters and deterministic training permutations, with the selected training sample omitted from its corresponding minibatch.

The original model is represented as:

```math
\hat{\theta}
```

The model obtained following the removal of training sample i is represented as:

```math
\hat{\theta}_{-i}
```

The observed change in test loss is calculated using:

```math
\Delta L_{ij}=L(z_j,\hat{\theta}_{-i})-L(z_j,\hat{\theta})
```

A positive change in test loss indicates that removing the training sample negatively affected the selected test prediction. This would be consistent with a positive TracIn influence score.

Conversely, a negative change in test loss indicates that removing the training sample improved the loss associated with the selected test prediction. This would be consistent with a negative TracIn influence score.

The observed removal-induced changes are compared with the estimated influence scores using Pearson correlation, Spearman rank correlation and sign agreement.

This validation is particularly important because the removal of a training sample may alter subsequent gradient descent updates throughout the optimization process. TracIn estimates local first-order contributions along the original optimization trajectory, whereas retraining produces a modified optimization trajectory.

Consequently, perfect agreement between estimated influence and observed removal effects is not theoretically guaranteed.

The objective of this validation experiment is therefore to investigate the extent to which the computationally efficient TracIn approximation preserves useful information about the actual dependence of neural network predictions on individual training samples.

##### J. Integration of the research extensions

The computational methodology described above provides a common framework for implementing the research extensions proposed in this study.

The checkpoint sensitivity extension modifies the number of parameter states included in the influence accumulation process and evaluates the resulting trade-off between computational runtime and influence estimation reliability.

The class-conditioned influence extension aggregates individual training-to-testing influence scores according to their classification labels. This provides a higher-level representation of gradient alignment and interference between the four classification categories.

The label corruption investigation modifies a controlled subset of training targets and evaluates whether accumulated individual gradient magnitudes can identify potentially inconsistent training samples.

Although these investigations utilize the same underlying neural network architecture, they examine different computational properties of gradient-based training data attribution.

The overall objective is not exclusively to develop an accurate bearing fault classification model, but to investigate the reliability, scalability and interpretability of gradient-based influence estimation within a nonlinear supervised learning system.
### 2.8 Evaluation metrics and numerical reliability

For matched influence estimates $s_i$ and observed removal effects $d_i$, Pearson correlation is

$$
r=\frac{\sum_i(s_i-\bar{s})(d_i-\bar{d})}{\sqrt{\sum_i(s_i-\bar{s})^2\sum_i(d_i-\bar{d})^2}}.
$$

Spearman correlation applies the same calculation to the ranks, using average ranks for ties. Pearson evaluates linear agreement, whereas Spearman evaluates ordering even when the score scale is not calibrated. Sign agreement measures the fraction of pairs with matching signs. A constant score vector makes correlation undefined, not zero evidence of reliability. Runtime should be interpreted separately from the cost of obtaining removal targets through retraining.

---

## 3. Results, Analysis and Discussion

The following figures are retained from my original report. Values are readings from those figures, not a newly executed experiment. The submitted script implements the stated experiments, but the original figure provenance and exact run configuration have not been established. Consequently, these figures should not be treated as verified reproductions of the submitted code until a fresh CWRU run is completed.

### 3.1 Classification performance and convergence

![Training and validation accuracy](./page_15_figure_00.png)

*Figure 5. Original training and validation accuracy (p. 15).*

Training and validation accuracy started near 50%, fluctuated during early optimization and reached approximately 100% at epoch 12. Both dropped near 84–85% at epoch 13 before returning to approximately 100% from epoch 14 onward. Accuracy is a discrete measure; stabilization does not imply that cross-entropy gradients vanish. Early checkpoints may capture large changes in decision boundaries, while later checkpoints may capture confidence refinement. The graph does not establish held-out test accuracy or absence of leakage.

### 3.2 Influence distribution and class-conditioned analysis
![TracIn influence score distribution](./page_14_figure_00.png)

*Figure 6. Original influence score distribution (p. 14).*

The histogram is concentrated near zero, with a peak of approximately 430 observations and scores spanning roughly -1.5 to 3.0. A small aggregate may indicate weak gradients, near-orthogonal gradients or cancellation across checkpoints. A long positive tail indicates that some examples have substantially larger positive scores than most others. This motivates ranking examples rather than assuming equal relevance to a query.

![Class to class influence heatmap](./page_14_figure_01.png)

*Figure 7. Original class-conditioned influence heatmap (p. 14).*

Assuming the columns follow the row class order, the fault-class diagonal is strongly positive and the off-diagonal fault-class cells are generally negative. Inner-race has the strongest positive diagonal. The normal class has relatively weak scores. In the final-layer formulation, the gradient inner product decomposes into $(p_i-e_{y_i})^T(p_j-e_{y_j})(h_i^Th_j+1)$. Thus both representation similarity and class-dependent prediction residuals affect the score. For distinct classes the residual vectors can oppose one another, while same-class residuals can align. The heatmap is consistent with this mechanism but does not establish causality or prove that class membership alone determines influence.

### 3.3 Removal validation and approximation errors

![TracIn influence versus actual removal loss](./page_15_figure_01.png)

*Figure 8. Original TracIn versus removal loss change (p. 15).*

The scatter plot shows several points with scores near 3 and observed loss increases of approximately 0.055–0.076. However, some positive scores near 1.4–1.7 correspond to loss decreases as large as approximately -0.042. This demonstrates imperfect directional agreement. TracIn approximates local first-order changes along the original trajectory; removal changes subsequent gradients and may redirect optimization. Final-layer restriction also omits changes to convolutional features. These limitations can explain discrepancies, but the figure alone cannot isolate their relative contributions.

| Observation | Approximate value from original figures |
|---|---|
| Final plotted training/validation accuracy | 100% |
| Highest histogram bin | 430 |
| Influence score range | -1.5 to 3.0 |
| Largest visible removal loss increase | 0.076 |
| Largest visible removal loss decrease | -0.042 |

### 3.4 Checkpoint sensitivity (main extension)

The checkpoint ablation is implemented in the submitted code. Its quantitative results must be obtained from `checkpoint_summary.csv` after running the CWRU experiment. No measured Pearson, Spearman or runtime values for individual checkpoint configurations were included in the original report. Therefore, the hypothesis that fewer checkpoints preserve attribution reliability remains unverified. A useful result would be a reduction in scoring time without substantial degradation in removal correlation. A high correlation with the full checkpoint ranking alone would not establish agreement with actual removal effects.

### 3.5 Input-space comparison and ROC analysis

![Test sample and training sample 97 waveforms](./page_16_figure_00.png)

*Figure 9. Original test and training sample 97 waveforms (p. 16).*

The test waveform and training sample 97 exhibit oscillatory similarities and differences in the timing of peaks. Convolutional filters can respond to localized patterns at different temporal positions. However, input similarity does not imply gradient alignment, which also depends on prediction residuals and the learned representation. The score and rank of sample 97 were not supplied.

![Receiver operating characteristic curves](./page_16_figure_01.png)

*Figure 10. Original ROC curves (p. 16).*

| Class | AUC shown in original figure |
|---|---:|
| Normal | 0.843 |
| Ball | 1.000 |
| Inner race | 0.822 |
| Outer race | 0.819 |
| Macro-average | 0.871 |

The original ROC figure shows strongest discrimination for ball faults. Its score source (classifier probabilities or influence scores) was not documented, so it cannot be interpreted conclusively as classification performance or attribution performance. The submitted script does not currently reproduce this ROC or waveform plot.

### 3.6 Computational interpretation of the original results

The accuracy graph (original p. 15) shows why attribution cannot be reduced to final classification accuracy. Even after the predicted class becomes correct, the softmax residual can remain nonzero. As confidence approaches one for the correct class, the residual shrinks, potentially making final-checkpoint attribution less informative than gradients from earlier stages. Conversely, early checkpoints may reflect poorly learned representations. This is the motivation for the checkpoint ablation, not proof of its outcome.

The class-conditioned heatmap (original p. 14) can be explained through the final-layer gradient factorization. Let $r_i=p_i-e_{y_i}$. Then

$$
\langle g_i,g_j\rangle=(r_i^Tr_j)(h_i^Th_j+1).
$$

For same-class samples, residual vectors have compatible signs, so their dot product is nonnegative. The penultimate ReLU features are nonnegative as well. For different classes, residual vectors can oppose each other, although negative alignment is not guaranteed. The strongest inner-race diagonal in the original heatmap may therefore reflect larger residual norms, more similar learned representations, or both. The heatmap does not establish which explanation dominates. The normal class's weak influence could arise from small residuals rather than lack of useful information.

The removal scatter plot (original p. 15) is particularly important because it evaluates an observable counterfactual rather than just visual plausibility. The first-order Taylor approximation omits curvature terms of order $\|\Delta\theta\|^2$ when the loss is locally smooth. Moreover, removing an example alters later optimization updates, not just the step in which that example appeared. The discrepancy between a positive estimated influence and a negative observed loss change is therefore evidence of approximation error, not necessarily an implementation failure. Repeated seeds and comparison with full-network gradients would help distinguish these explanations.

The waveform comparison (original p. 16) demonstrates another distinction: pointwise input similarity is not equivalent to similarity of gradients. Two phase-shifted signals can activate similar filters while producing different logits and residuals. Conversely, similar waveforms can have opposing gradient directions if their labels differ. An input-space cosine baseline could test whether TracIn adds information beyond waveform similarity, but this comparison is not reported as completed.

| Research investigation | Evidence available | Conclusion supported |
|---|---|---|
| CNN convergence | Original accuracy plot | Training and validation predictions stabilize |
| Class-conditioned attribution | Original heatmap and histogram | Nonuniform, class-dependent estimated influence |
| Removal validation | Original scatter plot | Partial agreement, with directional errors |
| Checkpoint ablation | Implemented; numerical table unavailable | No quantitative conclusion yet |
| Label corruption | Implemented; numerical table unavailable | No detection performance claim yet |

### 3.7 Conclusions and limitations

The original figures suggest that TracIn can identify examples associated with large changes in test loss, but also reveal sign disagreements. The main extension provides a framework for evaluating checkpoint selection against retraining rather than assuming that more checkpoints necessarily improve reliability. A fresh run is needed to establish the numerical outcome of this extension and the label corruption experiment. The classical influence method is discussed theoretically but is not implemented in the submitted script; no empirical superiority claim is made. Future work should compare full-network and final-layer attribution, repeat removal experiments across random seeds and investigate the sensitivity to checkpoint placement.

---

## 4. Bibliography

1. Zhang, J., Cooper, C., & Gao, R. X. (2022). *Federated Learning for Privacy-Preserving Collaboration in Smart Manufacturing*. GCSM 2022 paper supplied for this project.
2. Koh, P. W., & Liang, P. (2017). [Understanding Black-box Predictions via Influence Functions](https://proceedings.mlr.press/v70/koh17a.html). ICML, PMLR 70, 1885–1894.
3. Pruthi, G., Liu, F., Kale, S., & Sundararajan, M. (2020). [Estimating Training Data Influence by Tracing Gradient Descent](https://arxiv.org/abs/2002.08484). NeurIPS.
4. Case Western Reserve University. [Bearing Data Center](https://engineering.case.edu/bearingdatacenter/).
5. Software: [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [Matplotlib](https://matplotlib.org/). No external repository code was identified in the supplied script; disclose any additional code sources used independently.
6. ChatGPT was used to help with formating equations for this md file since I had errrors
7. Wang and Ge (2026). Waveform reference cited in the original report; full bibliographic details and figure provenance require confirmation.
