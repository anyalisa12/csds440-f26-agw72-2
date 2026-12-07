how does the server calculate the global average

One commonly used algorithm is Federated Averaging, also known as FedAvg.
\[
w^{t+1}=\sum_{k=1}^{K}\frac{n_k}{N}w_k^{t+1}
\]
Where:
- \(K\) is the number of participating clients.
- \(n_k\) is the number of training samples belonging to client \(k\).
- \(N\) is the total number of participating training samples.
- \(w_k\) represents the locally trained model parameters.
- \(w\) represents the global model parameters.
The server calculates a weighted average of the local model parameters rather than averaging the raw sensor data.

why is this useful in manufacturing

Different machines may experience different operating conditions and failure mechanisms. A single machine might not experience enough failures to develop a reliable predictive maintenance model.

Federated learning allows machines to benefit from distributed knowledge while keeping their raw operational data local.

This could also allow different manufacturing companies to collaborate without directly sharing proprietary production data.

is federated learning a type of black box prediction

Not exactly. Federated learning is a distributed machine learning training framework.

The CNN used within the federated learning framework can be considered a black-box model because its internal decision-making process is difficult to interpret.

You could combine federated learning with explainability techniques to investigate how the distributed training data influences global model predictions.

can i use the cwru bearing data to simulate something similar to the AGV paper

Yes. You could use the CWRU bearing dataset to simulate multiple industrial machines participating in federated learning.

Each simulated client would receive a subset of the bearing vibration data and train its own CNN.

Your classification outputs could be:
Bearing condition	Label
Normal	0
Ball fault	1
Inner race fault	2
Outer race fault	3
However, these would be simulated clients rather than actual AGVs.

how do i divide my vibration data into training samples

You can divide the continuous vibration measurements into smaller windows.

For example:
WINDOW_SIZE = 800STEP_SIZE = 800
Each training sample contains 800 consecutive vibration measurements. Since the step size equals the window size, the windows do not overlap.

why would i use 800

A window size of 800 provides a fixed-length input for the CNN while retaining some temporal information about the vibration signal.

At a sampling frequency of 12,000 Hz:
\[
t=\frac{800}{12000}=0.0667\text{ s}
\]
Each window represents approximately 66.7 milliseconds of bearing vibration.

You should experiment with different window sizes to determine which captures the fault characteristics most effectively.

can i simulate 50 clients

Yes. You can divide your training dataset into 50 subsets.
NUM_CLIENTS = 50client_data = np.array_split(    X_train, NUM_CLIENTS)client_labels = np.array_split(    y_train, NUM_CLIENTS)
Make sure that the training samples and corresponding labels remain aligned.

You should also separate training and testing recordings before creating windows where possible to prevent data leakage.

what does the number of rounds mean in federated learning

A communication round consists of the following process:
1. The server distributes the global model.
2. Each participating client trains its local model.
3. Clients send their updated model parameters.
4. The server aggregates the parameters.
5. The global model is updated.
Setting ROUNDS = 20 means repeating this process 20 times.

what is the difference between rounds and epochs

A round represents one complete communication and aggregation cycle between the server and participating clients.

An epoch represents one complete pass through a client's local training dataset.
ROUNDS = 20LOCAL_EPOCHS = 1
This means that each participating client trains for one local epoch during each communication round.

what would my cnn architecture look like

You could start with a relatively simple one-dimensional CNN.
def build_model():    model = Sequential([        Conv1D(32, 3, activation='relu',               input_shape=(800, 1)),        BatchNormalization(),        MaxPooling1D(2),        Conv1D(64, 3, activation='relu'),        BatchNormalization(),        MaxPooling1D(2),        Flatten(),        Dense(128, activation='relu'),        Dropout(0.5),        Dense(4, activation='softmax')    ])    model.compile(        optimizer=tf.keras.optimizers.SGD(            learning_rate=0.01        ),        loss='sparse_categorical_crossentropy',        metrics=['accuracy']    )    return model
Each client would use the same architecture so that the corresponding model parameters can be aggregated.

i am still confused about batch normalization what exactly does it do

Batch normalization normalizes intermediate activations within a neural network using statistics calculated from a training batch.
\[
\hat{x}_i=\frac{x_i-\mu_B}
{\sqrt{\sigma_B^2+\epsilon}}
\]
The normalized values are then scaled and shifted:
\[
y_i=\gamma\hat{x}_i+\beta
\]
Where \(\gamma\) and \(\beta\) are learnable parameters.

This can improve training stability and help the network converge.

why is that important for vibration data

Vibration signals may have different amplitudes depending on machine speed, loading conditions and fault severity.

Batch normalization can help stabilize the intermediate feature distributions during training.

However, vibration amplitude can itself contain important information about bearing health, so normalization should be applied carefully.

would batch normalization be a problem in federated learning since each client has different data

Potentially, yes. Each client may have different vibration distributions, meaning that the batch normalization statistics could differ significantly between clients.

Simply averaging these statistics may reduce global model performance.

An alternative approach is FedBN, which keeps batch normalization parameters and statistics local while aggregating other model parameters.

why should i use a learning rate of 0.01

A learning rate controls how much the model parameters change during each optimization step.
\[
w_{\text{new}}=w_{\text{old}}-\eta\nabla_wL
\]
Using a learning rate of 0.01 with stochastic gradient descent is a reasonable starting point. However, you should monitor convergence and adjust it if the training loss oscillates or decreases too slowly.

how do i know if federated learning is actually improving my predictions

You should compare three different approaches using a consistent testing dataset:
Model	Purpose
Local CNN	Establish individual client performance
Centralized CNN	Establish performance with pooled training data
Federated CNN	Evaluate collaborative learning without pooling raw data
You could compare accuracy, precision, recall, F1-score and confusion matrices.

You could also plot global model accuracy against the number of communication rounds.

can you give me papers to read to understand federated averaging and batch normalization

These three papers would provide a useful theoretical foundation:
1. McMahan et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data.
   
   PDF – Federated Averaging
2. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.
   
   PDF – Batch Normalization
3. Li et al. (2021). FedBN: Federated Learning on Non-IID Features via Local Batch Normalization.
   
   PDF – FedBN
how could i eventually use this for my thesis in smart manufacturing

You could investigate how multiple manufacturing machines collaboratively learn to predict equipment failures without sharing their raw operational data.

A possible research question would be:

How can federated learning improve predictive maintenance across distributed manufacturing systems while preserving local operational data privacy?

Your bearing fault classification model could serve as an initial proof of concept before applying the framework to more complex manufacturing datasets.

You could eventually incorporate influence functions to investigate which training samples or participating clients contribute most significantly to global model predictions.
Save this as Week_4_AI_Research_Discussion.txt. Since your professor specifically requests a transcript, identify this as a reconstructed discussion or include the actual current chat alongside it. The AGV paper itself was not supplied here, so the explanations concern general federated learning principles rather than verified details of that paper.
