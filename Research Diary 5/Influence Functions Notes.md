what do you mean by increasing the importance of a training sample

During training, the model minimizes an empirical loss function:
\[
R(\theta)=\frac{1}{n}\sum_{i=1}^{n}L(z_i,\theta)
\]

To investigate the influence of a particular training sample \(z\), we introduce a small perturbation \(\epsilon\):
\[
R_{\epsilon}(\theta)=
\frac{1}{n}\sum_{i=1}^{n}L(z_i,\theta)
+\epsilon L(z,\theta)
\]

Increasing \(\epsilon\) gives that particular training sample more importance in the optimization process.

so am i changing the weights of the neural network or the weight of the data point

You are initially changing the importance of the training data point within the loss function.

This changes the optimization objective, which subsequently affects the learned neural network parameters.

These are two different types of weights:
Weight	Meaning
Training sample weight	Importance of a sample during optimization
Neural network weight	Learnable model parameter
Federated averaging weight	Contribution of a client during aggregation

Influence functions help establish a mathematical relationship between the first two.

give me the equation for the influence function

The influence of upweighting a training sample on the loss of a test sample is:
\[
\boxed{
I_{\text{up,loss}}(z,z_{\text{test}})
=
-\nabla_{\theta}L(z_{\text{test}},\hat{\theta})^T
H_{\hat{\theta}}^{-1}
\nabla_{\theta}L(z,\hat{\theta})
}
\]

Where:
Symbol	Meaning
\(z\)	Individual training sample
\(z_{\text{test}}\)	Individual testing sample
\(\hat{\theta}\)	Trained model parameters
\(L\)	Loss function
\(\nabla_\theta L\)	Gradient of the loss
\(H_{\hat{\theta}}\)	Hessian of the training loss
\(H_{\hat{\theta}}^{-1}\)	Inverse Hessian
\(I_{\text{up,loss}}\)	Estimated influence score

what is the hessian and why do i need it

The Hessian is a matrix containing the second-order derivatives of the loss function with respect to the model parameters.
\[
H_{\hat{\theta}}=
\frac{1}{n}\sum_{i=1}^{n}
\nabla_\theta^2 L(z_i,\hat{\theta})
\]

The gradient describes the slope of the loss function, while the Hessian describes its curvature.

The inverse Hessian helps estimate how sensitive the trained model parameters are to small changes in the training objective.

why cant i just use the gradient

The gradient tells you the direction in which the loss changes. However, it does not fully describe how the optimized model parameters would respond to a perturbation.

Two regions of the loss function may have similar gradients but different curvatures.
High curvature
Greater resistance to parameter displacement

Low curvature
Greater sensitivity to parameter displacement


The inverse Hessian accounts for this curvature when estimating the influence of a training sample.

how do i interpret a negative influence score

For the influence-on-test-loss equation:
- A negative score means that upweighting the training sample is estimated to decrease the test loss.
- A positive score means that upweighting the training sample is estimated to increase the test loss.
- A score close to zero indicates relatively little estimated influence.
A large negative score may therefore identify a helpful training sample for a particular test prediction.

so if my cnn predicts an inner race fault i can find which training samples contributed to that prediction

Yes. You could select a test vibration signal classified as an inner race fault and calculate the influence of each training sample on its classification loss.

You could then rank the training samples according to their influence scores and examine their vibration characteristics.

This would help you investigate whether the model is learning meaningful mechanical fault characteristics or relying on unrelated similarities.

how would i represent this on a graph

You could use a horizontal bar graph showing the most helpful and harmful training samples.
Influence of training samples on test loss
Illustrative results — not calculated from your dataset
Helpful samples

Harmful samples


You could also plot the original vibration signals of the most influential training samples alongside the test vibration signal.

i switched from tensorflow to pytorch can i still implement influence functions

Yes. PyTorch provides automatic differentiation through torch.autograd.grad(), which allows you to calculate first-order and second-order derivatives.

For example:
output = model(x_train)loss = criterion(output, y_train)gradients = torch.autograd.grad(    loss,    model.parameters(),    create_graph=True)



Setting create_graph=True allows you to differentiate the gradients again, which is necessary when calculating Hessian-vector products.

do i need to calculate the entire hessian matrix

No. For a CNN with thousands of trainable parameters, explicitly constructing and inverting the Hessian would be computationally expensive.

Instead, you can calculate Hessian-vector products and use numerical methods to approximate:
\[
H^{-1}v
\]

Possible methods include conjugate gradient under suitable curvature conditions, LiSSA and damped Hessian approximations.

how does this relate to my federated averaging code

Your federated averaging algorithm calculates global model parameters using the weighted contributions of individual clients:
\[
\theta_{\text{global}}
=
\sum_{k=1}^{K}
\frac{n_k}{N}\theta_k
\]

Influence functions investigate how changes in the training objective affect the loss of a particular prediction.

You could first complete your federated training algorithm, then investigate the influence of training samples on the final global model.

However, applying traditional influence functions to the final global model does not automatically capture the complete influence of each sample throughout all federated communication rounds.

how do i finish the averaging part of my code

After collecting the local model weights and the number of training samples from each participating client, calculate the weighted average:
total_size = sum(sizes)new_weights = {}for key in global_weights.keys():    new_weights[key] = sum(        local_weights[i][key]        * (sizes[i] / total_size)        for i in range(len(local_weights))    )global_model.load_state_dict(new_weights)global_weights = global_model.state_dict()



This code is suitable for the floating-point parameters in your current CNN architecture.

Clients with more training samples contribute more to the global model during aggregation.

does that mean the client with the most data is the most influential

Not necessarily.

A client with more data receives a larger aggregation weight under FedAvg. However, its actual influence on a particular prediction depends on the characteristics of its training data, the gradients and the model parameters.

A smaller client containing distinctive fault patterns could potentially have a significant influence on a specific prediction.

This is one reason why influence functions could be valuable in federated learning.

i have been looking at non iid manufacturing data why is non iid important

Non-IID means that data are not independently and identically distributed.

In manufacturing, different facilities may have different:
- Machine operating conditions.
- Production capacities.
- Equipment configurations.
- Energy consumption patterns.
- Failure frequencies.
Federated learning must account for these differences when developing a global model.

Influence analysis could help investigate whether particular clients disproportionately affect the global predictions.

does my code actually create non iid data

Your code uses:
idx = np.where(    (y % num_clients) == i)[0]



This assigns samples to clients according to their class labels.

It creates a form of label-distribution heterogeneity because different clients receive different classes.

However, if you have four bearing fault classes and five clients, the fifth client will receive no samples. This could cause errors during local training.
