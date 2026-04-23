# ANN Student Performance Evaluator — Final Report

## Q1. What is ANN in your own words?

An Artificial Neural Network (ANN) is a program that learns patterns from examples
the same way a student learns from practice. It consists of layers of connected
"neurons" — simple math units that multiply inputs by weights and pass the result
through an activation function. During training, the network sees thousands of
(input, correct answer) pairs and slowly adjusts its weights using an algorithm called
backpropagation until its predictions match the correct answers as closely as possible.
After training, the network has essentially "memorised the pattern" and can generalise
to new inputs it has never seen before.

## Q2. What function did your model learn?

The model learned the mapping:

    f(attendance, assignment, quiz, mid, study_hours) → {0=Fail, 1=Pass}

It approximated this function by finding a set of ~6,000 weight values distributed
across two hidden layers (64 and 32 neurons) such that the composition of linear
transformations and ReLU non-linearities maps the 5-dimensional input space to a
binary output. In practice this means the model learned decision boundaries like:
"high attendance + high quiz score + sufficient study hours ≈ Pass."

## Q3. How does your system evaluate a new student?

1. The user enters 5 values: attendance, assignment, quiz, mid, study_hours.
2. `evaluate_student()` loads the saved model and scaler.
3. Raw values are scaled using the pre-fitted StandardScaler (same scale as training).
4. The scaled vector is fed forward through the ANN layers.
5. The output neuron fires a probability; argmax gives 0 (Fail) or 1 (Pass).
6. The confidence score (softmax probability) is returned alongside the label.

## Q4. Why is scaling important?

StandardScaler transforms every feature to mean=0 and standard deviation=1.
Without scaling, `attendance` (0–100) has values 5–20x larger than `study_hours`
(0–20). During gradient descent this imbalance causes the loss surface to be elongated
along the high-scale dimensions, making learning very slow and sometimes causing the
weights to oscillate or diverge. Scaling puts all features on an equal footing so
the optimiser converges faster and finds a better minimum.

## Q5. What are the limitations of your model?

| Limitation                | Detail                                                         |
|---------------------------|----------------------------------------------------------------|
| Small dataset             | Only 600 rows; model may not generalise to different schools   |
| Binary target             | Predicts only Pass/Fail; does not quantify performance level   |
| No temporal features      | Ignores improvement trend across semesters                     |
| No external factors       | Ignores health, socioeconomic background, motivation           |
| Static threshold          | Pass/Fail boundary fixed at training time                      |
| Synthetic data            | Dataset was generated; real-world distributions may differ     |
