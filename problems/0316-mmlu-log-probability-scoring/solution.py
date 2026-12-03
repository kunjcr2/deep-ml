import numpy as np

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    d = {'accuracy': 0.0, 'predictions': [], 'avg_correct_prob': 0.0}

    for i in range(len(log_probs)):
        log_probs[i] = softmax(log_probs[i])

    # correct answers first of all.
    preds = np.argmax(log_probs, axis=-1)

    # accuracy
    d["accuracy"] = round(sum((preds==correct_answers))/len(correct_answers), 4)
    # predictions
    d["predictions"] = list([int(i) for i in preds])
    # avg prob
    temp_counter = 0.

    # i was calculating based on whatever correct answers are, just take those, but i was supposed to take all probs of the correct answers only. there is not if else.
    for i, ans in enumerate(correct_answers):
        temp_counter += log_probs[i][ans]
    d["avg_correct_prob"] = round(temp_counter/len(preds), 4)

    return d

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
