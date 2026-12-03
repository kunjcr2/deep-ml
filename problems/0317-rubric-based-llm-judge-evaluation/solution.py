import numpy as np

def rubric_llm_judge_evaluation(
    judge_scores: list[list[float]],
    criteria_weights: list[float],
    passing_threshold: float = 0.6,
    max_score: float = 5.0
) -> dict:
    """
    Evaluate LLM response using rubric-based multi-judge scoring.
    
    Args:
        judge_scores: 2D list where judge_scores[i][j] is judge i's score for criterion j
        criteria_weights: Weights for each criterion (should sum to 1)
        passing_threshold: Minimum normalized score to pass (0 to 1)
        max_score: Maximum possible score for each criterion
    
    Returns:
        Dictionary with evaluation results
    """
    d = {'weighted_score': 0., 'normalized_score': 0., 'criterion_scores': [], 'pass_status': True, 'judge_agreement': 0.}

    criteria_scores = np.mean(judge_scores, axis=0)
    d["criterion_scores"] = list([float(round(s, 4)) for s in criteria_scores])

    weighted_score = np.sum(criteria_scores*criteria_weights, axis=-1)
    d["weighted_score"] = float(round(weighted_score, 4))

    normalized_score = float(round(weighted_score / max_score, 4))
    d["normalized_score"] = normalized_score

    d["pass_status"] = normalized_score>=passing_threshold

    std_all_judges = np.sum(np.std(judge_scores, axis=0)) # i was using the wrong axis
    std_all_judges = std_all_judges / len(criteria_weights)
    d["judge_agreement"] = float(round(max(0, 1-(std_all_judges/(max_score/2))), 4))

    return d
