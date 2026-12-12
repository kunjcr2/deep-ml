import numpy as np

def distillation_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 1.0
) -> float:
    """
    Compute knowledge distillation loss.
    
    L = T^2 * KL(softmax(teacher/T) || softmax(student/T))
    
    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature
        
    Returns:
        Distillation loss value
    """
    # Your code here
    temp = temperature**2 # T^2

    # softmax(arr/T)
    student_logits = softmax(student_logits/temperature)
    teacher_logits = softmax(teacher_logits/temperature)

    KL = np.sum(teacher_logits * (np.log(teacher_logits/student_logits)))

    return temp*KL

def softmax(x):
    shifted = x - np.max(x)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)
