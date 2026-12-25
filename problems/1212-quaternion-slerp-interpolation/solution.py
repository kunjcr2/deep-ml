import numpy as np

def slerp(q0, q1, t):
    # q0, q1: lists of 4 numbers [w, x, y, z]
    # t: float in [0, 1]
    # return: list of 4 floats

    q0 = np.array(q0)
    q1 = np.array(q1)

    dot = np.dot(q0, q1)

    # take the shorter path
    if dot < 0:
        q1 = -q1
        dot = -dot

    theta = np.arccos(dot/(np.linalg.norm(q0)*np.linalg.norm(q1)))

    p1 = (np.sin((1-t)*theta))/(np.sin(theta))
    p2 = (np.sin(t*theta))/(np.sin(theta))

    return np.multiply(q0, p1) + np.multiply(q1, p2)