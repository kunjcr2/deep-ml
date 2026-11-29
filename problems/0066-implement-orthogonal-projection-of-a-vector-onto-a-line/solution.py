import numpy as np

def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    L_d = get_distance(L)
    v_d = get_distance(v)
    cos_theta = np.dot(v, L)/np.dot(L, L)

    return np.multiply(L, cos_theta)

def get_distance(vec):
    return np.sqrt((vec[0]) + (vec[1]))