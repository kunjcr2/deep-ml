import numpy as np

def rgb_to_grayscale(image):
    """
    Convert an RGB image to grayscale using luminosity method.
    
    Args:
        image: RGB image as list or numpy array of shape (H, W, 3)
               with values in range [0, 255]
    
    Returns:
        Grayscale image as 2D list with integer values,
        or -1 if input is invalid
    """
    # Write your code here
    if len(np.array(image).shape) != 3:
        return -1

    image = np.array(image)
    ans = np.zeros((image.shape[0], image.shape[1]), dtype=np.int32)
    for h in range(len(image)):
        for w in range(len(image[h])):
            R = image[h][w][0]
            G = image[h][w][1]
            B = image[h][w][2]
            if R<0 or R>255 or G<0 or G>255 or B<0 or B>255:
                return -1

            ans[h][w] = int(round(0.299*R + 0.587*G + 0.114*B, 0))

    return list([list(a) for a in ans])