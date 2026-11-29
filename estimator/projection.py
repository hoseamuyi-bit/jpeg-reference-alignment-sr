"""Luminance, bicubic projection and HR reference sampling."""
import cv2
import numpy as np
from PIL import Image

SCALE = 4
SEARCH_HR = 8
GRID_HALO = 2


def luminance(image):
    if image.ndim == 2:
        return image.astype('float32')
    return image.astype('float32') @ np.array([.299,.587,.114], dtype='float32')


def shift(image, vector):
    matrix = np.array([[1,0,vector[0]], [0,1,vector[1]]], dtype='float32')
    return cv2.warpAffine(image.astype('float32'), matrix, (image.shape[1],image.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def project(image, sigma=1.2):
    radius = int(np.ceil(4*sigma))
    blurred = cv2.GaussianBlur(image.astype('float32'), (2*radius+1,2*radius+1), sigma,
                               borderType=cv2.BORDER_REFLECT_101)
    size = (image.shape[1]//4,image.shape[0]//4)
    if image.ndim == 2:
        return np.array(Image.fromarray(blurred).resize(size, Image.Resampling.BICUBIC))
    return np.stack([np.array(Image.fromarray(blurred[:,:,k]).resize(size, Image.Resampling.BICUBIC))
                     for k in range(3)], axis=-1)


def cubic(x):
    """Keys cubic with a=-1/2, as used by Pillow's bicubic downsampler."""
    u = np.abs(x)
    return np.where(u < 1, (1.5 * u - 2.5) * u * u + 1,
                    np.where(u < 2, ((-.5 * u + 2.5) * u - 4) * u + 2, 0.))


def cubic_derivative(x):
    u = np.abs(x)
    return np.sign(x) * np.where(u < 1, (4.5 * u - 5) * u,
                                 np.where(u < 2, (-1.5 * u + 5) * u - 4, 0.))


def projection_field(reference, sigma):
    """Evaluate every integer HR phase of the Gaussian plus Pillow LR projection."""
    radius = int(np.ceil(4 * sigma))
    gaussian = cv2.getGaussianKernel(2 * radius + 1, sigma, cv2.CV_64F).ravel()
    offsets = np.arange(-6, 10)
    bicubic = cubic((offsets - (SCALE - 1) / 2) / SCALE)
    kernel = np.convolve(gaussian, bicubic / bicubic.sum())
    return cv2.sepFilter2D(reference, cv2.CV_32F, kernel, kernel,
                           anchor=(6 + radius, 6 + radius), borderType=cv2.BORDER_REFLECT_101)
