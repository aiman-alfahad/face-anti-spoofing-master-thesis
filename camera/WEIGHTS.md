VGGFace VGG16 convolution weights for non-commercial research, from [Oxford VGG](https://www.robots.ox.ac.uk/~vgg/software/vgg_face/) via [keras-vggface](https://github.com/rcmalli/keras-vggface). Original model by O. M. Parkhi, A. Vedaldi and A. Zisserman, Deep Face Recognition, BMVC 2015. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The no-top TensorFlow HDF5 weights were repacked as little-endian float32, in block order, kernel (HWIO) followed by bias per convolution. No retraining or quantization. Both camera clients use the same weights.
