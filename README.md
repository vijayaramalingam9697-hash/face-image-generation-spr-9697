# Face Image Generation (SPR 9697)

This mini project trains a Deep Convolutional Generative Adversarial Network (DCGAN) on the Labeled Faces in the Wild (LFW) dataset and generates 16 synthetic face samples at 64 × 64 resolution.

## Run in Google Colab

1. Open a new Colab notebook and select a GPU runtime if available.
2. Download `face_dcgan.py` from this repository or clone this repository.
3. Install the packages with `!pip install -r requirements.txt`.
4. Run `!python face_dcgan.py`.

The script downloads the LFW dataset automatically through TensorFlow Datasets, trains for 10 epochs (100 batches per epoch), and saves the generated sample grid as `generated_faces.png`.

The first run downloads about 172 MB of dataset files. Training time depends on the Colab runtime; the earlier run took about 19 minutes. The generated images are low-resolution because this is a small DCGAN mini-project trained for a short time.

Dataset reference: [TensorFlow Datasets LFW catalog](https://www.tensorflow.org/datasets/catalog/lfw). Dataset images are downloaded at run time and are not included in this repository. The original LFW technical report is by Huang, Ramesh, Berg, and Learned-Miller (UMass Amherst, 2007).

