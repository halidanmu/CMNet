# CMNet

Features

Dual-Branch Architecture: Balances local detail extraction and global semantic information.

SS2D Module: Replaces the Transformer branch in ParaTransCNN for efficient feature extraction.

Deformable Convolution (DCNv1): Improves perception of irregular cotton shapes and delineation of boundaries.

Atrous Spatial Pyramid Pooling (ASPP): Enhances multi-scale feature representation in the CNN branch.

scSE Attention Mechanism: Optimizes fusion of channel and spatial information for better feature modeling.

High Performance: Achieves state-of-the-art segmentation metrics with reduced computational load.

Installation

Clone this repository:

git clone https://github.com/halidanmu/CMNet.git
cd CMNet


Install the required dependencies (recommended to use a virtual environment):

pip install -r requirements.txt

Dataset

The model was trained and evaluated on an in-field cotton image dataset.

Generalization experiments were conducted on multiple other plant datasets.

For dataset access and usage, please refer to the corresponding dataset links.

Usage
Inference
python test.py --dataset Synapse --is_savenii --model_name CMNet


Arguments:

--dataset: Dataset name.

--is_savenii: Whether to save predicted segmentation masks.

--model_name: Name of the model.

Output:
Segmentation masks will be saved in the designated folder for visualization and analysis.
