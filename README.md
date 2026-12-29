# RepVGG 1D

A 1D version of [RepVGG](https://arxiv.org/abs/2101.03697) in TensorFlow/Keras, for regression on time series. I used it to estimate blood pressure from ECG and BCG signals at the BCML Lab, Kwangwoon University.

RepVGG trains with three parallel branches (3x3, 1x1, identity) and then merges them into a single 3x3 convolution, so the deployed model is smaller and faster but gives the same output.

![RepVGG architecture](https://github.com/NoahYn/Conv1d_Modules/assets/101003842/3c752142-1245-46fa-86d1-8df0d9502ad3)

## Run

```bash
pip install tensorflow numpy
git clone https://github.com/NoahYn/Conv1d_Modules.git
cd Conv1d_Modules
python RepVGG.py
```

The script builds RepVGG-A0 for a 5000 x 2 input, converts it to the deploy version and prints the mean squared error between the two outputs.

```python
from RepVGG import create_RepVGG_A0, repvgg_model_convert

train_model = create_RepVGG_A0(deploy=False)
train_model.build(input_shape=(None, 5000, 2))
# ... train ...
deploy_model = repvgg_model_convert(train_model, create_RepVGG_A0, input_size=(5000, 2))
```

A0 to A2 and B0 to B3 variants (including g2 and g4) are available through `get_RepVGG_func_by_name`.

## Used in

S. Yoon, C. Park. "Efficient Estimation of Continuous Blood Pressure Using Structural Reparameterization." IEIE AI Signal Processing Conference, 2023.

## Based on

- X. Ding et al., [RepVGG: Making VGG-style ConvNets Great Again](https://arxiv.org/abs/2101.03697), 2021 ([official code](https://github.com/DingXiaoH/RepVGG))
- [RepVGG-Tensorflow-2](https://github.com/hoangthang1607/RepVGG-Tensorflow-2), the 2D TensorFlow version
- [VGG-1D-2D-Tensorflow-Keras](https://github.com/Sakib1263/VGG-1D-2D-Tensorflow-Keras)
