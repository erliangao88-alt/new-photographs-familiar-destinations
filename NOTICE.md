# Provenance and attribution

The [MIT license](LICENSE) covers this project's original software and the policy parameters trained for this study. The English manuscript is supplied as the study report. Its references, third-party materials depicted in figures, externally distributed models and simulator assets retain their respective provenance and terms.

| Component | Source and treatment |
| --- | --- |
| VUSFA | Shamane Siriwardhana, Rivindu Weerasakera, Denys J. C. Matthies and Suranga Nanayakkara, *VUSFA: Variational Universal Successor Features Approximator to Improve Transfer DRL for Target Driven Visual Navigation* (2019). The [paper](https://arxiv.org/abs/1908.06376) and [public TensorFlow implementation, revision 8a0c7657](https://github.com/shamanez/VUSFA-Variational-Universal-Successor-Features-Approximator/tree/8a0c76575a3b793b949616663e5e8f4f134d57b3) informed the PyTorch adaptation. That source revision contains no repository-wide license file. The original TensorFlow tree is available from the authors. |
| Frozen image encoder | The experiment used the [Keras ResNet-50 v0.2 TensorFlow-order, no-top weights](https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5), distributed separately. Expected size is 94,653,016 bytes and SHA-256 is `751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945`. The authors describe the model's origin and licensing in the [v0.2 README](https://github.com/fchollet/deep-learning-models/blob/v0.2/README.md#license). |
| Simulator | [AI2-THOR v5.0.0](https://github.com/allenai/ai2thor/tree/5.0.0) provides the base simulator. The study used a locally adapted Windows LoCoBot player, Unity 2020.3.25f1c1, fixed-layout kitchen and calibrated collision/observation caches. AI2-THOR's own [software license](https://github.com/allenai/ai2thor/blob/5.0.0/LICENSE) applies to its code. |
| Archived scenes in the manuscript | The original-pool analysis uses the [THOR scene archives](https://vision.stanford.edu/yukezhu/thor_v1_scene_dumps.zip) associated with [Zhu et al.](https://arxiv.org/abs/1609.05143) and identified by the VUSFA authors. |

The checkpoint in this repository contains the learned local policy from round 1,665. Its SHA-256 was verified against the evaluation manifest. The pretrained visual encoder is a separate dependency.
