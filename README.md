# **CL-HAMC**

## **Introduction**

CL-HAMC (Contrastive Learning-driven Hierarchical Attention Model for Multiple Choice) constitutes a specialized AI solution engineered to streamline the creation of explanatory materials for English standardized examinations including BEC and TOEIC. The framework specifically targets persistent challenges in contemporary Machine Reading Comprehension for Multiple Choice (MCRC) methodologies, notably addressing difficulties in distinguishing semantically divergent distractors exhibiting high surface similarity (such as synonymous business terminology) and improving performance on questions necessitating indirect inference or external knowledge.

The architecture implements a dual-component innovation approach. Primarily, it employs multi-head attention mechanisms to establish hierarchical representations of the intricate tripartite relationships between textual passages, interrogative elements, and response alternatives, thereby emulating human cognitive progression during problem-solving. Additionally, it incorporates contrastive learning methodologies to refine the model's capacity for detecting nuanced semantic variations among candidate answers. Rigorous validation across RACE, RACE-M, RACE-H and DREAM evaluation benchmarks confirms CL-HAMC's attainment of state-of-the-art metrics, establishing it as a robust solution for processing complex multiple-choice formats within English language learning support systems.

## **Environment Configuration**

For optimal execution of CL-HAMC, we advise utilizing the **Huawei MindSpore Framework** with version **2.0.0**, complemented by **CANN 6.0.0** firmware. Hardware compatibility extends to both **Ascend 910B** processors and **NVIDIA 4070 GPUs**, though GPU implementations may necessitate additional debugging interface activation. The recommended initial learning rate configuration is **0.0001**.

The framework requires **Python 3.8** as the foundational runtime environment.

------

## **Dependencies**

Essential software prerequisites include:

- **mindspore** == 2.0.0
- **numpy**
- **pillow** 
- **scikit-learn** == 1.0.1
- **torch** == 1.10.0
- **matplotlib**
- **pandas** 
- **scipy**
- **flask**



For **MindSpore** installation procedures, consult the https://www.mindspore.cn/versions for environment-specific guidance (Ascend, GPU, or CPU implementations).



Alternatively, utilize our preconfigured Docker container for streamlined deployment. Access the image repository via https://pan.baidu.com/s/1B8HiMPn8m9ASRqHI-Yce5A?pwd=kdcv (access code: kdcv). Note: Download availability is limited to 7 days. Periodic link updates will occur, or direct correspondence with the primary author may facilitate acquisition of the most recent container version.

Environment Compatibility Advisory:
The Docker image incorporates comprehensive framework adaptations for maximal portability. Current iterations ensure stability on NVIDIA GPU platforms. For Ascend 910B implementations:
• Immediate deployment requires manual CANN 6.0.0 configuration via conda
• Optimized Ascend-specific containers will be released subsequently
Contact our team prior to derivative development or commercial utilization initiatives.
Should reproduction difficulties arise within Ascend or MindSpore environments, correspondence via email will facilitate implementation guidance, conceptual clarification, and structural insights based on alternative deep learning frameworks.


### Model Evaluation Procedure:

Execute model validation using the following command structure:

```python
python test.py --batch_size 32 --device_target [processing_unit] --ckpt_path ./checkpoints/best_model.ckpt
```

The training workflow follows analogous parameterization patterns to the evaluation script. Users may customize hyperparameters including batch dimensions, learning rates, and dataset/checkpoint pathways according to specific requirements. The fundamental distinction resides in the training script's model optimization functionality versus the evaluation script's inference capabilities.