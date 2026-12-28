## GeneralEvaluator

<div style="background-color:#F7F7F7; padding:15px; border:1px solid #E0E0E0; border-top:3px solid #FF0000; font-family:monospace; font-size:14px;">

<span style="color:#FF6B00;">CLASS</span> 
ddranking.metrics.GeneralEvaluator(config: Optional[Config] = None,
    dataset: str = 'CIFAR10',
    real_data_path: str = './dataset',
    ipc: int = 10,
    model_name: str = 'ConvNet-3',
    use_soft_label: bool = False,
    optimizer: str = 'adamw',
    lr_scheduler: str = 'cosine',
    weight_decay: float = 0.01,
    momentum: float = 0.9,
    step_size: int = None,
    data_aug_func: str = 'dsa',
    aug_params: dict = None,
    soft_label_mode: str = 'M',
    soft_label_criterion: str = 'kl',
    loss_fn_kwargs: dict = None,
    num_eval: int = 5,
    im_size: tuple = (32, 32),
    num_epochs: int = 300,
    syn_batch_size: int = 256,
    use_zca: bool = False,
    stu_use_torchvision: bool = False,
    tea_use_torchvision: bool = False,
    teacher_dir: str = './teacher_models',
    teacher_model_names: List[str] = None,
    custom_train_trans: Optional[Callable] = None,
    custom_val_trans: Optional[Callable] = None,
    num_workers: int = 4,
    save_path: str = None,
    dist: bool = False,
    device: str = 'cuda'
)
[**[SOURCE]**](https://github.com/NUS-HPC-AI-Lab/DD-Ranking/blob/main/ddranking/metrics/general.py)
</div>

A class for evaluating the traditional test accuracy of a surrogate model on the synthetic dataset under various settings (label type, data augmentation, etc.).

### Parameters
- **use_soft_label**(<span style="color:#FF6B00;">bool</span>): Whether to train with soft labels. If it is `False`, the model is trained with hard labels, and `soft_label_mode`, `soft_label_criterion`, `loss_fn_kwargs` and the teacher settings are not used.
- **aug_params**(<span style="color:#FF6B00;">dict</span>): Parameters for the data augmentation. If it is not specified, `dsa` uses the common DSA parameters. It must be specified for `mixup` and `cutmix`.

All other parameters are the same as in [LabelRobustScoreSoft](lrs-soft-label.md). A setting that is missing in the config file keeps the default value above.

### Methods
<div style="background-color:#F7F7F7; padding:15px; border:1px solid #E0E0E0; border-top:3px solid #FF0000; font-family:monospace; font-size:14px; margin-left:15px; margin-right:15px;">

compute_metrics(image_tensor: Tensor = None, image_path: str = None, labels: Tensor = None, syn_lr: float = None)
</div>

<div style="margin-left:15px; margin-right:15px;">
This method computes the test accuracy of the surrogate model on the synthetic dataset under various settings (label type, data augmentation, etc.).

#### Parameters

- **image_tensor**(<span style="color:#FF6B00;">Tensor</span>): Image tensor. Must specify when `image_path` is not provided. We require the shape to be `(N x IPC, C, H, W)` where `N` is the number of classes.
- **image_path**(<span style="color:#FF6B00;">str</span>): Path to a folder with one subfolder of images for each class. Must specify when `image_tensor` is not provided. It needs `custom_train_trans` and cannot be used when `soft_label_mode=S`.
- **labels**(<span style="color:#FF6B00;">Tensor</span>): Label tensor. It can be either hard labels or soft labels. It must be provided when `use_soft_label=True` and `soft_label_mode=S`. If hard labels are not specified, we assume that the images are ordered by class.
- **syn_lr**(<span style="color:#FF6B00;">float</span>): Learning rate for the synthetic dataset. If not specified, the learning rate will be tuned automatically.

#### Returns
A dictionary with the following keys (`None` on all processes except rank 0):
- **acc_mean**: Mean of test accuracy from `num_eval` rounds.
- **acc_std**: Standard deviation of test accuracy from `num_eval` rounds.
</div>

### Examples

with config file:
```python
>>> config = Config.from_file('/path/to/config.yaml')
>>> evaluator = GeneralEvaluator(config=config)
# load image and labels
>>> image_tensor, labels = ... 
# compute metrics
>>> evaluator.compute_metrics(image_tensor=image_tensor, labels=labels)
# alternatively, provide the image folder (not for soft_label_mode='S')
>>> evaluator.compute_metrics(image_path='path/to/images') 
```

with keyword arguments:
```python
>>> evaluator = GeneralEvaluator(
...     dataset='CIFAR10',
...     model_name='ConvNet-3',
...     use_soft_label=True,
...     soft_label_mode='S',
...     soft_label_criterion='sce',
...     loss_fn_kwargs={'temperature': 1.0, 'scale_loss': False},
...     data_aug_func='cutmix',
...     aug_params={
...         "beta": 1.0,
...     },
...     optimizer='sgd',
...     lr_scheduler='step',
...     step_size=150,
...     weight_decay=0.0005,
...     momentum=0.9,
...     stu_use_torchvision=False,
...     tea_use_torchvision=False,
...     num_eval=5,
...     device='cuda'
... )
# load image and labels
>>> image_tensor, labels = ... 
# compute metrics
>>> evaluator.compute_metrics(image_tensor=image_tensor, labels=labels)
```