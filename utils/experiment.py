"""MADOS experiment settings for the replaceable Oxford model package."""

from contextlib import ExitStack
from inspect import signature
from pathlib import Path

from torch.nn import BatchNorm2d

from models import MODEL_REGISTRY, build_model
from .example_model import ExampleModel


def add_model_argument(parser):
    parser.add_argument("--model", choices=sorted([*MODEL_REGISTRY, "example"]), help="Override model.name")


def experiment_dir(config):
    return Path(str(config["output_dir"]).replace("{model}", config["model"]["name"]))


def build_experiment_model(config, *, from_checkpoint=False):
    settings = config["model"]
    name = settings["name"]
    data = config["dataset"]
    kwargs = dict(settings.get("kwargs") or {})
    if name == "example":
        return ExampleModel(data["in_channels"], data["out_channels"], **kwargs)

    model_class = MODEL_REGISTRY[name]
    # A full checkpoint already contains the encoder parameters.
    if from_checkpoint and "encoder_weights" in signature(model_class).parameters:
        kwargs["encoder_weights"] = None
    if kwargs:
        return model_class(in_channels=data["in_channels"], out_channels=data["out_channels"], **kwargs)
    return build_model(config)


def forward_batch(model, images):
    """Allow pooled BatchNorm layers to train on a final one-image batch."""
    if not model.training or images.size(0) != 1:
        return model(images)

    def select_batch_stats(norm, inputs):
        x = inputs[0]
        # For [1, C, 1, 1], only the running statistics are defined.
        norm.training = x.numel() > x.size(1)

    with ExitStack() as hooks:
        for norm in model.modules():
            if isinstance(norm, BatchNorm2d) and norm.training and norm.track_running_stats:
                hooks.enter_context(norm.register_forward_pre_hook(select_batch_stats))
                hooks.callback(norm.train)
        return model(images)
