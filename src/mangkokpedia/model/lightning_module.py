"""LightningModule for the 3-stage Mie Ayam classifier training plan.

This module is **offline** training tooling. It is invoked by
:mod:`mangkokpedia.model.trainer` (task 19.2) and never imported by
the runtime API. The runtime path uses
:class:`mangkokpedia.model.predictor.Classifier`, which loads the
``state_dict`` artifact produced *after* training and does not depend
on Lightning.

Three-stage training plan
-------------------------
The design's "ML pipeline (training and evaluation)" section defines
three stages:

1. **Stage 1 — Frozen-backbone baseline.** ``stage="frozen"``: every
   feature parameter has ``requires_grad=False``, only the classifier
   head trains. AdamW, lr 1e-3, label smoothing 0.1, ~10 epochs.
2. **Stage 2 — Top-block fine-tune.** ``stage="fine_tune"``: unfreeze
   the *last two* feature blocks plus the head. lr 1e-3 on the head
   and lr 1e-4 on the unfrozen feature blocks via a two-group AdamW.
   Cosine annealing, ~20 epochs, early stopping on ``val/macro_f1``
   with patience 5.
3. **Stage 3 — Backbone comparison.** Stages 1+2 are repeated for
   ``resnet50`` and ``mobilenet_v3_small``. The released artifact is
   the variant meeting Requirement 10's accuracy bar with the lowest
   p95 CPU latency, ties broken on macro-F1.

This module supplies one :class:`MieAyamLitModule` parameterised by
``backbone`` and ``stage``. The ``trainer`` script (task 19.2) drives
stage progression by instantiating the module with ``stage="frozen"``
first, then re-instantiating with ``stage="fine_tune"`` (and the head
weights loaded into the new module) for Stage 2.

Backbone construction note
--------------------------
``mangkokpedia.model.predictor`` constructs the same three backbones
with an 8-class head for inference; its ``_BACKBONES`` mapping is
private, so the construction helpers are duplicated here. Any change
to the head-replacement recipe must be made in *both* places;
``Classifier.load`` validates the backbone identifier and rebuilds the
exact ``nn.Module`` topology before loading the state dict, so the
duplication is structurally enforced.
"""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models import efficientnet_b0, mobilenet_v3_small, resnet50

try:
    from torchmetrics.classification import MulticlassF1Score

    _TORCHMETRICS_AVAILABLE = True
except ImportError:  # pragma: no cover - sklearn fallback exercised below
    _TORCHMETRICS_AVAILABLE = False

if not _TORCHMETRICS_AVAILABLE:  # pragma: no cover - exercised only when missing
    from sklearn.metrics import f1_score as _sklearn_f1_score

from mangkokpedia.data.codec import CANONICAL_STYLES

__all__ = (
    "MieAyamLitModule",
    "SUPPORTED_BACKBONES",
    "SUPPORTED_STAGES",
    "EARLY_STOPPING_MONITOR",
    "EARLY_STOPPING_PATIENCE",
    "DEFAULT_LABEL_SMOOTHING",
    "DEFAULT_WEIGHT_DECAY",
)


NUM_CLASSES: int = len(CANONICAL_STYLES)
"""8 — fixed by the canonical taxonomy."""

EARLY_STOPPING_MONITOR: str = "val/macro_f1"
"""Metric name for early stopping. Logged in ``on_validation_epoch_end``."""

EARLY_STOPPING_PATIENCE: int = 5
"""Epochs to wait without improvement before stopping (design Stage 2)."""

DEFAULT_LABEL_SMOOTHING: float = 0.1
"""Label smoothing fraction for cross entropy (design Stage 1+2)."""

DEFAULT_WEIGHT_DECAY: float = 1e-2
"""AdamW weight decay coefficient (design Stage 1+2)."""

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "efficientnet_b0",
    "resnet50",
    "mobilenet_v3_small",
)
"""The three backbones compared in Stage 3."""

SUPPORTED_STAGES: tuple[str, ...] = ("frozen", "fine_tune")
"""Stage 1 ("frozen") and Stage 2 ("fine_tune") of the training plan."""


# --------------------------------------------------------------------------- #
# Backbone construction
# --------------------------------------------------------------------------- #
#
# Duplicated from ``mangkokpedia.model.predictor`` (whose helpers are
# private). See module docstring for the rationale and the structural
# enforcement provided by ``Classifier.load``.


def _build_efficientnet_b0(
    *, pretrained: bool
) -> tuple[nn.Module, list[nn.Module], nn.Module]:
    """Build EfficientNet-B0 with an 8-class head.

    Returns ``(model, feature_blocks, classifier_head)``.
    ``feature_blocks`` is the ordered list of ``model.features``
    children; the last two are unfrozen in stage ``"fine_tune"``.
    ``classifier_head`` is the always-trainable head module.
    """

    weights: Any
    if pretrained:
        from torchvision.models import EfficientNet_B0_Weights

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    feature_blocks = list(model.features.children())
    return model, feature_blocks, model.classifier


def _build_resnet50(
    *, pretrained: bool
) -> tuple[nn.Module, list[nn.Module], nn.Module]:
    """Build ResNet-50 with an 8-class head.

    The "feature blocks" exposed for stage-2 unfreezing are the four
    ``layerN`` modules in source order. ``layer3`` and ``layer4`` are
    the last two and are what stage ``"fine_tune"`` unfreezes.
    """

    weights: Any
    if pretrained:
        from torchvision.models import ResNet50_Weights

        weights = ResNet50_Weights.IMAGENET1K_V2
    else:
        weights = None
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    feature_blocks = [model.layer1, model.layer2, model.layer3, model.layer4]
    return model, feature_blocks, model.fc


def _build_mobilenet_v3_small(
    *, pretrained: bool
) -> tuple[nn.Module, list[nn.Module], nn.Module]:
    """Build MobileNetV3-Small with an 8-class head."""

    weights: Any
    if pretrained:
        from torchvision.models import MobileNet_V3_Small_Weights

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    feature_blocks = list(model.features.children())
    return model, feature_blocks, model.classifier


_BACKBONE_BUILDERS = {
    "efficientnet_b0": _build_efficientnet_b0,
    "resnet50": _build_resnet50,
    "mobilenet_v3_small": _build_mobilenet_v3_small,
}


# --------------------------------------------------------------------------- #
# LightningModule
# --------------------------------------------------------------------------- #


class MieAyamLitModule(pl.LightningModule):
    """LightningModule for the 3-stage training plan.

    Parameters
    ----------
    backbone:
        One of :data:`SUPPORTED_BACKBONES`.
    num_classes:
        Always 8 in this project; exposed as a parameter for clarity.
        The constructor enforces ``num_classes == NUM_CLASSES``.
    lr:
        Learning rate for the classifier head. Used as the (single)
        AdamW lr in stage ``"frozen"`` and as the head-group lr in
        stage ``"fine_tune"``.
    lr_backbone:
        Learning rate for the unfrozen feature blocks in stage
        ``"fine_tune"`` (per the design, 10x lower than ``lr``).
        Ignored in stage ``"frozen"``.
    weight_decay:
        Forwarded to ``AdamW`` for both param groups.
    label_smoothing:
        Forwarded to ``F.cross_entropy``.
    t_max:
        ``T_max`` for the ``CosineAnnealingLR`` scheduler. Defaults to
        20 (Stage 2 epoch budget); the trainer (task 19.2) supplies
        the per-stage value at construction.
    stage:
        Either ``"frozen"`` (Stage 1: only the head trains) or
        ``"fine_tune"`` (Stage 2: head + last two feature blocks).
    pretrained:
        Whether to initialize the backbone with ImageNet weights.
        Defaults to ``True`` (matches Stage 1's "pretrained on
        ImageNet"). Set ``False`` for unit tests that want to avoid a
        weights download.
    """

    def __init__(
        self,
        backbone: str,
        num_classes: int = NUM_CLASSES,
        lr: float = 1e-3,
        lr_backbone: float = 1e-4,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
        t_max: int = 20,
        stage: str = "frozen",
        *,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone not in _BACKBONE_BUILDERS:
            raise ValueError(
                f"backbone must be one of {SUPPORTED_BACKBONES}, "
                f"got {backbone!r}"
            )
        if num_classes != NUM_CLASSES:
            raise ValueError(
                f"num_classes must equal {NUM_CLASSES}, got {num_classes}"
            )
        if stage not in SUPPORTED_STAGES:
            raise ValueError(
                f"stage must be one of {SUPPORTED_STAGES}, got {stage!r}"
            )

        # ``save_hyperparameters`` makes the constructor args available
        # as ``self.hparams`` and persists them in the Lightning
        # checkpoint, which simplifies resume / reload.
        self.save_hyperparameters()

        model, feature_blocks, head = _BACKBONE_BUILDERS[backbone](
            pretrained=pretrained
        )
        self.model: nn.Module = model
        self._feature_blocks: list[nn.Module] = feature_blocks
        self._head: nn.Module = head

        # Apply the per-stage freeze recipe up-front so optimizer
        # construction only sees parameters with requires_grad=True.
        self._apply_stage(stage)

        # Per-epoch validation metric: collected via the standard
        # "accumulate predictions in lists, compute on epoch end"
        # pattern. ``torchmetrics`` is preferred when available because
        # it handles device placement automatically.
        if _TORCHMETRICS_AVAILABLE:
            self._val_macro_f1 = MulticlassF1Score(
                num_classes=NUM_CLASSES, average="macro"
            )
        else:  # pragma: no cover - sklearn fallback
            self._val_macro_f1 = None

        # Always-on manual buffers for the sklearn fallback path and
        # for tests that prefer to inspect raw predictions.
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []

    # ------------------------------------------------------------------ #
    # Stage / freezing
    # ------------------------------------------------------------------ #

    def _apply_stage(self, stage: str) -> None:
        """Freeze parameters according to ``stage``.

        ``"frozen"``: every parameter outside the classifier head is
        frozen. ``"fine_tune"``: all feature blocks frozen *except*
        the last two; the head is always trainable.
        """

        # Start by freezing every parameter, then re-enable only the
        # head (Stage 1) or the head + last-two blocks (Stage 2).
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self._head.parameters():
            param.requires_grad = True

        if stage == "fine_tune":
            for block in self._feature_blocks[-2:]:
                for param in block.parameters():
                    param.requires_grad = True

    def _backbone_trainable_params(self) -> list[nn.Parameter]:
        """Return the trainable parameters that belong to the unfrozen
        *feature* blocks (i.e., not the head). Empty in stage
        ``"frozen"``; the last-two-blocks parameters in stage
        ``"fine_tune"``."""

        if self.hparams.stage != "fine_tune":
            return []
        params: list[nn.Parameter] = []
        for block in self._feature_blocks[-2:]:
            for param in block.parameters():
                if param.requires_grad:
                    params.append(param)
        return params

    def _head_trainable_params(self) -> list[nn.Parameter]:
        """Return the trainable parameters of the classifier head."""

        return [p for p in self._head.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ #
    # Forward and steps
    # ------------------------------------------------------------------ #

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(
            logits, y, label_smoothing=self.hparams.label_smoothing
        )
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(
            logits, y, label_smoothing=self.hparams.label_smoothing
        )
        preds = logits.argmax(dim=-1)

        if self._val_macro_f1 is not None:
            self._val_macro_f1.update(preds, y)
        # Keep raw tensors around even when torchmetrics is present, so
        # callers / tests can introspect them after the epoch.
        self._val_preds.append(preds.detach().cpu())
        self._val_targets.append(y.detach().cpu())

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        """Compute macro-F1 over the accumulated validation predictions
        and log it as ``val/macro_f1``. Using ``torchmetrics`` when
        installed; falling back to ``sklearn.metrics.f1_score``
        otherwise."""

        if self._val_macro_f1 is not None:
            macro_f1 = self._val_macro_f1.compute()
            self._val_macro_f1.reset()
        else:  # pragma: no cover - sklearn fallback
            if not self._val_preds:
                # No validation batches were seen this epoch; nothing
                # meaningful to log.
                self._val_preds.clear()
                self._val_targets.clear()
                return
            preds = torch.cat(self._val_preds).numpy()
            targets = torch.cat(self._val_targets).numpy()
            macro_f1 = torch.tensor(
                _sklearn_f1_score(
                    targets,
                    preds,
                    labels=list(range(NUM_CLASSES)),
                    average="macro",
                    zero_division=0,
                ),
                dtype=torch.float32,
            )

        self.log(
            EARLY_STOPPING_MONITOR,
            macro_f1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        # Reset for the next epoch.
        self._val_preds.clear()
        self._val_targets.clear()

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(
            logits, y, label_smoothing=self.hparams.label_smoothing
        )
        self.log("test/loss", loss, on_step=False, on_epoch=True)
        return loss

    # ------------------------------------------------------------------ #
    # Optimizer / scheduler
    # ------------------------------------------------------------------ #

    def configure_optimizers(self) -> dict[str, Any]:
        """Build a two-group AdamW + CosineAnnealingLR.

        The "head" group always exists and uses ``hparams.lr``. The
        "backbone" group exists only in stage ``"fine_tune"`` and uses
        ``hparams.lr_backbone`` (the design's 10x lower lr for
        unfrozen feature blocks). Both groups share ``weight_decay``.
        """

        head_params = self._head_trainable_params()
        if not head_params:
            raise RuntimeError(
                "MieAyamLitModule has no trainable head parameters; "
                "check the stage configuration."
            )

        param_groups: list[dict[str, Any]] = [
            {"params": head_params, "lr": self.hparams.lr},
        ]
        backbone_params = self._backbone_trainable_params()
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": self.hparams.lr_backbone}
            )

        optimizer = AdamW(
            param_groups,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.t_max)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #

    def configure_callbacks(self) -> list[pl.Callback]:
        """Attach the design's Stage-2 early-stopping callback.

        Lightning calls this on Trainer setup, so the callback is
        registered automatically when the module is used with a
        ``pl.Trainer``.
        """

        return [
            EarlyStopping(
                monitor=EARLY_STOPPING_MONITOR,
                mode="max",
                patience=EARLY_STOPPING_PATIENCE,
            )
        ]
