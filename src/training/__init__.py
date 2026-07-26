"""Training Objective and Staged Curriculum — Module 8."""

from src.training.curriculum import (
    CurriculumConfig,
    CurriculumScheduler,
    CurriculumState,
)
from src.training.losses import (
    BudgetLoss,
    CombinedLoss,
    CombinedLossOutput,
    GateLoss,
)
