"""Store the benchmark, validation trials and forward call summaries."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("source_id", sa.String(80), unique=True),
        sa.Column("method", sa.String(64), nullable=False),
        sa.Column("dataset", sa.String(80), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("parameters", sa.JSON, nullable=False),
        sa.Column("metrics", sa.JSON, nullable=False),
        sa.Column("epochs", sa.JSON, nullable=False),
    )
    op.create_index("ix_experiments_method", "experiments", ["method"])
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("day", sa.Date),
        sa.Column("model", sa.String(16), nullable=False),
        sa.Column("threshold", sa.Float, nullable=False),
        sa.Column("elapsed_ms", sa.Float, nullable=False),
        sa.Column("area_pct", sa.Float, nullable=False),
        sa.Column("iou", sa.Float),
    )
    op.create_index("ix_predictions_model", "predictions", ["model"])


def downgrade() -> None:
    op.drop_table("predictions")
    op.drop_table("experiments")
