"""Measure request handling separately from model computation."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("predictions", sa.Column("response_ms", sa.Float, nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "response_ms")
