"""Initial detection_logs table."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create detection_logs table."""
    op.create_table(
        "detection_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.String(length=128), nullable=True),
        sa.Column("model_used", sa.String(length=64), nullable=False),
        sa.Column("num_objects", sa.Integer(), nullable=False),
        sa.Column("top_label", sa.String(length=128), nullable=True),
        sa.Column("confidence_avg", sa.Float(), nullable=True),
        sa.Column("inference_ms", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_detection_logs_client_id", "detection_logs", ["client_id"])
    op.create_index("ix_detection_logs_created_at", "detection_logs", ["created_at"])


def downgrade() -> None:
    """Drop detection_logs table."""
    op.drop_index("ix_detection_logs_created_at", table_name="detection_logs")
    op.drop_index("ix_detection_logs_client_id", table_name="detection_logs")
    op.drop_table("detection_logs")
