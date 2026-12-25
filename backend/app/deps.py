from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.auth import current_user_id
from app.db import get_db
from app.models import User


def get_current_user(
    db: Session = Depends(get_db),
    auth_id: str = Depends(current_user_id),
) -> User:
    """Lazily create the local user row keyed by the Supabase auth id."""
    find = select(User).where(User.external_auth_id == auth_id)
    user = db.scalar(find)
    if user is None:
        # A new coach's first requests can arrive together: only one of them adds the row.
        db.execute(insert(User).values(external_auth_id=auth_id).on_conflict_do_nothing())
        db.commit()
        user = db.scalar(find)
    return user
