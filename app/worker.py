import time

from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.db import engine, get_session
from app.models import Base, Job, JobStatus
from app.orchestrator import run_job


def main():
    Base.metadata.create_all(bind=engine)
    while True:
        try:
            with get_session() as s:
                jobs = s.scalars(
                    select(Job)
                    .where(Job.status == JobStatus.queued)
                    .order_by(Job.created_at.asc())
                    .with_for_update(skip_locked=True)
                    .limit(5)
                ).all()
                ids = [j.id for j in jobs]
        except OperationalError:
            time.sleep(1.0)
            continue
        for jid in ids:
            run_job(jid)
        time.sleep(1.0)


if __name__ == "__main__":
    main()

