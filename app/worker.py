import time

from sqlalchemy import select

from app.db import get_session
from app.models import Job, JobStatus
from app.orchestrator import run_job


def main():
    while True:
        with get_session() as s:
            jobs = s.scalars(select(Job).where(Job.status == JobStatus.queued).order_by(Job.created_at.asc()).limit(5)).all()
            ids = [j.id for j in jobs]
        for jid in ids:
            run_job(jid)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
