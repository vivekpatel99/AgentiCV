"""Defines the job description schema for the Agent."""

from pydantic import BaseModel


class JobDescription(BaseModel):
    """Job description schema."""

    job_title: str
    job_profile: str
    company_name: str
    location: str
    job_description: str
