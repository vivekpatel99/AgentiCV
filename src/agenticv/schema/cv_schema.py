"""Defines CV schema for the Agent and storing into the Database."""

from typing import List

from pydantic import BaseModel, EmailStr, Field


class ContactInfo(BaseModel):
    """Contact information schema."""

    address: str
    phone: str
    email: EmailStr
    github: str = r"https://github.com/vivekpatel99"
    linkedin: str = r"https://www.linkedin.com/in/vivek-patel99/"
    coursera: str = r"https://www.coursera.org/learner/vivek-patel"


class PersonalInfo(BaseModel):
    """Personal information schema."""

    name: str
    contact: ContactInfo
    sex: str
    dob: str = Field(description="Date of birth in format: 09th December 1992")
    nationality: str


class ExperienceEntry(BaseModel):
    """Work experience entry schema."""

    period: str
    organization: str
    role: str
    # location: str | None = None
    # type: str | None = None  # e.g., "Remote", "Internship"
    achievements: List[str]


class Project(BaseModel):
    """Project entry schema."""

    name: str
    description: str
    technologies: List[str]
    details: List[str] | None = None


class SkillCategory(BaseModel):
    """Skill category schema."""

    deep_learning_frameworks: List[str]
    computer_vision_tools: List[str]
    programming_languages: List[str]
    machine_learning_libraries: List[str]
    agents_development: List[str]
    ai_deployment: List[str]
    mlops_aiops: List[str]
    other_tools: List[str]
    operating_systems: List[str]


class EducationEntry(BaseModel):
    """Education entry schema."""

    period: str
    degree: str
    institution: str
    location: str
    specialization: str | None = None
    thesis_project: str | None = None
    thesis_details: List[str] | None = None


class Certificate(BaseModel):
    """Certificate entry schema."""

    name: str
    provider: str
    certificate_link: str | None = None


class LanguageSkill(BaseModel):
    """Language skill schema."""

    language: str
    proficiency: str


class PersonalSkills(BaseModel):
    """Personal skills schema."""

    languages: List[LanguageSkill]
    other_skills: List[str]


class CompleteCV(BaseModel):
    """Complete CV schema."""

    personal_info: PersonalInfo
    objective: str
    experience: List[ExperienceEntry]
    key_projects: List[Project]
    ai_skills: SkillCategory
    education: List[EducationEntry]
    certificates: List[Certificate]
    personal_skills: PersonalSkills
