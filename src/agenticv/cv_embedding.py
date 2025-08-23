
import uuid
from langchain_core.runnables import RunnableConfig
from langgraph.func import BaseStore
from src.agenticv.configuration import Configuration
from src.agenticv.schema.cv_schema import CompleteCV
from src.agenticv.configuration import Configuration
from langgraph.store.memory import InMemoryStore
from src.agenticv.states import State
from langchain.embeddings import init_embeddings

cfg = Configuration.from_runnable_config()
store = InMemoryStore(
    index={
        "embed": init_embeddings(cfg.embedding_model),  # Embedding provider
        "dims": cfg.embedding_model_max_dim,  # Embedding dimensions
        "fields": [
            "content",
            "$",
        ],  # Fields to embed - "$" is a wildcard for "whole record."
    }
)


def prepare_cv_for_embedding(cv_data: CompleteCV) -> dict:
    """Convert Pydantic CV model to embedding-ready format"""

    # Create searchable content by combining key CV sections
    searchable_parts = []

    # Add personal info
    searchable_parts.append(f"Name: {cv_data.personal_info.name}")
    searchable_parts.append(f"Objective: {cv_data.objective}")

    # Add experience
    for exp in cv_data.experience:
        exp_text = f"Role: {exp.role} at {exp.organization} ({exp.period}). "
        exp_text += " ".join(exp.achievements)
        searchable_parts.append(exp_text)

    # Add projects
    for project in cv_data.key_projects:
        proj_text = f"Project: {project.name}. {project.description}. "
        proj_text += f"Technologies: {', '.join(project.technologies)}"
        searchable_parts.append(proj_text)

    # Add skills
    skills_text = "Skills: "
    skills_data = cv_data.ai_skills.model_dump()
    all_skills = []
    for category, skills_list in skills_data.items():
        if skills_list:
            all_skills.extend(skills_list)
    skills_text += ", ".join(all_skills)
    searchable_parts.append(skills_text)

    # Add education
    for edu in cv_data.education:
        edu_text = f"Education: {edu.degree} from {edu.institution} ({edu.period})"
        if edu.specialization:
            edu_text += f". Specialization: {edu.specialization}"
        searchable_parts.append(edu_text)

    # Combine all parts
    searchable_content = " | ".join(searchable_parts)

    return {
        "content": searchable_content,  # Field that gets embedded
        "raw_data": cv_data.model_dump(),  # Original structured data
        "sections": {
            "personal_info": cv_data.personal_info.model_dump(),
            "experience": [exp.model_dump() for exp in cv_data.experience],
            "projects": [proj.model_dump() for proj in cv_data.key_projects],
            "skills": cv_data.ai_skills.model_dump(),
            "education": [edu.model_dump() for edu in cv_data.education],
        },
    }


def store_cv_embeddings(
    cv_data: CompleteCV, namespace: tuple = ("cv", "personal")
) -> str:
    # Store with unique ID
    unique_id = str(uuid.uuid4())
    # Prepare data for embedding
    embedding_record = prepare_cv_for_embedding(cv_data)

    store.put(namespace, unique_id, embedding_record)

    return unique_id


def search_cv_content(
    query: str, namespace: tuple = ("cv", "personal"), limit: int = 5
):
    """Search CV content using semantic similarity"""

    results = store.search(namespace, query=query, limit=limit)

    formatted_results = []
    for result in results:
        formatted_results.append(
            {
                "score": result.score,
                "key": result.key,
                "searchable_content": result.value.get("searchable_content", ""),
                "raw_data": result.value.get("raw_data", {}),
                "sections": result.value.get("sections", {}),
            }
        )

    return formatted_results
